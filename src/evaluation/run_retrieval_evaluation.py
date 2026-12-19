import os
from pathlib import Path
import json
import csv
import time
import sys
from collections import defaultdict
from datetime import datetime

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BENCHMARK_DIR = PROJECT_ROOT / "data" / "evaluation"
EMBEDDINGS_ROOT = Path(os.environ.get("RAGBENCH_STORAGE", str(Path.home() / "RAGBench_Storage"))) / "embeddings"
OUTPUT_DIR = PROJECT_ROOT / "results" / "evaluation"

MODELS = {
    "minilm": {
        "directory": "all-MiniLM-L6-v2",
        "model_id": "sentence-transformers/all-MiniLM-L6-v2",
        "dimensions": 384,
        "query_prefix": ""
    },
    "bge": {
        "directory": "bge-base-en-v1.5",
        "model_id": "BAAI/bge-base-en-v1.5",
        "dimensions": 768,
        "query_prefix":
            "Represent this sentence for searching relevant passages: "
    },
    "e5": {
        "directory": "e5-base-v2",
        "model_id": "intfloat/e5-base-v2",
        "dimensions": 768,
        "query_prefix": "query: "
    }
}

BENCHMARK_FILES = [
    "rag_final_questions.jsonl",
    "information_retrieval_final_questions.jsonl",
    "large_language_models_final_questions.jsonl",
    "embedding_models_final_questions.jsonl",
    "rag_evaluation_final_questions.jsonl"
]

K_VALUES = [1, 3, 5, 10]
MAX_K = max(K_VALUES)
BATCH_SIZE = 8


# ============================================================
# DATA LOADING
# ============================================================

def load_jsonl(path):
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}: {exc}"
                )

    return records


def load_benchmark():
    records = []

    for filename in BENCHMARK_FILES:
        path = BENCHMARK_DIR / filename

        if not path.exists():
            raise FileNotFoundError(path)

        records.extend(load_jsonl(path))

    if len(records) != 50:
        raise ValueError(
            f"Expected 50 benchmark queries, found {len(records)}"
        )

    query_ids = [record["question_id"] for record in records]

    if len(set(query_ids)) != 50:
        raise ValueError("Duplicate question IDs in benchmark")

    for record in records:
        chunk_ids = record["relevant_chunk_ids"]
        scores = record["relevance_scores"]

        if not chunk_ids or set(chunk_ids) != set(scores):
            raise ValueError(
                f"Invalid gold annotations: {record['question_id']}"
            )

        if any(
            not isinstance(score, int) or score not in (1, 2, 3)
            for score in scores.values()
        ):
            raise ValueError(
                f"Invalid relevance grade: {record['question_id']}"
            )

    return records


def load_mapping(path):
    mapping = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                mapping.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid mapping JSON at line {line_number}: {exc}"
                )

    return mapping


# ============================================================
# RETRIEVAL METRICS
# ============================================================

def dcg(relevances):
    return sum(
        (2 ** rel - 1) / np.log2(rank + 1)
        for rank, rel in enumerate(relevances, start=1)
    )


def calculate_metrics(ranked_results, relevance_scores, k):
    retrieved = ranked_results[:k]

    grades = [
        int(relevance_scores.get(item["chunk_id"], 0))
        for item in retrieved
    ]

    relevant_count = sum(
        1 for grade in relevance_scores.values() if grade > 0
    )

    hits = sum(1 for grade in grades if grade > 0)

    # Conventional precision: unjudged results count as nonrelevant.
    precision = hits / k

    recall = hits / relevant_count if relevant_count else 0.0

    # First relevant retrieved result.
    reciprocal_rank = 0.0

    for rank, grade in enumerate(grades, start=1):
        if grade > 0:
            reciprocal_rank = 1.0 / rank
            break

    # Graded ranking metric.
    ideal_grades = sorted(
        relevance_scores.values(),
        reverse=True
    )[:k]

    ideal_grades += [0] * (k - len(ideal_grades))

    actual_dcg = dcg(grades)
    ideal_dcg = dcg(ideal_grades)

    ndcg = (
        actual_dcg / ideal_dcg
        if ideal_dcg > 0 else 0.0
    )

    # Coverage of retrieved results with human judgments.
    judged_count = sum(
        1 for item in retrieved
        if item["chunk_id"] in relevance_scores
    )

    judged_coverage = judged_count / k

    judged_precision = (
        sum(
            1 for item in retrieved
            if item["chunk_id"] in relevance_scores
            and relevance_scores[item["chunk_id"]] > 0
        ) / judged_count
        if judged_count else 0.0
    )

    return {
        f"precision@{k}": precision,
        f"recall@{k}": recall,
        f"mrr@{k}": reciprocal_rank,
        f"ndcg@{k}": ndcg,
        f"judged_precision@{k}": judged_precision,
        f"judged_coverage@{k}": judged_coverage
    }


# ============================================================
# MODEL AND INDEX LOADING
# ============================================================

def load_model_and_index(model_key):
    config = MODELS[model_key]
    model_dir = EMBEDDINGS_ROOT / config["directory"]

    index_path = model_dir / "index.faiss"
    mapping_path = model_dir / "chunk_mapping.jsonl"

    if not index_path.exists():
        raise FileNotFoundError(index_path)

    if not mapping_path.exists():
        raise FileNotFoundError(mapping_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    load_start = time.perf_counter()

    model = SentenceTransformer(
        config["model_id"],
        device=device
    )

    model_load_time = time.perf_counter() - load_start

    if model.get_embedding_dimension() != config["dimensions"]:
        raise ValueError(
            f"{model_key}: model dimension mismatch"
        )

    index = faiss.read_index(str(index_path))
    mapping = load_mapping(mapping_path)

    if index.d != config["dimensions"]:
        raise ValueError(
            f"{model_key}: FAISS dimension mismatch"
        )

    if index.ntotal != len(mapping):
        raise ValueError(
            f"{model_key}: index/mapping count mismatch"
        )

    chunk_ids = [item.get("chunk_id") for item in mapping]

    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError(
            f"{model_key}: duplicate chunk IDs in mapping"
        )

    if any(not chunk_id for chunk_id in chunk_ids):
        raise ValueError(
            f"{model_key}: missing chunk IDs in mapping"
        )

    return {
        "model": model,
        "index": index,
        "mapping": mapping,
        "device": device,
        "model_load_time": model_load_time
    }


# ============================================================
# BATCH RETRIEVAL
# ============================================================

def retrieve_all(model_key, benchmark, loaded):
    config = MODELS[model_key]

    model = loaded["model"]
    index = loaded["index"]
    mapping = loaded["mapping"]

    queries = [
        config["query_prefix"] + record["question"].strip()
        for record in benchmark
    ]

    encoding_start = time.perf_counter()

    vectors = model.encode(
        queries,
        batch_size=BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    encoding_time = time.perf_counter() - encoding_start

    vectors = np.asarray(vectors, dtype=np.float32)

    expected_shape = (len(benchmark), config["dimensions"])

    if vectors.shape != expected_shape:
        raise ValueError(
            f"{model_key}: unexpected query embedding shape "
            f"{vectors.shape}"
        )

    if not np.isfinite(vectors).all():
        raise ValueError(
            f"{model_key}: non-finite query embeddings"
        )

    search_start = time.perf_counter()

    scores, indices = index.search(vectors, MAX_K)

    search_time = time.perf_counter() - search_start

    per_query = []
    retrieval_outputs = []

    for query_index, record in enumerate(benchmark):

        ranked_results = []

        for rank, (score, row) in enumerate(
            zip(scores[query_index], indices[query_index]),
            start=1
        ):
            if row < 0:
                continue

            chunk = mapping[int(row)]
            chunk_id = chunk["chunk_id"]

            ranked_results.append({
                "rank": rank,
                "chunk_id": chunk_id,
                "document_id": chunk.get("document_id"),
                "arxiv_id": chunk.get("arxiv_id"),
                "score": float(score),
                "relevance_grade": record["relevance_scores"].get(
                    chunk_id
                )
            })

        metrics = {}

        for k in K_VALUES:
            metrics.update(
                calculate_metrics(
                    ranked_results,
                    record["relevance_scores"],
                    k
                )
            )

        result = {
            "question_id": record["question_id"],
            "question": record["question"],
            "category": record["category"],
            "difficulty": record["difficulty"],
            "source_document_id": record["document_id"],
            "source_arxiv_id": record["arxiv_id"],
            "model": model_key,
            "retrieved_results": ranked_results,
            "metrics": metrics
        }

        per_query.append(result)
        retrieval_outputs.append(result)

    return {
        "per_query": per_query,
        "retrieval_outputs": retrieval_outputs,
        "query_encoding_time": encoding_time,
        "faiss_search_time": search_time
    }


# ============================================================
# AGGREGATION
# ============================================================

METRIC_NAMES = [
    f"{metric}@{k}"
    for k in K_VALUES
    for metric in (
        "precision",
        "recall",
        "mrr",
        "ndcg",
        "judged_precision",
        "judged_coverage"
    )
]


def aggregate(rows, group_name, group_value):
    output = {
        "group_type": group_name,
        "group": group_value,
        "query_count": len(rows)
    }

    for metric in METRIC_NAMES:
        values = [
            row["metrics"][metric]
            for row in rows
        ]

        output[metric] = (
            float(np.mean(values))
            if values else 0.0
        )

    return output


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 75)
    print("RAGBENCH BATCH RETRIEVAL EVALUATION")
    print("=" * 75)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    benchmark = load_benchmark()

    print("Benchmark queries:", len(benchmark))
    print("Models:", list(MODELS.keys()))
    print("K values:", K_VALUES)
    print("Device:", "cuda" if torch.cuda.is_available() else "cpu")

    all_query_results = []
    all_summaries = []
    model_timings = {}

    for model_key in MODELS:

        print("\n" + "=" * 75)
        print("MODEL:", model_key.upper())
        print("=" * 75)

        loaded = load_model_and_index(model_key)

        print("Model loaded.")
        print("Device:", loaded["device"])
        print("Index vectors:", loaded["index"].ntotal)
        print(
            "Model loading time:",
            round(loaded["model_load_time"], 4),
            "seconds"
        )

        output = retrieve_all(
            model_key,
            benchmark,
            loaded
        )

        model_timings[model_key] = {
            "model_load_time_seconds": round(
                loaded["model_load_time"], 6
            ),
            "query_encoding_time_seconds": round(
                output["query_encoding_time"], 6
            ),
            "faiss_search_time_seconds": round(
                output["faiss_search_time"], 6
            ),
            "average_query_encoding_time_seconds": round(
                output["query_encoding_time"] / len(benchmark), 6
            ),
            "average_faiss_search_time_seconds": round(
                output["faiss_search_time"] / len(benchmark), 6
            )
        }

        results = output["per_query"]
        all_query_results.extend(results)

        all_summaries.append(
            aggregate(results, "model", model_key)
        )

        for category in sorted(set(r["category"] for r in results)):
            category_rows = [
                r for r in results
                if r["category"] == category
            ]

            all_summaries.append(
                aggregate(
                    category_rows,
                    "category",
                    f"{model_key}:{category}"
                )
            )

        print("Queries evaluated:", len(results))
        print(
            "Query encoding time:",
            round(output["query_encoding_time"], 4),
            "seconds"
        )
        print(
            "FAISS search time:",
            round(output["faiss_search_time"], 6),
            "seconds"
        )

        del loaded

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report = {
        "experiment": "RAGBench Dense Retrieval Evaluation",
        "timestamp": timestamp,
        "benchmark_query_count": len(benchmark),
        "models": list(MODELS.keys()),
        "k_values": K_VALUES,
        "metric_definitions": {
            "precision": "Relevant retrieved chunks divided by K; unjudged chunks count as nonrelevant.",
            "recall": "Relevant retrieved chunks divided by all annotated relevant chunks.",
            "mrr": "Reciprocal rank of the first retrieved chunk with relevance grade greater than zero.",
            "ndcg": "Graded nDCG using relevance grades 1, 2, and 3.",
            "judged_precision": "Relevant retrieved chunks divided by retrieved chunks with human relevance judgments.",
            "judged_coverage": "Retrieved chunks with human relevance judgments divided by K."
        },
        "unjudged_chunk_policy": (
            "Unjudged chunks are not confirmed irrelevant. "
            "Conventional precision treats them as nonrelevant; "
            "judged precision and judgment coverage are also reported."
        ),
        "timings": model_timings,
        "summary": all_summaries,
        "per_query_results": all_query_results
    }

    json_path = OUTPUT_DIR / f"retrieval_evaluation_{timestamp}.json"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    # Summary CSV
    summary_path = OUTPUT_DIR / f"retrieval_summary_{timestamp}.csv"

    with summary_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(all_summaries[0].keys())
        )
        writer.writeheader()
        writer.writerows(all_summaries)

    # Per-query CSV
    query_path = OUTPUT_DIR / f"retrieval_per_query_{timestamp}.csv"

    query_fields = [
        "question_id",
        "category",
        "difficulty",
        "source_document_id",
        "source_arxiv_id",
        "model"
    ] + METRIC_NAMES

    with query_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=query_fields)
        writer.writeheader()

        for result in all_query_results:
            row = {
                key: result[key]
                for key in query_fields
                if key in result
            }
            row.update(result["metrics"])
            writer.writerow(row)

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("OVERALL MACRO-AVERAGE RESULTS")
    print("=" * 75)

    display_metrics = [
        "precision@5",
        "recall@5",
        "mrr@5",
        "ndcg@5",
        "judged_coverage@5"
    ]

    for summary in all_summaries:
        if summary["group_type"] != "model":
            continue

        print("\nMODEL:", summary["group"])

        for metric in display_metrics:
            print(
                f"{metric}: {summary[metric]:.4f}"
            )

    print("\n" + "=" * 75)
    print("TIMING SUMMARY")
    print("=" * 75)

    for model_key, timing in model_timings.items():
        print("\n", model_key.upper())
        for key, value in timing.items():
            print(f"{key}: {value}")

    print("\n" + "=" * 75)
    print("EVALUATION OUTPUTS")
    print("=" * 75)

    print("JSON report:", json_path)
    print("Summary CSV:", summary_path)
    print("Per-query CSV:", query_path)
    print("Total evaluated model-query pairs:", len(all_query_results))
    print("Expected model-query pairs:", 150)
    print("FINAL STATUS: PASS")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nEVALUATION ERROR:", exc, file=sys.stderr)
        raise SystemExit(1)
