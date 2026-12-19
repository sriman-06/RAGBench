import os
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import json
import csv
import time
import gc
import hashlib

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = ROOT / "data" / "evaluation"
STORAGE_ROOT = Path(os.environ.get("RAGBENCH_STORAGE", str(Path.home() / "RAGBench_Storage")))
EMBEDDINGS_ROOT = STORAGE_ROOT / "embeddings" / "controlled_256"
OUTPUT_DIR = ROOT / "results" / "evaluation" / "controlled_256"

MAX_SEQUENCE_LENGTH = 256
BATCH_SIZE = 8
K_VALUES = [1, 3, 5, 10]
MAX_K = max(K_VALUES)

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


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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

        category_records = load_jsonl(path)

        if len(category_records) != 10:
            raise ValueError(
                f"{filename}: expected 10 records, "
                f"found {len(category_records)}"
            )

        records.extend(category_records)

    if len(records) != 50:
        raise ValueError(f"Expected 50 queries, found {len(records)}")

    query_ids = [r["question_id"] for r in records]

    if len(set(query_ids)) != 50:
        raise ValueError("Duplicate benchmark question IDs.")

    for record in records:
        if not record.get("question", "").strip():
            raise ValueError(
                f"Empty question: {record['question_id']}"
            )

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
    mapping = load_jsonl(path)

    for row, item in enumerate(mapping):
        if item.get("faiss_row") != row:
            raise ValueError("Invalid FAISS mapping row order.")

    chunk_ids = [item.get("chunk_id") for item in mapping]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk IDs in mapping.")

    if any(not item for item in chunk_ids):
        raise ValueError("Missing chunk ID in mapping.")

    return mapping


def load_model_and_index(model_key, source_hash):
    config = MODELS[model_key]
    model_dir = EMBEDDINGS_ROOT / config["directory"]

    required = [
        model_dir / "embeddings.npy",
        model_dir / "metadata.json",
        model_dir / "index.faiss",
        model_dir / "chunk_mapping.jsonl",
        model_dir / "index_info.json"
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    metadata = json.loads(
        (model_dir / "metadata.json").read_text(encoding="utf-8")
    )

    if metadata.get("max_sequence_length") != MAX_SEQUENCE_LENGTH:
        raise ValueError(f"{model_key}: passage limit mismatch.")

    if metadata.get("source_chunk_sha256") != source_hash:
        raise ValueError(f"{model_key}: source chunk hash mismatch.")

    if metadata.get("model_id") != config["model_id"]:
        raise ValueError(f"{model_key}: model ID mismatch.")

    if metadata.get("dimensions") != config["dimensions"]:
        raise ValueError(f"{model_key}: embedding dimension mismatch.")

    if metadata.get("normalized") is not True:
        raise ValueError(f"{model_key}: embeddings not normalized.")

    if metadata.get("chunk_count") != 997:
        raise ValueError(f"{model_key}: unexpected chunk count.")

    if sha256_file(model_dir / "embeddings.npy") != metadata.get(
        "embedding_sha256"
    ):
        raise ValueError(f"{model_key}: embedding hash mismatch.")

    vectors = np.load(
        model_dir / "embeddings.npy",
        allow_pickle=False
    )

    mapping = load_mapping(model_dir / "chunk_mapping.jsonl")
    stored_ids = metadata.get("chunk_ids")

    if stored_ids != [item["chunk_id"] for item in mapping]:
        raise ValueError(f"{model_key}: mapping and metadata mismatch.")

    if vectors.shape != (len(mapping), config["dimensions"]):
        raise ValueError(f"{model_key}: vector shape mismatch.")

    index = faiss.read_index(str(model_dir / "index.faiss"))

    if not isinstance(index, faiss.IndexFlatIP):
        raise ValueError(f"{model_key}: unexpected FAISS index type.")

    if index.d != config["dimensions"]:
        raise ValueError(f"{model_key}: FAISS dimension mismatch.")

    if index.ntotal != len(mapping):
        raise ValueError(f"{model_key}: FAISS count mismatch.")

    del vectors

    device = "cuda" if torch.cuda.is_available() else "cpu"

    load_start = time.perf_counter()

    model = SentenceTransformer(
        config["model_id"],
        device=device
    )

    model.max_seq_length = MAX_SEQUENCE_LENGTH

    if model.max_seq_length != MAX_SEQUENCE_LENGTH:
        raise ValueError(f"{model_key}: query sequence limit mismatch.")

    if model.get_embedding_dimension() != config["dimensions"]:
        raise ValueError(f"{model_key}: query model dimension mismatch.")

    load_time = time.perf_counter() - load_start

    return {
        "model": model,
        "index": index,
        "mapping": mapping,
        "device": device,
        "model_load_time": load_time
    }


def dcg(grades):
    return sum(
        (2 ** grade - 1) / np.log2(rank + 1)
        for rank, grade in enumerate(grades, start=1)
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

    precision = hits / k
    recall = hits / relevant_count if relevant_count else 0.0

    reciprocal_rank = 0.0

    for rank, grade in enumerate(grades, start=1):
        if grade > 0:
            reciprocal_rank = 1.0 / rank
            break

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

    judged_count = sum(
        1 for item in retrieved
        if item["chunk_id"] in relevance_scores
    )

    judged_coverage = judged_count / k

    return {
        f"precision@{k}": precision,
        f"recall@{k}": recall,
        f"mrr@{k}": reciprocal_rank,
        f"ndcg@{k}": ndcg,
        f"judged_coverage@{k}": judged_coverage
    }


METRIC_NAMES = [
    f"{metric}@{k}"
    for k in K_VALUES
    for metric in (
        "precision",
        "recall",
        "mrr",
        "ndcg",
        "judged_coverage"
    )
]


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

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    encoding_time = time.perf_counter() - encoding_start
    vectors = np.asarray(vectors, dtype=np.float32)

    if vectors.shape != (len(benchmark), config["dimensions"]):
        raise ValueError(f"{model_key}: query vector shape mismatch.")

    if not np.isfinite(vectors).all():
        raise ValueError(f"{model_key}: non-finite query vectors.")

    if not np.allclose(
        np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3
    ):
        raise ValueError(f"{model_key}: query vectors not normalized.")

    search_start = time.perf_counter()
    scores, indices = index.search(vectors, MAX_K)

    search_time = time.perf_counter() - search_start

    per_query = []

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

        per_query.append({
            "question_id": record["question_id"],
            "question": record["question"],
            "category": record["category"],
            "difficulty": record["difficulty"],
            "source_document_id": record["document_id"],
            "source_arxiv_id": record["arxiv_id"],
            "model": model_key,
            "retrieved_results": ranked_results,
            "metrics": metrics
        })

    return {
        "per_query": per_query,
        "query_encoding_time": encoding_time,
        "faiss_search_time": search_time
    }


def aggregate(rows, group_type, group_value):
    output = {
        "group_type": group_type,
        "group": group_value,
        "query_count": len(rows)
    }

    for metric in METRIC_NAMES:
        output[metric] = float(np.mean([
            row["metrics"][metric] for row in rows
        ]))

    return output


def main():
    print("=" * 75)
    print("RAGBENCH CONTROLLED 256-TOKEN RETRIEVAL EVALUATION")
    print("=" * 75)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Expected GPU evaluation.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    chunks_path = ROOT / "data" / "processed" / "chunks.jsonl"
    source_hash = sha256_file(chunks_path)

    benchmark = load_benchmark()

    print("Benchmark queries:", len(benchmark))
    print("Models:", list(MODELS))
    print("Maximum sequence length:", MAX_SEQUENCE_LENGTH)
    print("Device:", torch.cuda.get_device_name(0))
    print("K values:", K_VALUES)

    all_query_results = []
    all_summaries = []
    model_timings = {}

    for model_key in MODELS:
        print("\n" + "=" * 75)
        print("MODEL:", model_key.upper())
        print("=" * 75)

        loaded = load_model_and_index(model_key, source_hash)

        print("Model loaded.")
        print("Index vectors:", loaded["index"].ntotal)
        print("Query max sequence length:", loaded["model"].max_seq_length)

        output = retrieve_all(model_key, benchmark, loaded)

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
                r for r in results if r["category"] == category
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

        gc.collect()
        torch.cuda.empty_cache()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report = {
        "experiment": "RAGBench Controlled 256-token Retrieval",
        "timestamp": timestamp,
        "benchmark_query_count": len(benchmark),
        "models": list(MODELS),
        "sequence_length": MAX_SEQUENCE_LENGTH,
        "batch_size": BATCH_SIZE,
        "k_values": K_VALUES,
        "source_chunk_sha256": source_hash,
        "metric_definitions": {
            "precision": "Relevant retrieved chunks divided by K; unjudged chunks count as nonrelevant.",
            "recall": "Relevant retrieved chunks divided by all annotated relevant chunks.",
            "mrr": "Reciprocal rank of the first retrieved chunk with positive relevance.",
            "ndcg": "Graded nDCG using relevance grades 1, 2, and 3.",
            "judged_coverage": "Retrieved chunks with human relevance judgments divided by K."
        },
        "unjudged_chunk_policy": (
            "Unjudged chunks are not confirmed irrelevant. "
            "Conventional precision treats them as nonrelevant. "
            "Judged coverage is reported separately."
        ),
        "judged_precision_policy": (
            "Omitted because every explicitly judged chunk has a positive "
            "grade, making judged precision uninformative."
        ),
        "timings": model_timings,
        "summary": all_summaries,
        "per_query_results": all_query_results,
        "overall_status": (
            "PASS"
            if len(all_query_results) == 150
            else "FAIL"
        )
    }

    json_path = OUTPUT_DIR / f"controlled_256_evaluation_{timestamp}.json"

    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    summary_path = OUTPUT_DIR / f"controlled_256_summary_{timestamp}.csv"

    with summary_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(all_summaries[0].keys())
        )
        writer.writeheader()
        writer.writerows(all_summaries)

    query_path = OUTPUT_DIR / f"controlled_256_per_query_{timestamp}.csv"

    query_rows = []

    for result in all_query_results:
        row = {
            "question_id": result["question_id"],
            "category": result["category"],
            "difficulty": result["difficulty"],
            "source_document_id": result["source_document_id"],
            "source_arxiv_id": result["source_arxiv_id"],
            "model": result["model"]
        }

        row.update(result["metrics"])

        row["top_10_chunk_ids"] = "|".join(
            item["chunk_id"] for item in result["retrieved_results"]
        )

        query_rows.append(row)

    with query_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(query_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(query_rows)

    print("\n" + "=" * 75)
    print("EVALUATION COMPLETE")
    print("Status:", report["overall_status"])
    print("Query-model evaluations:", len(all_query_results))
    print("JSON:", json_path)
    print("Summary CSV:", summary_path)
    print("Per-query CSV:", query_path)
    print("=" * 75)

    print("\nOVERALL MODEL RESULTS AT K=5")

    for row in all_summaries:
        if row["group_type"] == "model":
            print(
                row["group"],
                "| P@5:", round(row["precision@5"], 4),
                "| R@5:", round(row["recall@5"], 4),
                "| MRR@5:", round(row["mrr@5"], 4),
                "| nDCG@5:", round(row["ndcg@5"], 4),
                "| Coverage@5:", round(row["judged_coverage@5"], 4)
            )

    if report["overall_status"] != "PASS":
        raise RuntimeError("Evaluation did not complete all 150 runs.")


if __name__ == "__main__":
    main()
