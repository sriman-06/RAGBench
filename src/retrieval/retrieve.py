import os
import argparse
import json
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EMBEDDINGS_ROOT = Path(os.environ.get("RAGBENCH_STORAGE", str(Path.home() / "RAGBench_Storage"))) / "embeddings"

MODELS = {
    "minilm": {
        "directory": "all-MiniLM-L6-v2",
        "model_id": "sentence-transformers/all-MiniLM-L6-v2",
        "dimensions": 384,
        "query_prefix": "",
    },
    "bge": {
        "directory": "bge-base-en-v1.5",
        "model_id": "BAAI/bge-base-en-v1.5",
        "dimensions": 768,
        "query_prefix": "Represent this sentence for searching relevant passages: ",
    },
    "e5": {
        "directory": "e5-base-v2",
        "model_id": "intfloat/e5-base-v2",
        "dimensions": 768,
        "query_prefix": "query: ",
    },
}


def load_mapping(path):
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid mapping JSON at line {line_number}: {exc}"
                )

    return records


def retrieve(model_key, query, top_k):
    config = MODELS[model_key]
    model_dir = EMBEDDINGS_ROOT / config["directory"]

    index_path = model_dir / "index.faiss"
    mapping_path = model_dir / "chunk_mapping.jsonl"

    if not index_path.exists():
        raise FileNotFoundError(f"FAISS index not found: {index_path}")

    if not mapping_path.exists():
        raise FileNotFoundError(f"Chunk mapping not found: {mapping_path}")

    index = faiss.read_index(str(index_path))
    mapping = load_mapping(mapping_path)

    if index.d != config["dimensions"]:
        raise ValueError(
            f"Index dimension mismatch: {index.d} != {config['dimensions']}"
        )

    if index.ntotal != len(mapping):
        raise ValueError(
            f"Index/mapping count mismatch: {index.ntotal} != {len(mapping)}"
        )

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\nLoading model: {config['model_id']}")
    print(f"Device: {device}")

    model = SentenceTransformer(
        config["model_id"],
        device=device
    )

    if model.get_embedding_dimension() != config["dimensions"]:
        raise ValueError("Loaded model embedding dimension mismatch.")

    formatted_query = config["query_prefix"] + query.strip()

    start_time = time.perf_counter()

    query_vector = model.encode(
        [formatted_query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    encoding_time = time.perf_counter() - start_time

    query_vector = np.asarray(query_vector, dtype=np.float32)

    if query_vector.shape != (1, config["dimensions"]):
        raise ValueError(f"Unexpected query vector shape: {query_vector.shape}")

    if not np.isfinite(query_vector).all():
        raise ValueError("Query embedding contains non-finite values.")

    search_start = time.perf_counter()

    scores, indices = index.search(query_vector, min(top_k, index.ntotal))

    search_time = time.perf_counter() - search_start

    results = []

    for rank, (score, row) in enumerate(
        zip(scores[0], indices[0]),
        start=1
    ):
        if row < 0:
            continue

        chunk = mapping[int(row)]

        result = {
            "rank": rank,
            "score": float(score),
            "faiss_row": int(row),
            "chunk_id": chunk.get("chunk_id"),
            "document_id": chunk.get("document_id"),
            "arxiv_id": chunk.get("arxiv_id"),
            "page_number": chunk.get("page_number"),
            "text": chunk.get("text", ""),
            "token_count": chunk.get("token_count"),
        }

        results.append(result)

    return {
        "model": model_key,
        "model_id": config["model_id"],
        "query": query,
        "formatted_query": formatted_query,
        "device": device,
        "top_k_requested": top_k,
        "results_returned": len(results),
        "query_encoding_time_seconds": round(encoding_time, 6),
        "faiss_search_time_seconds": round(search_time, 6),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(
        description="RAGBench dense retrieval"
    )

    parser.add_argument(
        "--model",
        choices=list(MODELS.keys()),
        default="bge",
        help="Embedding model to use."
    )

    parser.add_argument(
        "--query",
        required=True,
        help="Natural-language search query."
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of chunks to retrieve."
    )

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")

    print("=" * 65)
    print("RAGBENCH QUERY RETRIEVAL")
    print("=" * 65)
    print(f"Model: {args.model}")
    print(f"Query: {args.query}")
    print(f"Top-k: {args.top_k}")

    output = retrieve(
        model_key=args.model,
        query=args.query,
        top_k=args.top_k
    )

    print("\n" + "=" * 65)
    print("RETRIEVED RESULTS")
    print("=" * 65)

    for result in output["results"]:
        print(f"\nRank: {result['rank']}")
        print(f"Similarity: {result['score']:.6f}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Document ID: {result['document_id']}")
        print(f"arXiv ID: {result['arxiv_id']}")
        print(f"Page: {result['page_number']}")
        print(f"Text:\n{result['text'][:1200]}")
        print("-" * 65)

    print("\nTIMING")
    print(
        "Query encoding:",
        output["query_encoding_time_seconds"],
        "seconds"
    )
    print(
        "FAISS search:",
        output["faiss_search_time_seconds"],
        "seconds"
    )

    results_dir = PROJECT_ROOT / "results" / "retrieval"
    results_dir.mkdir(parents=True, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_path = results_dir / (
        f"{args.model}_{timestamp}.json"
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)

    print(f"\nSaved retrieval output: {output_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nRETRIEVAL ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
