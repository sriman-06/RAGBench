import os
import json
from pathlib import Path

import faiss
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EMBEDDINGS_ROOT = Path(os.environ.get("RAGBENCH_STORAGE", str(Path.home() / "RAGBench_Storage"))) / "embeddings"
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
RESULTS_ROOT = PROJECT_ROOT / "results"

MODELS = {
    "all-MiniLM-L6-v2": 384,
    "bge-base-en-v1.5": 768,
    "e5-base-v2": 768,
}


def load_jsonl(path):
    records = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at line {line_number}: {exc}")
    return records


def validate_model(model_name, expected_dimensions, source_chunks):
    model_dir = EMBEDDINGS_ROOT / model_name

    index_path = model_dir / "index.faiss"
    mapping_path = model_dir / "chunk_mapping.jsonl"
    info_path = model_dir / "index_info.json"
    vectors_path = model_dir / "embeddings.npy"

    errors = []

    for path in [index_path, mapping_path, info_path, vectors_path]:
        if not path.exists():
            errors.append(f"Missing file: {path.name}")

    if errors:
        return {
            "model": model_name,
            "status": "FAIL",
            "errors": errors
        }

    index = faiss.read_index(str(index_path))
    mapping = load_jsonl(mapping_path)
    vectors = np.load(vectors_path, allow_pickle=False)

    with info_path.open("r", encoding="utf-8") as file:
        info = json.load(file)

    source_ids = [chunk["chunk_id"] for chunk in source_chunks]
    mapping_ids = [item.get("chunk_id") for item in mapping]

    if index.d != expected_dimensions:
        errors.append(
            f"Index dimension mismatch: {index.d} != {expected_dimensions}"
        )

    if index.ntotal != len(source_chunks):
        errors.append(
            f"Index count mismatch: {index.ntotal} != {len(source_chunks)}"
        )

    if len(mapping) != len(source_chunks):
        errors.append(
            f"Mapping count mismatch: {len(mapping)} != {len(source_chunks)}"
        )

    if mapping_ids != source_ids:
        errors.append("Mapping chunk IDs/order do not match source chunks.")

    if vectors.shape != (len(source_chunks), expected_dimensions):
        errors.append(f"Original embedding shape mismatch: {vectors.shape}")

    for row, item in enumerate(mapping):
        if item.get("faiss_row") != row:
            errors.append(f"Invalid FAISS row at mapping position {row}.")
            break

    if info.get("index_type") != "IndexFlatIP":
        errors.append("Unexpected index type in index_info.json.")

    if info.get("similarity_metric") != "cosine_similarity":
        errors.append("Unexpected similarity metric in index_info.json.")

    if info.get("chunk_count") != len(source_chunks):
        errors.append("Index metadata chunk_count mismatch.")

    if index.ntotal == len(source_chunks) and index.d == expected_dimensions:
        reconstructed = np.empty(
            (index.ntotal, index.d),
            dtype=np.float32
        )
        index.reconstruct_n(0, index.ntotal, reconstructed)

        if vectors.shape == reconstructed.shape:
            max_difference = float(
                np.max(np.abs(vectors - reconstructed))
            )

            if not np.allclose(vectors, reconstructed, atol=1e-6):
                errors.append(
                    f"Reconstructed vectors differ from originals. "
                    f"Maximum difference: {max_difference}"
                )
        else:
            max_difference = None
            errors.append("Cannot compare reconstructed and original vectors.")
    else:
        max_difference = None

    return {
        "model": model_name,
        "status": "PASS" if not errors else "FAIL",
        "index_type": type(index).__name__,
        "index_dimensions": index.d,
        "index_vectors": index.ntotal,
        "mapping_rows": len(mapping),
        "source_chunks": len(source_chunks),
        "chunk_order_match": mapping_ids == source_ids,
        "max_vector_difference": max_difference,
        "errors": errors
    }


def main():
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    source_chunks = load_jsonl(CHUNKS_PATH)

    print("=" * 55)
    print("RAGBENCH FAISS INDEX VALIDATION")
    print("=" * 55)
    print(f"Source chunks: {len(source_chunks)}")

    results = []

    for model_name, dimensions in MODELS.items():
        print(f"\nModel: {model_name}")

        try:
            result = validate_model(
                model_name,
                dimensions,
                source_chunks
            )
        except Exception as exc:
            result = {
                "model": model_name,
                "status": "FAIL",
                "errors": [str(exc)]
            }

        results.append(result)

        print(f"Status: {result['status']}")

        if "index_vectors" in result:
            print(f"Index vectors: {result['index_vectors']}")
            print(f"Dimensions: {result['index_dimensions']}")
            print(f"Mapping rows: {result['mapping_rows']}")
            print(f"Chunk order match: {result['chunk_order_match']}")
            print(
                "Maximum vector difference:",
                result["max_vector_difference"]
            )

        for error in result.get("errors", []):
            print(f"ERROR: {error}")

    overall_status = (
        "PASS"
        if all(result["status"] == "PASS" for result in results)
        else "FAIL"
    )

    report = {
        "project": "RAGBench",
        "phase": "Phase 5.2 - FAISS Index Validation",
        "source_chunks": len(source_chunks),
        "models": results,
        "overall_status": overall_status
    }

    report_path = RESULTS_ROOT / "retrieval_index_validation.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 55)
    print(f"Overall status: {overall_status}")
    print(f"Report: {report_path}")
    print("=" * 55)

    if overall_status != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
