import os
import json
import hashlib
import time
from pathlib import Path

import faiss
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
EMBEDDINGS_ROOT = Path(os.environ.get("RAGBENCH_STORAGE", str(Path.home() / "RAGBench_Storage"))) / "embeddings"
RESULTS_ROOT = PROJECT_ROOT / "results"

MODELS = {
    "all-MiniLM-L6-v2": 384,
    "bge-base-en-v1.5": 768,
    "e5-base-v2": 768,
}


def load_chunks():
    chunks = []

    with CHUNKS_PATH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                chunks.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in chunks.jsonl at line {line_number}: {exc}"
                )

    if not chunks:
        raise ValueError("No chunks found.")

    for i, chunk in enumerate(chunks):
        if "chunk_id" not in chunk:
            raise ValueError(f"Chunk at row {i} has no chunk_id.")

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk IDs found.")

    return chunks


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def build_index(model_name, expected_dimensions, chunks):
    model_dir = EMBEDDINGS_ROOT / model_name

    vectors_path = model_dir / "embeddings.npy"
    metadata_path = model_dir / "metadata.json"

    if not vectors_path.exists():
        raise FileNotFoundError(vectors_path)

    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)

    print(f"\nBuilding index: {model_name}")

    start_time = time.perf_counter()

    vectors = np.load(vectors_path, allow_pickle=False)

    with metadata_path.open("r", encoding="utf-8") as file:
        embedding_metadata = json.load(file)

    if vectors.dtype != np.float32:
        raise ValueError(f"{model_name}: embeddings must be float32.")

    if vectors.ndim != 2:
        raise ValueError(f"{model_name}: embeddings must be a 2D matrix.")

    if vectors.shape != (len(chunks), expected_dimensions):
        raise ValueError(
            f"{model_name}: unexpected embedding shape {vectors.shape}."
        )

    if not np.isfinite(vectors).all():
        raise ValueError(f"{model_name}: non-finite embedding values found.")

    stored_ids = embedding_metadata.get("chunk_ids")

    if stored_ids is None:
        raise ValueError(
            f"{model_name}: metadata.json does not contain chunk_ids."
        )

    source_ids = [chunk["chunk_id"] for chunk in chunks]

    if stored_ids != source_ids:
        raise ValueError(
            f"{model_name}: embedding chunk order does not match source chunks."
        )

    norms = np.linalg.norm(vectors, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError(
            f"{model_name}: vectors are not L2-normalized."
        )

    # Inner product of normalized vectors is cosine similarity.
    index = faiss.IndexFlatIP(expected_dimensions)
    index.add(np.ascontiguousarray(vectors))

    if index.ntotal != len(chunks):
        raise ValueError(
            f"{model_name}: FAISS index count does not match chunk count."
        )

    index_path = model_dir / "index.faiss"
    mapping_path = model_dir / "chunk_mapping.jsonl"
    info_path = model_dir / "index_info.json"

    # Write the index to a temporary file before replacing the final file.
    temporary_index_path = model_dir / "index.faiss.tmp"
    faiss.write_index(index, str(temporary_index_path))
    temporary_index_path.replace(index_path)

    # Each FAISS row maps directly to the corresponding source chunk.
    temporary_mapping_path = model_dir / "chunk_mapping.jsonl.tmp"

    with temporary_mapping_path.open("w", encoding="utf-8") as file:
        for row, chunk in enumerate(chunks):
            mapping_record = {
                "faiss_row": row,
                **chunk
            }
            file.write(json.dumps(mapping_record, ensure_ascii=False) + "\n")

    temporary_mapping_path.replace(mapping_path)

    elapsed = time.perf_counter() - start_time

    info = {
        "model": model_name,
        "index_type": "IndexFlatIP",
        "similarity_metric": "cosine_similarity",
        "normalization": "L2",
        "dimensions": expected_dimensions,
        "chunk_count": len(chunks),
        "index_rows": index.ntotal,
        "chunk_order_verified": True,
        "index_file": str(index_path),
        "mapping_file": str(mapping_path),
        "embedding_sha256": sha256_file(vectors_path),
        "index_build_time_seconds": round(elapsed, 4),
        "status": "PASS"
    }

    temporary_info_path = model_dir / "index_info.json.tmp"

    with temporary_info_path.open("w", encoding="utf-8") as file:
        json.dump(info, file, indent=4)

    temporary_info_path.replace(info_path)

    print(f"Status: PASS")
    print(f"Vectors indexed: {index.ntotal}")
    print(f"Dimensions: {expected_dimensions}")
    print(f"Index size: {index_path.stat().st_size / (1024 ** 2):.3f} MB")
    print(f"Build time: {elapsed:.2f} seconds")

    return info


def main():
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    print("=" * 55)
    print("RAGBENCH DENSE RETRIEVAL INDEX BUILDER")
    print("=" * 55)

    chunks = load_chunks()
    print(f"Source chunks loaded: {len(chunks)}")

    reports = []
    failures = []

    for model_name, dimensions in MODELS.items():
        try:
            result = build_index(model_name, dimensions, chunks)
            reports.append(result)

        except Exception as exc:
            failures.append({
                "model": model_name,
                "status": "FAIL",
                "error": str(exc)
            })

            print(f"FAILED: {model_name}")
            print(f"Error: {exc}")

    report = {
        "project": "RAGBench",
        "phase": "Phase 5.1 - Dense Retrieval Indexing",
        "source_chunk_count": len(chunks),
        "similarity_metric": "cosine_similarity",
        "index_type": "IndexFlatIP",
        "successful_models": len(reports),
        "failed_models": len(failures),
        "models": reports,
        "failures": failures,
        "overall_status": "PASS" if not failures else "FAIL"
    }

    report_path = RESULTS_ROOT / "retrieval_index_report.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 55)
    print(f"Successful models: {len(reports)}")
    print(f"Failed models: {len(failures)}")
    print(f"Overall status: {report['overall_status']}")
    print(f"Report: {report_path}")
    print("=" * 55)

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
