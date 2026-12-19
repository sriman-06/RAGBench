import os
from pathlib import Path
import json
import hashlib
import time

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STORAGE_ROOT = Path(os.environ.get("RAGBENCH_STORAGE", str(Path.home() / "RAGBench_Storage")))
CHUNK_FILE = ROOT / "data" / "processed" / "chunks.jsonl"
EMBEDDINGS_ROOT = STORAGE_ROOT / "embeddings" / "controlled_256"
REPORT_PATH = ROOT / "results" / "controlled_256_index_report.json"

MODELS = {
    "all-MiniLM-L6-v2": 384,
    "bge-base-en-v1.5": 768,
    "e5-base-v2": 768
}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_chunks():
    chunks = []
    with CHUNK_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                chunks.append(json.loads(line))

    ids = [item["chunk_id"] for item in chunks]

    if not chunks or len(ids) != len(set(ids)):
        raise ValueError("Source chunks are empty or contain duplicate IDs.")

    return chunks


def build_index(name, dimensions, chunks, source_hash):
    model_dir = EMBEDDINGS_ROOT / name

    vectors_path = model_dir / "embeddings.npy"
    metadata_path = model_dir / "metadata.json"

    output_paths = [
        model_dir / "index.faiss",
        model_dir / "chunk_mapping.jsonl",
        model_dir / "index_info.json"
    ]

    if not vectors_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(f"Missing embeddings or metadata for {name}")

    if any(path.exists() for path in output_paths):
        raise FileExistsError(
            f"Index output already exists for {name}. Refusing to overwrite."
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    if metadata.get("max_sequence_length") != 256:
        raise ValueError(f"{name}: sequence length is not 256.")

    if metadata.get("source_chunk_sha256") != source_hash:
        raise ValueError(f"{name}: source chunk file hash mismatch.")

    source_ids = [item["chunk_id"] for item in chunks]

    if metadata.get("chunk_ids") != source_ids:
        raise ValueError(f"{name}: chunk order does not match source.")

    vectors = np.load(vectors_path, allow_pickle=False)

    if vectors.dtype != np.float32:
        raise ValueError(f"{name}: expected float32 vectors.")

    if vectors.shape != (len(chunks), dimensions):
        raise ValueError(
            f"{name}: unexpected vector shape {vectors.shape}"
        )

    if not np.isfinite(vectors).all():
        raise ValueError(f"{name}: non-finite vectors.")

    norms = np.linalg.norm(vectors, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError(f"{name}: vectors are not normalized.")

    start = time.perf_counter()

    index = faiss.IndexFlatIP(dimensions)
    index.add(np.ascontiguousarray(vectors))

    if index.ntotal != len(chunks):
        raise ValueError(f"{name}: index count mismatch.")

    mapping_path = model_dir / "chunk_mapping.jsonl"
    index_path = model_dir / "index.faiss"
    info_path = model_dir / "index_info.json"

    mapping_temp = model_dir / "chunk_mapping.jsonl.tmp"
    index_temp = model_dir / "index.faiss.tmp"
    info_temp = model_dir / "index_info.json.tmp"

    try:
        with mapping_temp.open("w", encoding="utf-8") as file:
            for row, chunk in enumerate(chunks):
                record = {
                    "faiss_row": row,
                    **chunk
                }
                file.write(json.dumps(record, ensure_ascii=False) + "\n")

        faiss.write_index(index, str(index_temp))

        elapsed = time.perf_counter() - start

        info = {
            "experiment": "controlled_256",
            "model": name,
            "index_type": "IndexFlatIP",
            "similarity_metric": "cosine_similarity",
            "normalization": "L2",
            "dimensions": dimensions,
            "max_sequence_length": 256,
            "chunk_count": len(chunks),
            "index_rows": index.ntotal,
            "chunk_order_verified": True,
            "embedding_sha256": sha256_file(vectors_path),
            "source_chunk_sha256": source_hash,
            "index_build_time_seconds": round(elapsed, 4),
            "status": "PASS"
        }

        info_temp.write_text(
            json.dumps(info, indent=4),
            encoding="utf-8"
        )

        mapping_temp.replace(mapping_path)
        index_temp.replace(index_path)
        info_temp.replace(info_path)

    except Exception:
        for path in [mapping_temp, index_temp, info_temp]:
            if path.exists():
                path.unlink()
        raise

    return {
        "status": "PASS",
        "model": name,
        "vectors": index.ntotal,
        "dimensions": dimensions,
        "index_size_mb": round(
            index_path.stat().st_size / (1024 ** 2), 3
        ),
        "build_time_seconds": round(elapsed, 4),
        "index_path": str(index_path),
        "mapping_path": str(mapping_path)
    }


def main():
    chunks = load_chunks()
    source_hash = sha256_file(CHUNK_FILE)

    results = []

    for name, dimensions in MODELS.items():
        print("\nBuilding:", name)
        result = build_index(
            name, dimensions, chunks, source_hash
        )
        results.append(result)

        for key, value in result.items():
            print(f"{key}: {value}")

    report = {
        "experiment": "RAGBench controlled 256-token FAISS indexing",
        "source_chunk_count": len(chunks),
        "source_chunk_sha256": source_hash,
        "index_type": "IndexFlatIP",
        "similarity_metric": "cosine_similarity",
        "models": results,
        "overall_status": (
            "PASS"
            if len(results) == len(MODELS)
            and all(item["status"] == "PASS" for item in results)
            else "FAIL"
        )
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_report = REPORT_PATH.with_suffix(".json.tmp")
    temporary_report.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )
    temporary_report.replace(REPORT_PATH)

    print("\nOverall status:", report["overall_status"])
    print("Report:", REPORT_PATH)


if __name__ == "__main__":
    main()
