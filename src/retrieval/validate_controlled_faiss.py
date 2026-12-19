import os
from pathlib import Path
import json
import hashlib
import numpy as np
import faiss

ROOT = Path(__file__).resolve().parents[2]
STORAGE = Path(os.environ.get("RAGBENCH_STORAGE", str(Path.home() / "RAGBench_Storage")))
SOURCE = ROOT / "data" / "processed" / "chunks.jsonl"
BASE = STORAGE / "embeddings" / "controlled_256"

MODELS = {
    "all-MiniLM-L6-v2": 384,
    "bge-base-en-v1.5": 768,
    "e5-base-v2": 768
}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


source_chunks = read_jsonl(SOURCE)
source_ids = [x["chunk_id"] for x in source_chunks]
source_hash = sha256(SOURCE)

print("=" * 70)
print("CONTROLLED FAISS INDEX VALIDATION")
print("=" * 70)

all_passed = True

for name, dimensions in MODELS.items():
    print("\nMODEL:", name)

    folder = BASE / name
    errors = []

    metadata = json.loads(
        (folder / "metadata.json").read_text(encoding="utf-8")
    )

    info = json.loads(
        (folder / "index_info.json").read_text(encoding="utf-8")
    )

    vectors = np.load(
        folder / "embeddings.npy",
        allow_pickle=False
    )

    mapping = read_jsonl(folder / "chunk_mapping.jsonl")
    index = faiss.read_index(str(folder / "index.faiss"))

    checks = {
        "vector_shape": vectors.shape == (997, dimensions),
        "vector_dtype": vectors.dtype == np.float32,
        "vector_finite": bool(np.isfinite(vectors).all()),
        "vector_normalized": bool(np.allclose(
            np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3
        )),
        "sequence_length": metadata.get("max_sequence_length") == 256,
        "source_hash": metadata.get("source_chunk_sha256") == source_hash,
        "embedding_hash": metadata.get("embedding_sha256")
            == sha256(folder / "embeddings.npy"),
        "metadata_chunk_order": metadata.get("chunk_ids") == source_ids,
        "mapping_count": len(mapping) == len(source_chunks),
        "mapping_chunk_order": [
            item.get("chunk_id") for item in mapping
        ] == source_ids,
        "mapping_row_order": all(
            item.get("faiss_row") == i
            for i, item in enumerate(mapping)
        ),
        "index_dimensions": index.d == dimensions,
        "index_count": index.ntotal == len(source_chunks),
        "index_type": isinstance(index, faiss.IndexFlatIP),
        "index_info_status": info.get("status") == "PASS",
        "index_info_hash": info.get("embedding_sha256")
            == sha256(folder / "embeddings.npy")
    }

    for check, passed in checks.items():
        print(f"{check}: {'PASS' if passed else 'FAIL'}")
        if not passed:
            errors.append(check)

    if not errors:
        print("MODEL RESULT: PASS")
    else:
        all_passed = False
        print("MODEL RESULT: FAIL")
        print("Errors:", errors)

print("\n" + "=" * 70)
print("FINAL RESULT:", "PASS" if all_passed else "FAIL")
print("Read-only validation. No files modified.")
print("=" * 70)

if not all_passed:
    raise SystemExit(1)
