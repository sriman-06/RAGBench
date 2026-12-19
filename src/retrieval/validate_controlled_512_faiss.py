import os
import json
import hashlib
import numpy as np
import faiss
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STORAGE = Path(os.environ.get("RAGBENCH_STORAGE", str(Path.home() / "RAGBench_Storage")))
BASE = STORAGE / "embeddings" / "controlled_512"
SOURCE = ROOT / "data" / "processed" / "chunks.jsonl"

MODELS = ["bge-base-en-v1.5", "e5-base-v2"]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print("PASS:", message)


def main():
    chunks = [
        json.loads(line)
        for line in SOURCE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    source_ids = [x["chunk_id"] for x in chunks]
    source_hash = sha256(SOURCE)

    for name in MODELS:
        print("\nMODEL:", name)
        folder = BASE / name

        metadata = json.loads(
            (folder / "metadata.json").read_text(encoding="utf-8")
        )
        vectors = np.load(folder / "embeddings.npy", allow_pickle=False)
        mapping = json.loads(
            (folder / "mapping.json").read_text(encoding="utf-8")
        )
        index_path = folder / "index.faiss"
        index = faiss.read_index(str(index_path))

        check(metadata["max_sequence_length"] == 512, "512-token metadata")
        check(metadata["source_chunk_sha256"] == source_hash, "Source hash")
        check(metadata["chunk_ids"] == source_ids, "Embedding chunk order")
        check(vectors.shape == (997, 768), "Embedding dimensions")
        check(vectors.dtype == np.float32, "Embedding dtype")
        check(np.isfinite(vectors).all(), "Finite embedding values")
        check(
            np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3),
            "Normalized embeddings"
        )
        check(len(mapping) == 997, "Mapping count")
        check(
            [x["chunk_id"] for x in mapping] == source_ids,
            "Mapping chunk order"
        )
        check(
            all(
                mapping[i]["document_id"] == chunks[i]["document_id"]
                and mapping[i]["arxiv_id"] == chunks[i]["arxiv_id"]
                for i in range(997)
            ),
            "Mapping source metadata"
        )
        check(index.ntotal == 997, "FAISS vector count")
        check(index.d == 768, "FAISS dimensions")
        check(index.__class__.__name__ == "IndexFlatIP", "Exact IndexFlatIP")
        check(
            np.array_equal(index.reconstruct(0), vectors[0]),
            "FAISS vector reconstruction"
        )
        check(
            metadata["embedding_sha256"] == sha256(folder / "embeddings.npy"),
            "Embedding file hash"
        )

        print("INDEX SHA256:", sha256(index_path))

    print("\nOVERALL VALIDATION: PASS")
    print("Read-only validation. No files modified.")


if __name__ == "__main__":
    main()
