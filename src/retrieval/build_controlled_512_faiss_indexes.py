import os
from pathlib import Path
import json
import hashlib
import numpy as np
import faiss

ROOT = Path(__file__).resolve().parents[2]
STORAGE = Path(os.environ.get("RAGBENCH_STORAGE", str(Path.home() / "RAGBench_Storage")))
SOURCE = ROOT / "data" / "processed" / "chunks.jsonl"
BASE = STORAGE / "embeddings" / "controlled_512"
REPORT = ROOT / "results" / "controlled_512_index_report.json"

MODELS = ["bge-base-en-v1.5", "e5-base-v2"]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    chunks = [
        json.loads(line)
        for line in SOURCE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    source_ids = [x["chunk_id"] for x in chunks]
    source_hash = sha256(SOURCE)

    if len(chunks) != 997 or len(source_ids) != len(set(source_ids)):
        raise ValueError("Source chunk validation failed.")

    results = []

    for name in MODELS:
        folder = BASE / name
        metadata_path = folder / "metadata.json"
        embedding_path = folder / "embeddings.npy"

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        vectors = np.load(embedding_path, allow_pickle=False)

        if metadata["max_sequence_length"] != 512:
            raise ValueError(f"{name}: incorrect sequence length.")

        if metadata["chunk_ids"] != source_ids:
            raise ValueError(f"{name}: chunk order mismatch.")

        if metadata["source_chunk_sha256"] != source_hash:
            raise ValueError(f"{name}: source hash mismatch.")

        if metadata["embedding_sha256"] != sha256(embedding_path):
            raise ValueError(f"{name}: embedding hash mismatch.")

        if vectors.shape != (997, 768):
            raise ValueError(f"{name}: unexpected vector shape.")

        if vectors.dtype != np.float32 or not np.isfinite(vectors).all():
            raise ValueError(f"{name}: invalid vector data.")

        norms = np.linalg.norm(vectors, axis=1)

        if not np.allclose(norms, 1.0, atol=1e-3):
            raise ValueError(f"{name}: vectors are not normalized.")

        index = faiss.IndexFlatIP(768)
        index.add(np.ascontiguousarray(vectors))

        if index.ntotal != 997 or index.d != 768:
            raise ValueError(f"{name}: FAISS index validation failed.")

        index_path = folder / "index.faiss"
        mapping_path = folder / "mapping.json"

        faiss.write_index(index, str(index_path))

        mapping = [
            {
                "row": i,
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "arxiv_id": chunk["arxiv_id"]
            }
            for i, chunk in enumerate(chunks)
        ]

        mapping_path.write_text(
            json.dumps(mapping, indent=2),
            encoding="utf-8"
        )

        loaded = faiss.read_index(str(index_path))

        if loaded.ntotal != 997 or loaded.d != 768:
            raise ValueError(f"{name}: saved index failed reload check.")

        if len(mapping) != 997:
            raise ValueError(f"{name}: mapping count mismatch.")

        result = {
            "model": name,
            "status": "PASS",
            "vectors": int(index.ntotal),
            "dimensions": int(index.d),
            "index_size_mb": round(
                index_path.stat().st_size / (1024 ** 2), 3
            ),
            "index_sha256": sha256(index_path),
            "mapping_count": len(mapping),
            "similarity": "inner product on L2-normalized vectors"
        }

        results.append(result)

        print("\n", name)
        for key, value in result.items():
            print(f"{key}: {value}")

    report = {
        "experiment": "controlled_512",
        "source_chunk_count": len(chunks),
        "source_chunk_sha256": source_hash,
        "models": results,
        "overall_status": (
            "PASS" if all(x["status"] == "PASS" for x in results)
            else "FAIL"
        )
    }

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    temp = REPORT.with_suffix(".json.tmp")
    temp.write_text(json.dumps(report, indent=4), encoding="utf-8")
    temp.replace(REPORT)

    print("\nOVERALL STATUS:", report["overall_status"])
    print("REPORT:", REPORT)


if __name__ == "__main__":
    main()
