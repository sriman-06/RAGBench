from pathlib import Path
import os

STORAGE = Path(os.environ.get("RAGBENCH_STORAGE", str(Path.home() / "RAGBench_Storage")))
os.environ["HF_HOME"] = str(STORAGE / "huggingface")
os.environ["HF_HUB_CACHE"] = str(STORAGE / "huggingface" / "hub")
os.environ["TORCH_HOME"] = str(STORAGE / "torch")

import gc
import json
import time
import hashlib
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
CHUNK_FILE = ROOT / "data" / "processed" / "chunks.jsonl"
OUTPUT = STORAGE / "embeddings" / "controlled_512"
REPORT = ROOT / "results" / "controlled_512_embedding_report.json"

MAX_LENGTH = 512
BATCH_SIZE = 8

MODELS = [
    {
        "name": "bge-base-en-v1.5",
        "model_id": "BAAI/bge-base-en-v1.5",
        "prefix": "",
        "dimensions": 768
    },
    {
        "name": "e5-base-v2",
        "model_id": "intfloat/e5-base-v2",
        "prefix": "passage: ",
        "dimensions": 768
    }
]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    chunks = [
        json.loads(line)
        for line in CHUNK_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    ids = [item["chunk_id"] for item in chunks]

    if len(ids) != len(set(ids)) or len(chunks) != 997:
        raise ValueError("Source chunk validation failed.")

    source_hash = sha256(CHUNK_FILE)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    results = []

    for config in MODELS:
        name = config["name"]
        folder = OUTPUT / name

        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(
                f"Refusing to overwrite existing directory: {folder}"
            )

        folder.mkdir(parents=True, exist_ok=True)

        model = None

        try:
            print("\nMODEL:", name)

            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            start = time.perf_counter()

            model = SentenceTransformer(
                config["model_id"],
                device="cuda",
                cache_folder=str(STORAGE / "huggingface")
            )

            original_limit = model.max_seq_length
            model.max_seq_length = MAX_LENGTH

            if model.max_seq_length != MAX_LENGTH:
                raise RuntimeError("Failed to set 512-token limit.")

            texts = [
                config["prefix"] + item["text"]
                for item in chunks
            ]

            vectors = model.encode(
                texts,
                batch_size=BATCH_SIZE,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=True
            )

            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start

            vectors = np.asarray(vectors, dtype=np.float32)

            if vectors.shape != (997, config["dimensions"]):
                raise ValueError(f"Unexpected shape: {vectors.shape}")

            if not np.isfinite(vectors).all():
                raise ValueError("Non-finite embeddings.")

            if not np.allclose(
                np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3
            ):
                raise ValueError("Normalization check failed.")

            embedding_path = folder / "embeddings.npy"
            temp_embedding = folder / "embeddings.npy.tmp"

            with temp_embedding.open("wb") as f:
                np.save(f, vectors, allow_pickle=False)

            temp_embedding.replace(embedding_path)

            metadata = {
                "experiment": "controlled_512",
                "model_name": name,
                "model_id": config["model_id"],
                "dimensions": config["dimensions"],
                "original_max_sequence_length": int(original_limit),
                "max_sequence_length": MAX_LENGTH,
                "batch_size": BATCH_SIZE,
                "normalized": True,
                "passage_prefix": config["prefix"],
                "chunk_count": len(chunks),
                "chunk_ids": ids,
                "source_chunk_sha256": source_hash,
                "embedding_file": str(embedding_path),
                "embedding_sha256": sha256(embedding_path)
            }

            metadata_path = folder / "metadata.json"
            temp_metadata = folder / "metadata.json.tmp"

            temp_metadata.write_text(
                json.dumps(metadata, indent=4),
                encoding="utf-8"
            )
            temp_metadata.replace(metadata_path)

            result = {
                "status": "PASS",
                "model": name,
                "dimensions": config["dimensions"],
                "sequence_length": MAX_LENGTH,
                "chunks": len(chunks),
                "elapsed_seconds": round(elapsed, 3),
                "chunks_per_second": round(len(chunks) / elapsed, 3),
                "peak_gpu_memory_gb": round(
                    torch.cuda.max_memory_allocated() / (1024 ** 3), 3
                ),
                "embedding_size_mb": round(
                    embedding_path.stat().st_size / (1024 ** 2), 3
                ),
                "embedding_sha256": metadata["embedding_sha256"]
            }

            results.append(result)

            for key, value in result.items():
                print(f"{key}: {value}")

        finally:
            if model is not None:
                del model

            gc.collect()
            torch.cuda.empty_cache()

    report = {
        "experiment": "RAGBench controlled 512-token embeddings",
        "sequence_length": MAX_LENGTH,
        "source_chunk_count": len(chunks),
        "source_chunk_sha256": source_hash,
        "device": torch.cuda.get_device_name(0),
        "models": results,
        "overall_status": (
            "PASS" if len(results) == 2
            and all(x["status"] == "PASS" for x in results)
            else "FAIL"
        )
    }

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    temp_report = REPORT.with_suffix(".json.tmp")
    temp_report.write_text(json.dumps(report, indent=4), encoding="utf-8")
    temp_report.replace(REPORT)

    print("\nOVERALL STATUS:", report["overall_status"])
    print("REPORT:", REPORT)


if __name__ == "__main__":
    main()
