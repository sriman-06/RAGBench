from pathlib import Path
import os

STORAGE_ROOT = Path(os.environ.get("RAGBENCH_STORAGE", str(Path.home() / "RAGBench_Storage")))
os.environ["HF_HOME"] = str(STORAGE_ROOT / "huggingface")
os.environ["HF_HUB_CACHE"] = str(STORAGE_ROOT / "huggingface" / "hub")
os.environ["TORCH_HOME"] = str(STORAGE_ROOT / "torch")

import gc
import json
import time
import hashlib
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
CHUNK_FILE = ROOT / "data" / "processed" / "chunks.jsonl"
OUTPUT_ROOT = STORAGE_ROOT / "embeddings" / "controlled_256"
REPORT_PATH = ROOT / "results" / "controlled_256_embedding_report.json"

MAX_SEQUENCE_LENGTH = 256
BATCH_SIZE = 8

MODELS = [
    {
        "name": "all-MiniLM-L6-v2",
        "model_id": "sentence-transformers/all-MiniLM-L6-v2",
        "passage_prefix": "",
        "dimensions": 384
    },
    {
        "name": "bge-base-en-v1.5",
        "model_id": "BAAI/bge-base-en-v1.5",
        "passage_prefix": "",
        "dimensions": 768
    },
    {
        "name": "e5-base-v2",
        "model_id": "intfloat/e5-base-v2",
        "passage_prefix": "passage: ",
        "dimensions": 768
    }
]


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_chunks():
    chunks = []

    with CHUNK_FILE.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                chunks.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at chunks.jsonl line {line_number}: {exc}"
                )

    if not chunks:
        raise ValueError("No chunks found.")

    ids = [item["chunk_id"] for item in chunks]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate source chunk IDs.")

    if any(not item.get("text", "").strip() for item in chunks):
        raise ValueError("Empty source chunk text found.")

    return chunks


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Experiment requires GPU.")

    chunks = load_chunks()
    chunk_ids = [item["chunk_id"] for item in chunks]

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("RAGBENCH CONTROLLED EMBEDDING EXPERIMENT")
    print("=" * 70)
    print("Sequence length:", MAX_SEQUENCE_LENGTH)
    print("Chunks:", len(chunks))
    print("Device:", torch.cuda.get_device_name(0))
    print("Batch size:", BATCH_SIZE)
    print("Output:", OUTPUT_ROOT)

    results = []

    for config in MODELS:
        name = config["name"]
        model_dir = OUTPUT_ROOT / name

        if model_dir.exists() and any(model_dir.iterdir()):
            raise FileExistsError(
                f"Output already exists; refusing to overwrite: {model_dir}"
            )

        model_dir.mkdir(parents=True, exist_ok=True)

        model = None

        try:
            print("\n" + "=" * 70)
            print("MODEL:", name)
            print("MODEL ID:", config["model_id"])

            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            start = time.perf_counter()

            model = SentenceTransformer(
                config["model_id"],
                device="cuda",
                cache_folder=str(STORAGE_ROOT / "huggingface")
            )

            original_limit = model.max_seq_length
            model.max_seq_length = MAX_SEQUENCE_LENGTH

            if model.max_seq_length != MAX_SEQUENCE_LENGTH:
                raise RuntimeError("Failed to set common sequence length.")

            print("Original sequence length:", original_limit)
            print("Controlled sequence length:", model.max_seq_length)

            texts = [
                config["passage_prefix"] + item["text"]
                for item in chunks
            ]

            embeddings = model.encode(
                texts,
                batch_size=BATCH_SIZE,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=True
            )

            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start

            embeddings = np.asarray(embeddings, dtype=np.float32)

            expected_shape = (len(chunks), config["dimensions"])

            if embeddings.shape != expected_shape:
                raise ValueError(
                    f"Unexpected shape: {embeddings.shape}; "
                    f"expected {expected_shape}"
                )

            if not np.isfinite(embeddings).all():
                raise ValueError("Non-finite embedding values found.")

            norms = np.linalg.norm(embeddings, axis=1)

            if not np.allclose(norms, 1.0, atol=1e-3):
                raise ValueError("Embeddings are not L2-normalized.")

            embedding_path = model_dir / "embeddings.npy"
            temporary_path = model_dir / "embeddings.npy.tmp"

            with temporary_path.open("wb") as file:
                np.save(file, embeddings, allow_pickle=False)

            temporary_path.replace(embedding_path)

            metadata = {
                "experiment": "controlled_256",
                "model_name": name,
                "model_id": config["model_id"],
                "dimensions": config["dimensions"],
                "original_max_sequence_length": int(original_limit),
                "max_sequence_length": MAX_SEQUENCE_LENGTH,
                "batch_size": BATCH_SIZE,
                "normalized": True,
                "passage_prefix": config["passage_prefix"],
                "chunk_count": len(chunks),
                "chunk_ids": chunk_ids,
                "source_chunk_file": str(CHUNK_FILE),
                "source_chunk_sha256": sha256_file(CHUNK_FILE),
                "embedding_file": str(embedding_path),
                "embedding_sha256": sha256_file(embedding_path)
            }

            metadata_path = model_dir / "metadata.json"
            temporary_metadata = model_dir / "metadata.json.tmp"

            temporary_metadata.write_text(
                json.dumps(metadata, indent=4),
                encoding="utf-8"
            )
            temporary_metadata.replace(metadata_path)

            peak_memory = (
                torch.cuda.max_memory_allocated() / (1024 ** 3)
            )

            result = {
                "status": "PASS",
                "model_name": name,
                "model_id": config["model_id"],
                "dimensions": config["dimensions"],
                "max_sequence_length": MAX_SEQUENCE_LENGTH,
                "chunk_count": len(chunks),
                "batch_size": BATCH_SIZE,
                "elapsed_seconds": round(elapsed, 3),
                "chunks_per_second": round(len(chunks) / elapsed, 3),
                "peak_gpu_memory_gb": round(peak_memory, 3),
                "embedding_size_mb": round(
                    embedding_path.stat().st_size / (1024 ** 2), 3
                ),
                "embedding_sha256": metadata["embedding_sha256"],
                "output_directory": str(model_dir)
            }

            results.append(result)

            print("\nRESULT")
            for key, value in result.items():
                print(f"{key}: {value}")

        except Exception:
            raise

        finally:
            if model is not None:
                del model

            gc.collect()
            torch.cuda.empty_cache()

    report = {
        "experiment": "RAGBench controlled 256-token embeddings",
        "sequence_length": MAX_SEQUENCE_LENGTH,
        "batch_size": BATCH_SIZE,
        "source_chunk_count": len(chunks),
        "source_chunk_sha256": sha256_file(CHUNK_FILE),
        "device": torch.cuda.get_device_name(0),
        "models": results,
        "overall_status": (
            "PASS"
            if len(results) == len(MODELS)
            and all(item["status"] == "PASS" for item in results)
            else "FAIL"
        )
    }

    temporary_report = REPORT_PATH.with_suffix(".json.tmp")
    temporary_report.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )
    temporary_report.replace(REPORT_PATH)

    print("\n" + "=" * 70)
    print("EXPERIMENT STATUS:", report["overall_status"])
    print("Report:", REPORT_PATH)
    print("=" * 70)


if __name__ == "__main__":
    main()
