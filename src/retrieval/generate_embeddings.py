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
OUTPUT_ROOT = STORAGE_ROOT / "embeddings"
REPORT_FILE = ROOT / "results" / "embedding_generation_report.json"

BATCH_SIZE = 8

MODELS = [
    {
        "name": "all-MiniLM-L6-v2",
        "model_id": "sentence-transformers/all-MiniLM-L6-v2",
        "prefix": "",
        "expected_dimensions": 384
    },
    {
        "name": "bge-base-en-v1.5",
        "model_id": "BAAI/bge-base-en-v1.5",
        "prefix": "",
        "expected_dimensions": 768
    },
    {
        "name": "e5-base-v2",
        "model_id": "intfloat/e5-base-v2",
        "prefix": "passage: ",
        "expected_dimensions": 768
    }
]


def load_chunks():
    chunks = []

    with open(CHUNK_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                chunks.append(json.loads(line))

    if not chunks:
        raise ValueError("No chunks found.")

    return chunks


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    chunks = load_chunks()

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk IDs found.")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    results = []

    print("\nRAGBENCH EMBEDDING GENERATION")
    print("=" * 55)
    print("Chunks:", len(chunks))
    print("Device:", torch.cuda.get_device_name(0))
    print("Batch size:", BATCH_SIZE)

    for config in MODELS:
        print("\n" + "=" * 55)
        print("MODEL:", config["name"])
        print("MODEL ID:", config["model_id"])

        model_dir = OUTPUT_ROOT / config["name"]
        model_dir.mkdir(parents=True, exist_ok=True)

        model = None

        try:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            start_time = time.perf_counter()

            model = SentenceTransformer(
                config["model_id"],
                device="cuda",
                cache_folder=str(STORAGE_ROOT / "huggingface")
            )

            max_seq_length = model.max_seq_length

            texts = [
                config["prefix"] + chunk["text"]
                for chunk in chunks
            ]

            embeddings = model.encode(
                texts,
                batch_size=BATCH_SIZE,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=True
            )

            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start_time

            embeddings = np.asarray(embeddings, dtype=np.float32)

            if embeddings.shape[0] != len(chunks):
                raise ValueError("Embedding count does not match chunks.")

            dimensions = embeddings.shape[1]

            if dimensions != config["expected_dimensions"]:
                raise ValueError(
                    f"Expected {config['expected_dimensions']} dimensions, "
                    f"got {dimensions}"
                )

            if not np.isfinite(embeddings).all():
                raise ValueError("Non-finite embedding values detected.")

            norms = np.linalg.norm(embeddings, axis=1)

            if not np.allclose(norms, 1.0, atol=1e-3):
                raise ValueError("Embeddings are not normalized.")

            embedding_path = model_dir / "embeddings.npy"
            metadata_path = model_dir / "metadata.json"

            np.save(embedding_path, embeddings)

            metadata = {
                "model_name": config["name"],
                "model_id": config["model_id"],
                "dimensions": int(dimensions),
                "max_sequence_length": int(max_seq_length),
                "batch_size": BATCH_SIZE,
                "normalized": True,
                "input_prefix": config["prefix"],
                "chunk_count": len(chunks),
                "chunk_ids": chunk_ids,
                "embedding_file": str(embedding_path),
                "embedding_sha256": hashlib.sha256(
                    embedding_path.read_bytes()
                ).hexdigest()
            }

            with open(metadata_path, "w", encoding="utf-8") as file:
                json.dump(metadata, file, indent=4)

            peak_memory = (
                torch.cuda.max_memory_allocated() / (1024 ** 3)
            )

            result = {
                "status": "PASS",
                "model_name": config["name"],
                "model_id": config["model_id"],
                "dimensions": int(dimensions),
                "max_sequence_length": int(max_seq_length),
                "chunks_embedded": len(chunks),
                "batch_size": BATCH_SIZE,
                "generation_time_seconds": round(elapsed, 2),
                "chunks_per_second": round(
                    len(chunks) / elapsed, 2
                ),
                "peak_gpu_memory_gb": round(peak_memory, 3),
                "embedding_file": str(embedding_path),
                "metadata_file": str(metadata_path),
                "embedding_size_mb": round(
                    embedding_path.stat().st_size / (1024 ** 2), 2
                )
            }

            results.append(result)

            print("\nMODEL RESULT")
            for key, value in result.items():
                print(f"{key}: {value}")

        except Exception as error:
            result = {
                "status": "FAIL",
                "model_name": config["name"],
                "error": str(error)
            }

            results.append(result)
            print("\nMODEL FAILED:", error)

        finally:
            if model is not None:
                del model

            gc.collect()
            torch.cuda.empty_cache()

    report = {
        "total_chunks": len(chunks),
        "device": torch.cuda.get_device_name(0),
        "batch_size": BATCH_SIZE,
        "models": results,
        "overall_status": (
            "PASS"
            if all(item["status"] == "PASS" for item in results)
            else "PARTIAL"
        )
    }

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 55)
    print("EMBEDDING GENERATION SUMMARY")
    print("=" * 55)

    for item in results:
        print(
            item["model_name"],
            "->",
            item["status"]
        )

    print("Overall:", report["overall_status"])
    print("Report:", REPORT_FILE)


if __name__ == "__main__":
    main()
