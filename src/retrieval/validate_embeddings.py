import os
from pathlib import Path
import json
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

CHUNK_FILE = ROOT / "data" / "processed" / "chunks.jsonl"
EMBEDDING_ROOT = Path(os.environ.get("RAGBENCH_STORAGE", str(Path.home() / "RAGBench_Storage"))) / "embeddings"
REPORT_FILE = ROOT / "results" / "embedding_validation.json"

MODELS = [
    ("all-MiniLM-L6-v2", 384),
    ("bge-base-en-v1.5", 768),
    ("e5-base-v2", 768)
]


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def main():
    with open(CHUNK_FILE, encoding="utf-8") as file:
        chunks = [
            json.loads(line)
            for line in file if line.strip()
        ]

    expected_ids = [chunk["chunk_id"] for chunk in chunks]

    if len(expected_ids) != len(set(expected_ids)):
        raise ValueError("Source dataset contains duplicate chunk IDs.")

    results = []

    for model_name, expected_dimensions in MODELS:
        model_dir = EMBEDDING_ROOT / model_name
        embedding_path = model_dir / "embeddings.npy"
        metadata_path = model_dir / "metadata.json"

        errors = []

        if not embedding_path.exists():
            errors.append("Missing embedding file")

        if not metadata_path.exists():
            errors.append("Missing metadata file")

        if errors:
            results.append({
                "model": model_name,
                "status": "FAIL",
                "errors": errors
            })
            continue

        embeddings = np.load(embedding_path, allow_pickle=False)

        with open(metadata_path, encoding="utf-8") as file:
            metadata = json.load(file)

        if embeddings.ndim != 2:
            errors.append("Embedding array is not 2-dimensional")

        else:
            if embeddings.shape[0] != len(chunks):
                errors.append("Embedding count mismatch")

            if embeddings.shape[1] != expected_dimensions:
                errors.append("Embedding dimension mismatch")

            if not np.isfinite(embeddings).all():
                errors.append("Non-finite values detected")

            if embeddings.dtype != np.float32:
                errors.append("Expected float32 embeddings")

            if np.isfinite(embeddings).all():
                norms = np.linalg.norm(embeddings, axis=1)

                if not np.allclose(norms, 1.0, atol=1e-3):
                    errors.append("Vectors are not normalized")

        if metadata.get("chunk_ids") != expected_ids:
            errors.append("Chunk ID ordering mismatch")

        if metadata.get("chunk_count") != len(chunks):
            errors.append("Metadata chunk count mismatch")

        if metadata.get("dimensions") != expected_dimensions:
            errors.append("Metadata dimension mismatch")

        actual_hash = sha256_file(embedding_path)

        if metadata.get("embedding_sha256") != actual_hash:
            errors.append("Embedding SHA-256 mismatch")

        result = {
            "model": model_name,
            "status": "PASS" if not errors else "FAIL",
            "shape": list(embeddings.shape),
            "dtype": str(embeddings.dtype),
            "chunk_count": len(chunks),
            "dimensions": expected_dimensions,
            "file_size_mb": round(
                embedding_path.stat().st_size / (1024 ** 2), 3
            ),
            "errors": errors
        }

        results.append(result)

    report = {
        "total_source_chunks": len(chunks),
        "models_tested": len(MODELS),
        "overall_status": (
            "PASS"
            if all(item["status"] == "PASS" for item in results)
            else "FAIL"
        ),
        "models": results
    }

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nRAGBENCH EMBEDDING VALIDATION")
    print("=" * 50)

    for result in results:
        print("\nModel:", result["model"])
        for key, value in result.items():
            if key != "model":
                print(f"{key}: {value}")

    print("\nOverall:", report["overall_status"])
    print("Report:", REPORT_FILE)

    if report["overall_status"] != "PASS":
        raise SystemExit("Embedding validation FAILED.")


if __name__ == "__main__":
    main()
