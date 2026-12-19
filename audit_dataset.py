import json
import hashlib
import csv

from pathlib import Path
import pymupdf

ROOT = Path(__file__).resolve().parent

PDF_DIR = ROOT / "data" / "documents"
META_DIR = ROOT / "data" / "metadata"

MANIFEST_FILE = META_DIR / "dataset_manifest.json"
EXTRACTION_FILE = META_DIR / "documents.json"

REPORT_JSON = ROOT / "results" / "dataset_audit.json"
REPORT_CSV = ROOT / "results" / "dataset_audit.csv"


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            digest.update(chunk)

    return digest.hexdigest()


def audit_dataset():

    with open(MANIFEST_FILE, encoding="utf-8-sig") as file:
        manifest = json.load(file)

    with open(EXTRACTION_FILE, encoding="utf-8-sig") as file:
        extraction_records = json.load(file)

    manifest_records = {
        record["arxiv_id"]: record
        for record in manifest["documents"]
    }

    extraction_records = {
        record["filename"]: record
        for record in extraction_records
    }

    pdf_files = sorted(PDF_DIR.rglob("*.pdf"))

    results = []
    errors = []

    for pdf_path in pdf_files:

        relative_path = pdf_path.relative_to(ROOT).as_posix()
        filename = pdf_path.name

        matching = [
            record for record in manifest["documents"]
            if record["filename"] == filename
            and record["category"] == pdf_path.parent.name
        ]

        if len(matching) != 1:
            errors.append(f"Manifest mismatch: {relative_path}")
            continue

        record = matching[0]

        actual_hash = sha256_file(pdf_path)
        hash_valid = actual_hash == record["sha256"]

        try:
            with pymupdf.open(pdf_path) as document:

                page_count = len(document)
                page_lengths = [
                    len(page.get_text("text").strip())
                    for page in document
                ]

                total_chars = sum(page_lengths)
                empty_pages = sum(
                    length == 0 for length in page_lengths
                )

                extractable = total_chars >= 500
                valid_pdf = page_count > 0

        except Exception as error:
            page_count = 0
            total_chars = 0
            empty_pages = 0
            extractable = False
            valid_pdf = False
            errors.append(f"{filename}: {error}")

        extraction_record = extraction_records.get(filename, {})

        result = {
            "document_id": extraction_record.get("document_id", ""),
            "filename": filename,
            "category": pdf_path.parent.name,
            "title": record.get("title", ""),
            "pages": page_count,
            "characters": total_chars,
            "empty_pages": empty_pages,
            "file_size_bytes": pdf_path.stat().st_size,
            "hash_valid": hash_valid,
            "valid_pdf": valid_pdf,
            "text_extractable": extractable,
            "status": "PASS"
        }

        if not hash_valid:
            result["status"] = "FAIL"
            errors.append(f"Hash mismatch: {filename}")

        if not valid_pdf or not extractable:
            result["status"] = "FAIL"
            errors.append(f"Extraction issue: {filename}")

        if not extraction_record:
            result["status"] = "FAIL"
            errors.append(f"Missing extraction metadata: {filename}")

        results.append(result)

    category_counts = {}

    for result in results:
        category = result["category"]
        category_counts[category] = (
            category_counts.get(category, 0) + 1
        )

    passed = sum(
        result["status"] == "PASS" for result in results
    )

    report = {
        "dataset": "RAGBench Research Corpus",
        "target_documents": 25,
        "total_documents": len(results),
        "passed_documents": passed,
        "failed_documents": len(results) - passed,
        "total_pages": sum(r["pages"] for r in results),
        "total_characters": sum(r["characters"] for r in results),
        "total_empty_pages": sum(r["empty_pages"] for r in results),
        "category_distribution": category_counts,
        "errors": errors,
        "documents": results
    }

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_JSON, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    if results:
        with open(REPORT_CSV, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file, fieldnames=results[0].keys()
            )
            writer.writeheader()
            writer.writerows(results)

    print("\n" + "=" * 50)
    print("RAGBENCH DATASET QUALITY AUDIT")
    print("=" * 50)
    print("Documents:", len(results))
    print("Passed:", passed)
    print("Failed:", len(results) - passed)
    print("Total pages:", report["total_pages"])
    print("Total characters:", report["total_characters"])
    print("Empty pages:", report["total_empty_pages"])
    print("\nCategory distribution:")

    for category, count in sorted(category_counts.items()):
        print(f"{category}: {count}")

    if errors:
        print("\nIssues:")
        for error in errors:
            print("-", error)

    print("\nJSON report:", REPORT_JSON)
    print("CSV report:", REPORT_CSV)


if __name__ == "__main__":
    audit_dataset()
