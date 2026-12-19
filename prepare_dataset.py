import json
import hashlib
from pathlib import Path

import pymupdf

# RAGBench Phase 1: Dataset Preparation

ROOT = Path(__file__).resolve().parent

PDF_DIR = ROOT / "data" / "documents"
METADATA_DIR = ROOT / "data" / "metadata"

OUTPUT_FILE = METADATA_DIR / "documents.json"

MINIMUM_TEXT_LENGTH = 500


def calculate_hash(file_path):
    """Calculate SHA-256 hash for duplicate detection."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def extract_pdf_information(pdf_path):
    """Extract PDF text and metadata."""

    try:
        with pymupdf.open(pdf_path) as document:

            pages = []

            for page_number, page in enumerate(document, start=1):
                text = page.get_text("text").strip()

                pages.append({
                    "page_number": page_number,
                    "characters": len(text),
                    "text": text
                })

            full_text = "\n".join(
                page["text"] for page in pages
            )

            first_page = pages[0]["text"] if pages else ""

            title_candidate = next(
                (
                    line.strip()
                    for line in first_page.splitlines()
                    if line.strip()
                ),
                pdf_path.stem
            )

            return {
                "filename": pdf_path.name,
                "title_candidate": title_candidate,
                "pages": len(pages),
                "characters": len(full_text),
                "sha256": calculate_hash(pdf_path),
                "is_text_extractable": (
                    len(full_text) >= MINIMUM_TEXT_LENGTH
                ),
                "status": "pending_metadata_review",
                "topics": [],
                "page_statistics": [
                    {
                        "page_number": page["page_number"],
                        "characters": page["characters"]
                    }
                    for page in pages
                ]
            }

    except Exception as error:

        return {
            "filename": pdf_path.name,
            "status": "processing_failed",
            "error": str(error)
        }


def prepare_dataset():

    PDF_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(PDF_DIR.rglob("*.pdf"))

    if not pdf_files:
        print("No PDF documents found.")
        print(f"Add PDFs to: {PDF_DIR}")
        return

    records = []
    hashes = {}

    for index, pdf_path in enumerate(pdf_files, start=1):

        print(f"\nProcessing: {pdf_path.name}")

        record = extract_pdf_information(pdf_path)

        if record["status"] == "processing_failed":
            records.append(record)
            print("Processing failed:", record["error"])
            continue

        record["document_id"] = f"DOC_{index:03d}"

        file_hash = record["sha256"]

        if file_hash in hashes:
            record["status"] = "duplicate"
            record["duplicate_of"] = hashes[file_hash]
        else:
            hashes[file_hash] = record["document_id"]

        if not record["is_text_extractable"]:
            record["status"] = "requires_ocr_or_inspection"

        records.append(record)

        print("Pages:", record["pages"])
        print("Characters:", record["characters"])
        print("Status:", record["status"])

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(records, file, indent=4, ensure_ascii=False)

    extractable = sum(
        record.get("is_text_extractable", False)
        and record["status"] == "pending_metadata_review"
        for record in records
    )

    duplicates = sum(
        record.get("status") == "duplicate"
        for record in records
    )

    failed = sum(
        record.get("status") == "processing_failed"
        for record in records
    )

    print("\n" + "=" * 45)
    print("RAGBENCH DATASET REPORT")
    print("=" * 45)
    print("Total PDFs:", len(records))
    print("Usable PDFs:", extractable)
    print("Duplicates:", duplicates)
    print("Processing failures:", failed)
    print("Metadata saved:", OUTPUT_FILE)
    print("=" * 45)


if __name__ == "__main__":
    prepare_dataset()
