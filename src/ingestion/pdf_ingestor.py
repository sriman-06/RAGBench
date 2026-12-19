import json
import re
import hashlib

from pathlib import Path
from datetime import datetime, timezone

import pymupdf


ROOT = Path(__file__).resolve().parents[2]

PDF_DIR = ROOT / "data" / "documents"
METADATA_DIR = ROOT / "data" / "metadata"
PROCESSED_DIR = ROOT / "data" / "processed"

MANIFEST_FILE = METADATA_DIR / "dataset_manifest.json"

OUTPUT_JSONL = PROCESSED_DIR / "pages.jsonl"
OUTPUT_REPORT = PROCESSED_DIR / "ingestion_report.json"


def load_manifest():
    with open(MANIFEST_FILE, encoding="utf-8-sig") as file:
        manifest = json.load(file)

    return manifest


def normalize_text(text):
    """Normalize whitespace without removing scientific content."""

    text = text.replace("\x00", "")
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove excessive horizontal whitespace.
    text = re.sub(r"[ \t]+", " ", text)

    # Limit excessive consecutive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def calculate_hash(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def process_document(pdf_path, metadata):

    pages = []
    errors = []

    with pymupdf.open(pdf_path) as document:

        for page_number, page in enumerate(document, start=1):

            try:
                raw_text = page.get_text("text")
                clean_text = normalize_text(raw_text)

                page_record = {
                    "document_id": metadata["document_id"],
                    "arxiv_id": metadata["arxiv_id"],
                    "title": metadata["title"],
                    "category": metadata["category"],
                    "source_url": metadata["source_url"],
                    "filename": pdf_path.name,
                    "page_number": page_number,
                    "text": clean_text,
                    "character_count": len(clean_text),
                    "text_sha256": calculate_hash(clean_text),
                    "extraction_status": (
                        "success" if clean_text else "empty"
                    )
                }

                pages.append(page_record)

            except Exception as error:

                errors.append({
                    "page_number": page_number,
                    "error": str(error)
                })

    return pages, errors


def main():

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest()

    extraction_file = METADATA_DIR / "documents.json"

    with open(extraction_file, encoding="utf-8-sig") as file:
        extraction_records = json.load(file)

    stable_ids = {
        record["filename"]: record["document_id"]
        for record in extraction_records
        if "document_id" in record
    }

    document_metadata = {}

    for record in manifest["documents"]:
        filename = record["filename"]

        if filename not in stable_ids:
            raise ValueError(
                f"Missing stable document ID for {filename}"
            )

        document_metadata[filename] = {
            **record,
            "document_id": stable_ids[filename]
        }

    pdf_files = sorted(PDF_DIR.rglob("*.pdf"))

    all_pages = []
    document_reports = []

    total_errors = 0

    for pdf_path in pdf_files:

        filename = pdf_path.name

        metadata = document_metadata.get(filename)

        if metadata is None:
            print("Skipping PDF without manifest entry:", filename)
            total_errors += 1
            continue

        print("\nProcessing:", filename)

        try:
            pages, errors = process_document(
                pdf_path, metadata
            )

            all_pages.extend(pages)
            total_errors += len(errors)

            report = {
                "document_id": metadata["document_id"],
                "filename": filename,
                "title": metadata["title"],
                "category": metadata["category"],
                "pages_extracted": len(pages),
                "characters_extracted": sum(
                    page["character_count"] for page in pages
                ),
                "empty_pages": sum(
                    page["extraction_status"] == "empty"
                    for page in pages
                ),
                "errors": errors,
                "status": "success" if not errors else "partial"
            }

            document_reports.append(report)

            print("Pages:", report["pages_extracted"])
            print("Characters:", report["characters_extracted"])
            print("Status:", report["status"])

        except Exception as error:

            total_errors += 1

            document_reports.append({
                "filename": filename,
                "status": "failed",
                "error": str(error)
            })

            print("Failed:", error)

    # Save one JSON object per extracted PDF page.
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as file:

        for page in all_pages:
            file.write(
                json.dumps(page, ensure_ascii=False) + "\n"
            )

    successful = sum(
        report.get("status") == "success"
        for report in document_reports
    )

    report = {
        "project": "RAGBench",
        "phase": "Phase 2 - Document Ingestion",
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "total_pdf_files": len(pdf_files),
        "processed_documents": successful,
        "total_pages": len(all_pages),
        "total_characters": sum(
            page["character_count"] for page in all_pages
        ),
        "total_extraction_errors": total_errors,
        "output_file": str(
            OUTPUT_JSONL.relative_to(ROOT)
        ),
        "documents": document_reports
    }

    with open(OUTPUT_REPORT, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 50)
    print("RAGBENCH INGESTION REPORT")
    print("=" * 50)
    print("PDF files:", len(pdf_files))
    print("Successfully processed:", successful)
    print("Extracted pages:", len(all_pages))
    print("Extracted characters:", report["total_characters"])
    print("Extraction errors:", total_errors)
    print("JSONL:", OUTPUT_JSONL)
    print("Report:", OUTPUT_REPORT)
    print("=" * 50)


if __name__ == "__main__":
    main()
