import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]

JSONL = ROOT / "data" / "processed" / "pages.jsonl"
MANIFEST = ROOT / "data" / "metadata" / "dataset_manifest.json"
METADATA = ROOT / "data" / "metadata" / "documents.json"

REPORT = ROOT / "results" / "ingestion_validation.json"


def main():

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
    metadata = json.loads(METADATA.read_text(encoding="utf-8-sig"))

    expected_ids = {
        record["document_id"]
        for record in metadata
        if "document_id" in record
    }

    expected_arxiv = {
        record["arxiv_id"]
        for record in manifest["documents"]
    }

    page_pairs = set()
    document_ids = set()
    arxiv_ids = set()
    errors = []

    total_pages = 0
    empty_text = 0
    invalid_page_numbers = 0
    missing_fields = 0

    required = [
        "document_id",
        "arxiv_id",
        "title",
        "category",
        "source_url",
        "filename",
        "page_number",
        "text",
        "text_sha256"
    ]

    with open(JSONL, encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                errors.append(f"Invalid JSON at line {line_number}")
                continue

            total_pages += 1

            missing = [
                key for key in required
                if key not in record
            ]

            if missing:
                missing_fields += 1
                errors.append(
                    f"Missing fields at line {line_number}: {missing}"
                )

            document_id = record.get("document_id")
            arxiv_id = record.get("arxiv_id")
            page_number = record.get("page_number")
            text = record.get("text", "")

            if document_id:
                document_ids.add(document_id)

            if arxiv_id:
                arxiv_ids.add(arxiv_id)

            if not text.strip():
                empty_text += 1

            if not isinstance(page_number, int) or page_number < 1:
                invalid_page_numbers += 1

            pair = (document_id, page_number)

            if pair in page_pairs:
                errors.append(f"Duplicate document-page pair: {pair}")

            page_pairs.add(pair)

    missing_ids = expected_ids - document_ids
    unexpected_ids = document_ids - expected_ids

    missing_papers = expected_arxiv - arxiv_ids
    unexpected_papers = arxiv_ids - expected_arxiv

    if missing_ids:
        errors.append(f"Missing document IDs: {sorted(missing_ids)}")

    if unexpected_ids:
        errors.append(f"Unexpected document IDs: {sorted(unexpected_ids)}")

    if missing_papers:
        errors.append(f"Missing papers: {sorted(missing_papers)}")

    if unexpected_papers:
        errors.append(f"Unexpected papers: {sorted(unexpected_papers)}")

    report = {
        "total_pages": total_pages,
        "expected_documents": len(expected_ids),
        "represented_documents": len(document_ids),
        "represented_papers": len(arxiv_ids),
        "empty_text_pages": empty_text,
        "invalid_page_numbers": invalid_page_numbers,
        "records_with_missing_fields": missing_fields,
        "duplicate_page_pairs": total_pages - len(page_pairs),
        "missing_document_ids": sorted(missing_ids),
        "unexpected_document_ids": sorted(unexpected_ids),
        "missing_papers": sorted(missing_papers),
        "unexpected_papers": sorted(unexpected_papers),
        "errors": errors,
        "status": "PASS" if not errors else "FAIL"
    }

    REPORT.parent.mkdir(parents=True, exist_ok=True)

    REPORT.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nRAGBENCH INGESTION VALIDATION")
    print("=" * 45)

    for key, value in report.items():
        if key != "errors":
            print(f"{key}: {value}")

    print("Report:", REPORT)


if __name__ == "__main__":
    main()
