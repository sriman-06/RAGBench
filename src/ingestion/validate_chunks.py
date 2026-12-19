from pathlib import Path
import json
import hashlib
import tiktoken

ROOT = Path(__file__).resolve().parents[2]

CHUNK_FILE = ROOT / "data" / "processed" / "chunks.jsonl"
PAGE_FILE = ROOT / "data" / "processed" / "pages.jsonl"
REPORT_FILE = ROOT / "results" / "chunk_validation.json"

ENCODING = tiktoken.get_encoding("cl100k_base")
MAX_CHUNK_SIZE = 800

REQUIRED_FIELDS = [
    "chunk_id",
    "document_id",
    "arxiv_id",
    "title",
    "category",
    "filename",
    "page_number",
    "token_count",
    "chunk_size",
    "chunk_overlap",
    "tokenizer",
    "text",
    "text_sha256"
]


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main():
    if not CHUNK_FILE.exists() or not PAGE_FILE.exists():
        raise FileNotFoundError("Required input files are missing.")

    page_metadata = {}
    document_ids = set()
    paper_ids = set()

    with open(PAGE_FILE, encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            page = json.loads(line)

            key = (page["document_id"], page["page_number"])
            page_metadata[key] = page

            document_ids.add(page["document_id"])
            paper_ids.add(page["arxiv_id"])

    chunk_ids = set()
    represented_pages = set()

    total_chunks = 0
    empty_chunks = 0
    oversized_chunks = 0
    invalid_token_counts = 0
    invalid_hashes = 0
    missing_fields = 0
    invalid_references = 0
    metadata_mismatches = 0
    duplicate_chunk_ids = 0
    unexpected_documents = set()
    unexpected_papers = set()

    with open(CHUNK_FILE, encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            chunk = json.loads(line)
            total_chunks += 1

            missing = [
                field for field in REQUIRED_FIELDS
                if field not in chunk
            ]

            if missing:
                missing_fields += 1
                continue

            chunk_id = chunk["chunk_id"]

            if chunk_id in chunk_ids:
                duplicate_chunk_ids += 1

            chunk_ids.add(chunk_id)

            text = chunk["text"]

            if not text.strip():
                empty_chunks += 1

            actual_tokens = len(ENCODING.encode(text))

            if actual_tokens != chunk["token_count"]:
                invalid_token_counts += 1

            if actual_tokens > MAX_CHUNK_SIZE:
                oversized_chunks += 1

            if chunk["chunk_size"] != MAX_CHUNK_SIZE:
                invalid_token_counts += 1

            if chunk["tokenizer"] != "cl100k_base":
                invalid_token_counts += 1

            if sha256_text(text) != chunk["text_sha256"]:
                invalid_hashes += 1

            key = (chunk["document_id"], chunk["page_number"])

            if key not in page_metadata:
                invalid_references += 1
                continue

            represented_pages.add(key)
            source_page = page_metadata[key]

            for field in [
                "document_id",
                "arxiv_id",
                "title",
                "category",
                "filename",
                "page_number"
            ]:
                if chunk[field] != source_page[field]:
                    metadata_mismatches += 1
                    break

            if chunk["document_id"] not in document_ids:
                unexpected_documents.add(chunk["document_id"])

            if chunk["arxiv_id"] not in paper_ids:
                unexpected_papers.add(chunk["arxiv_id"])

    missing_pages = set(page_metadata) - represented_pages

    checks = {
        "total_chunks": total_chunks,
        "unique_chunk_ids": len(chunk_ids),
        "empty_chunks": empty_chunks,
        "oversized_chunks": oversized_chunks,
        "invalid_token_counts": invalid_token_counts,
        "invalid_hashes": invalid_hashes,
        "records_with_missing_fields": missing_fields,
        "invalid_page_references": invalid_references,
        "metadata_mismatches": metadata_mismatches,
        "unexpected_document_ids": sorted(unexpected_documents),
        "unexpected_paper_ids": sorted(unexpected_papers),
        "missing_pages": len(missing_pages),
        "duplicate_chunk_ids": duplicate_chunk_ids
    }

    passed = (
        total_chunks > 0
        and total_chunks == len(chunk_ids)
        and empty_chunks == 0
        and oversized_chunks == 0
        and invalid_token_counts == 0
        and invalid_hashes == 0
        and missing_fields == 0
        and invalid_references == 0
        and metadata_mismatches == 0
        and not unexpected_documents
        and not unexpected_papers
        and len(missing_pages) == 0
        and duplicate_chunk_ids == 0
    )

    report = {
        "status": "PASS" if passed else "FAIL",
        "tokenizer": "cl100k_base",
        "maximum_chunk_size": MAX_CHUNK_SIZE,
        "source_pages": len(page_metadata),
        **checks
    }

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nRAGBENCH CHUNK VALIDATION")
    print("=" * 45)

    for key, value in report.items():
        print(f"{key}: {value}")

    print(f"\nReport: {REPORT_FILE}")

    if not passed:
        raise SystemExit("Chunk validation FAILED.")


if __name__ == "__main__":
    main()
