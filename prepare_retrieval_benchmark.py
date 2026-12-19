import csv
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent

CHUNKS_FILE = ROOT / "data" / "processed" / "chunks.jsonl"
OUTPUT_DIR = ROOT / "data" / "evaluation"

CATEGORIES = [
    "rag",
    "information_retrieval",
    "large_language_models",
    "embedding_models",
    "rag_evaluation",
]

QUERIES_PER_CATEGORY = 10


def load_chunks():
    chunks = []

    with CHUNKS_FILE.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {exc}"
                )

            required = [
                "chunk_id",
                "document_id",
                "arxiv_id",
                "title",
                "category",
                "page_number",
                "text",
            ]

            missing = [key for key in required if key not in chunk]

            if missing:
                raise ValueError(
                    f"Chunk line {line_number} is missing: {missing}"
                )

            chunks.append(chunk)

    if not chunks:
        raise ValueError("No chunks found.")

    ids = [c["chunk_id"] for c in chunks]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs detected.")

    return chunks


def create_annotation_template():
    records = []

    for category in CATEGORIES:
        for number in range(1, QUERIES_PER_CATEGORY + 1):
            query_id = f"Q_{category.upper()}_{number:02d}"

            records.append({
                "query_id": query_id,
                "category": category,
                "query": "",
                "difficulty": "",
                "relevant_chunks": [],
                "annotation_status": "pending",
                "annotation_notes": ""
            })

    output_path = OUTPUT_DIR / "retrieval_eval_template.jsonl"

    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return output_path, len(records)


def create_chunk_catalog(chunks):
    output_path = OUTPUT_DIR / "retrieval_annotation_catalog.csv"

    fields = [
        "chunk_id",
        "document_id",
        "arxiv_id",
        "title",
        "category",
        "filename",
        "page_number",
        "token_count",
        "text",
    ]

    with output_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore"
        )

        writer.writeheader()

        for chunk in chunks:
            writer.writerow(chunk)

    return output_path


def create_category_summary(chunks):
    summary = Counter(c["category"] for c in chunks)

    output_path = OUTPUT_DIR / "retrieval_category_summary.json"

    report = {
        "total_chunks": len(chunks),
        "categories": {
            category: summary.get(category, 0)
            for category in CATEGORIES
        }
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    return report, output_path


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("RAGBENCH EVALUATION BENCHMARK PREPARATION")
    print("=" * 60)

    chunks = load_chunks()

    actual_categories = set(c["category"] for c in chunks)
    expected_categories = set(CATEGORIES)

    if actual_categories != expected_categories:
        raise ValueError(
            f"Category mismatch. Found: {sorted(actual_categories)}"
        )

    template_path, query_count = create_annotation_template()
    catalog_path = create_chunk_catalog(chunks)
    summary, summary_path = create_category_summary(chunks)

    print(f"\nSource chunks: {len(chunks)}")
    print(f"Query annotation slots: {query_count}")

    print("\nChunk distribution:")
    for category, count in summary["categories"].items():
        print(f"  {category}: {count}")

    print("\nGenerated files:")
    print(f"  {template_path}")
    print(f"  {catalog_path}")
    print(f"  {summary_path}")

    print("\nStatus: PASS")
    print("=" * 60)


if __name__ == "__main__":
    main()
