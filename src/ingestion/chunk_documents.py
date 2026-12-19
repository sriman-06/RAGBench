from pathlib import Path
import json
import hashlib
import tiktoken

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "pages.jsonl"
OUTPUT_FILE = ROOT / "data" / "processed" / "chunks.jsonl"
REPORT_FILE = ROOT / "results" / "chunking_report.json"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
ENCODING_NAME = "cl100k_base"


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def token_count(encoding, text):
    return len(encoding.encode(text))


def find_chunk_end(encoding, text, start):
    """Find the furthest character boundary within the token limit."""

    low = start + 1
    high = len(text)
    best = start

    while low <= high:
        mid = (low + high) // 2
        candidate = text[start:mid].strip()
        count = token_count(encoding, candidate)

        if count <= CHUNK_SIZE:
            best = mid
            low = mid + 1
        else:
            high = mid - 1

    if best <= start:
        raise ValueError(
            f"Could not create a valid chunk at character {start}"
        )

    return best


def find_overlap_start(encoding, text, start, end):
    """Find a character position giving approximately 150 overlap tokens."""

    low = start + 1
    high = end
    best = end

    while low <= high:
        mid = (low + high) // 2
        candidate = text[mid:end].strip()
        count = token_count(encoding, candidate)

        if count <= CHUNK_OVERLAP:
            best = mid
            high = mid - 1
        else:
            low = mid + 1

    if best <= start:
        return end

    return best


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    encoding = tiktoken.get_encoding(ENCODING_NAME)

    total_pages = 0
    total_chunks = 0
    total_tokens = 0
    empty_pages = 0
    min_tokens = None
    max_tokens = 0
    overlap_counts = []

    temporary_output = OUTPUT_FILE.with_suffix(".tmp")

    try:
        with open(INPUT_FILE, "r", encoding="utf-8") as source, \
             open(temporary_output, "w", encoding="utf-8") as output:

            for line in source:
                if not line.strip():
                    continue

                page = json.loads(line)
                total_pages += 1
                text = page.get("text", "")

                if not text.strip():
                    empty_pages += 1
                    continue

                start = 0

                while start < len(text):
                    end = find_chunk_end(encoding, text, start)
                    chunk_text = text[start:end].strip()

                    if not chunk_text:
                        empty_pages += 1
                        break

                    actual_count = token_count(encoding, chunk_text)

                    if actual_count > CHUNK_SIZE:
                        raise ValueError(
                            f"Chunk exceeds limit: {actual_count} tokens"
                        )

                    total_chunks += 1
                    total_tokens += actual_count

                    min_tokens = (
                        actual_count if min_tokens is None
                        else min(min_tokens, actual_count)
                    )
                    max_tokens = max(max_tokens, actual_count)

                    chunk = {
                        "chunk_id": f"CHUNK_{total_chunks:06d}",
                        "document_id": page["document_id"],
                        "arxiv_id": page["arxiv_id"],
                        "title": page["title"],
                        "category": page["category"],
                        "filename": page["filename"],
                        "page_number": page["page_number"],
                        "token_count": actual_count,
                        "chunk_size": CHUNK_SIZE,
                        "chunk_overlap": CHUNK_OVERLAP,
                        "tokenizer": ENCODING_NAME,
                        "text": chunk_text,
                        "text_sha256": sha256_text(chunk_text)
                    }

                    output.write(
                        json.dumps(chunk, ensure_ascii=False) + "\n"
                    )

                    if end >= len(text):
                        break

                    next_start = find_overlap_start(
                        encoding, text, start, end
                    )

                    overlap_text = text[next_start:end].strip()
                    overlap_counts.append(
                        token_count(encoding, overlap_text)
                    )

                    if next_start <= start:
                        raise ValueError(
                            "Chunking did not advance. Stopping safely."
                        )

                    start = next_start

        if total_chunks == 0:
            raise ValueError("No chunks were generated.")

        if empty_pages:
            raise ValueError(
                f"Encountered {empty_pages} empty pages."
            )

        temporary_output.replace(OUTPUT_FILE)

    except Exception:
        if temporary_output.exists():
            temporary_output.unlink()
        raise

    report = {
        "status": "GENERATED",
        "tokenizer": ENCODING_NAME,
        "chunk_size_limit": CHUNK_SIZE,
        "target_overlap": CHUNK_OVERLAP,
        "total_pages": total_pages,
        "total_chunks": total_chunks,
        "total_tokens": total_tokens,
        "average_tokens_per_chunk": round(
            total_tokens / total_chunks, 2
        ),
        "minimum_chunk_tokens": min_tokens or 0,
        "maximum_chunk_tokens": max_tokens,
        "average_overlap_tokens": round(
            sum(overlap_counts) / len(overlap_counts), 2
        ) if overlap_counts else 0,
        "empty_pages": empty_pages
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\nRAGBENCH DOCUMENT CHUNKING")
    print("=" * 45)

    for key, value in report.items():
        print(f"{key}: {value}")

    print(f"\nOutput: {OUTPUT_FILE}")
    print(f"Report: {REPORT_FILE}")


if __name__ == "__main__":
    main()
