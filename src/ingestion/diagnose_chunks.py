from pathlib import Path
import json
import tiktoken

ROOT = Path(__file__).resolve().parents[2]
CHUNK_FILE = ROOT / "data" / "processed" / "chunks.jsonl"

encoding = tiktoken.get_encoding("cl100k_base")

mismatch_count = 0
oversized_count = 0
max_difference = 0

print("\nRAGBENCH TOKEN MISMATCH DIAGNOSTIC")
print("=" * 65)

with open(CHUNK_FILE, encoding="utf-8") as file:
    for line in file:
        if not line.strip():
            continue

        chunk = json.loads(line)
        actual = len(encoding.encode(chunk["text"]))
        stored = chunk["token_count"]
        difference = actual - stored

        if actual != stored:
            mismatch_count += 1
            max_difference = max(max_difference, abs(difference))

            if mismatch_count <= 20:
                print(f"\nChunk ID: {chunk['chunk_id']}")
                print(f"Document: {chunk['document_id']}")
                print(f"Page: {chunk['page_number']}")
                print(f"Stored tokens: {stored}")
                print(f"Actual tokens: {actual}")
                print(f"Difference: {difference}")
                print(f"Start token: {chunk['start_token']}")
                print(f"End token: {chunk['end_token']}")
                print(f"Text preview: {chunk['text'][:180]!r}")

        if actual > 800:
            oversized_count += 1

print("\n" + "=" * 65)
print("DIAGNOSTIC SUMMARY")
print(f"Token mismatches: {mismatch_count}")
print(f"Oversized chunks: {oversized_count}")
print(f"Maximum token-count difference: {max_difference}")
