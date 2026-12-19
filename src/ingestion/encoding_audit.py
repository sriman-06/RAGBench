import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data" / "processed" / "pages.jsonl"
OUTPUT = ROOT / "results" / "encoding_audit.json"

SUSPICIOUS = [
    "Ã", "Â", "ï¬", "â€", "âˆ",
    "\ufffd", "\x00"
]

counts = Counter()
examples = []

with open(INPUT, encoding="utf-8") as file:

    for line in file:
        record = json.loads(line)
        text = record["text"]

        found = [
            pattern for pattern in SUSPICIOUS
            if pattern in text
        ]

        if found:
            counts.update(found)

            if len(examples) < 30:
                examples.append({
                    "document_id": record["document_id"],
                    "filename": record["filename"],
                    "page_number": record["page_number"],
                    "patterns": found,
                    "sample": text[:500]
                })

report = {
    "total_suspicious_patterns": sum(counts.values()),
    "pattern_counts": dict(counts),
    "affected_pages_in_sample": len(examples),
    "examples": examples
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4, ensure_ascii=False)

print("=" * 45)
print("RAGBENCH ENCODING AUDIT")
print("=" * 45)
print("Suspicious occurrences:", sum(counts.values()))
print("Patterns:", dict(counts))
print("Example pages:", len(examples))
print("Report:", OUTPUT)
