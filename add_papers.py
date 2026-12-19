import json
import time
import hashlib
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET

from pathlib import Path

ROOT = Path(__file__).resolve().parent
CATEGORY = "rag_evaluation"

PDF_DIR = ROOT / "data" / "documents" / CATEGORY
MANIFEST = ROOT / "data" / "metadata" / "dataset_manifest.json"

PAPER_IDS = ["2504.14891", "2404.13781"]

NS = {"atom": "http://www.w3.org/2005/Atom"}


def fetch_metadata(arxiv_id):
    query = urllib.parse.urlencode({"id_list": arxiv_id})
    url = "https://export.arxiv.org/api/query?" + query

    request = urllib.request.Request(
        url, headers={"User-Agent": "RAGBench/1.0"}
    )

    with urllib.request.urlopen(request, timeout=45) as response:
        root = ET.fromstring(response.read())

    entry = root.find("atom:entry", NS)

    if entry is None:
        raise ValueError("Paper not found: " + arxiv_id)

    return {
        "arxiv_id": arxiv_id,
        "title": " ".join(
            entry.findtext("atom:title", default="", namespaces=NS).split()
        ),
        "authors": [
            a.findtext("atom:name", default="", namespaces=NS)
            for a in entry.findall("atom:author", NS)
        ],
        "published": entry.findtext(
            "atom:published", default="", namespaces=NS
        ),
        "abstract": " ".join(
            entry.findtext("atom:summary", default="", namespaces=NS).split()
        ),
        "source_url": f"https://arxiv.org/abs/{arxiv_id}",
        "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    }


def main():
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    with open(MANIFEST, encoding="utf-8-sig") as file:
        manifest = json.load(file)

    existing = {
        item["arxiv_id"]
        for item in manifest["documents"]
    }

    for arxiv_id in PAPER_IDS:
        if arxiv_id in existing:
            print("Already present:", arxiv_id)
            continue

        metadata = fetch_metadata(arxiv_id)

        filename = arxiv_id.replace(".", "_") + ".pdf"
        output = PDF_DIR / filename

        request = urllib.request.Request(
            metadata["pdf_url"],
            headers={"User-Agent": "RAGBench/1.0"}
        )

        with urllib.request.urlopen(request, timeout=120) as response:
            content = response.read()

        if not content.startswith(b"%PDF"):
            raise ValueError("Invalid PDF: " + arxiv_id)

        output.write_bytes(content)

        metadata.update({
            "filename": filename,
            "category": CATEGORY,
            "local_path": str(output.relative_to(ROOT)),
            "sha256": hashlib.sha256(content).hexdigest()
        })

        manifest["documents"].append(metadata)

        print("Downloaded:", metadata["title"])
        time.sleep(3)

    manifest["downloaded_documents"] = len(manifest["documents"])

    with open(MANIFEST, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4, ensure_ascii=False)

    print("\nTotal documents:", manifest["downloaded_documents"])


if __name__ == "__main__":
    main()
