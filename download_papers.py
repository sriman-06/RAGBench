import json
import time
import hashlib
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "documents"
META_DIR = ROOT / "data" / "metadata"

ARXIV_API = "https://export.arxiv.org/api/query"

PAPERS = {
    "rag": [
        "2005.11401",
        "2309.01431",
        "2407.11005",
        "2405.07437",
        "2408.08067"
    ],
    "information_retrieval": [
        "2004.04906",
        "2004.12832",
        "2104.08663",
        "2002.08909",
        "2112.01488"
    ],
    "large_language_models": [
        "1706.03762",
        "1810.04805",
        "2005.14165",
        "1910.10683",
        "2302.13971"
    ],
    "embedding_models": [
        "1908.10084",
        "2104.08821",
        "2212.03533",
        "2309.07597",
        "2210.07316"
    ],
    "rag_evaluation": [
        "2309.15217",
        "2311.09476",
        "2401.00396",
        "2408.08067",
        "2309.01431"
    ]
}

NS = {"atom": "http://www.w3.org/2005/Atom"}

def get_metadata(arxiv_id):

    params = urllib.parse.urlencode({
        "id_list": arxiv_id
    })

    url = f"{ARXIV_API}?{params}"

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "RAGBench/1.0"}
    )

    with urllib.request.urlopen(request, timeout=45) as response:
        root = ET.fromstring(response.read())

    entry = root.find("atom:entry", NS)

    if entry is None:
        return None

    title = entry.findtext("atom:title", default="", namespaces=NS)
    published = entry.findtext(
        "atom:published", default="", namespaces=NS
    )

    authors = [
        author.findtext("atom:name", default="", namespaces=NS)
        for author in entry.findall("atom:author", NS)
    ]

    if not title.strip():
        return None

    return {
        "arxiv_id": arxiv_id,
        "title": " ".join(title.split()),
        "authors": authors,
        "published": published,
        "abstract": " ".join(
            entry.findtext("atom:summary", default="", namespaces=NS).split()
        ),
        "source_url": f"https://arxiv.org/abs/{arxiv_id}",
        "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    }


def download_pdf(metadata, category):

    category_dir = DATA_DIR / category
    category_dir.mkdir(parents=True, exist_ok=True)

    arxiv_id = metadata["arxiv_id"]
    filename = f"{arxiv_id.replace('.', '_')}.pdf"
    output = category_dir / filename

    if output.exists():
        print("Already downloaded:", filename)
    else:
        request = urllib.request.Request(
            metadata["pdf_url"],
            headers={"User-Agent": "RAGBench/1.0"}
        )

        with urllib.request.urlopen(request, timeout=120) as response:
            content = response.read()

        if not content.startswith(b"%PDF"):
            raise ValueError("Downloaded file is not a valid PDF")

        output.write_bytes(content)
        print("Downloaded:", filename)

    metadata["filename"] = filename
    metadata["category"] = category
    metadata["local_path"] = str(output.relative_to(ROOT))
    metadata["sha256"] = hashlib.sha256(
        output.read_bytes()
    ).hexdigest()

    return metadata


def main():

    all_records = []
    seen = set()
    failures = []

    for category, paper_ids in PAPERS.items():

        print("\nCATEGORY:", category)

        for arxiv_id in paper_ids:

            if arxiv_id in seen:
                print("Skipping duplicate ID:", arxiv_id)
                continue

            seen.add(arxiv_id)

            try:
                metadata = get_metadata(arxiv_id)

                if metadata is None:
                    raise ValueError("No arXiv metadata found")

                record = download_pdf(metadata, category)
                all_records.append(record)

            except Exception as error:
                print("FAILED:", arxiv_id, str(error))
                failures.append({
                    "arxiv_id": arxiv_id,
                    "category": category,
                    "error": str(error)
                })

            time.sleep(3)

    manifest = {
        "dataset_name": "RAGBench Research Corpus",
        "version": "1.0",
        "target_documents": 25,
        "downloaded_documents": len(all_records),
        "failed_downloads": failures,
        "documents": all_records
    }

    META_DIR.mkdir(parents=True, exist_ok=True)

    output = META_DIR / "dataset_manifest.json"

    with open(output, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 50)
    print("RAGBENCH PAPER COLLECTION REPORT")
    print("=" * 50)
    print("Unique requested papers:", len(seen))
    print("Successfully downloaded:", len(all_records))
    print("Failed:", len(failures))
    print("Manifest:", output)
    print("=" * 50)


if __name__ == "__main__":
    main()
