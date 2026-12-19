import json
from pathlib import Path

ROOT = Path("results/evaluation")

FILES = {
    "original": ROOT / "retrieval_evaluation_20261217_231936.json",
    "controlled_256": ROOT / "controlled_256" /
        "controlled_256_evaluation_20261218_115313.json",
    "controlled_512": ROOT / "controlled_512" /
        "controlled_512_evaluation_20261219_102951.json"
}

METRICS = [
    "precision", "recall", "mrr", "ndcg", "judged_coverage"
]
K_VALUES = [1, 3, 5, 10]


def load_report(path):
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def get_summary(report, model, category=None):
    for row in report["summary"]:
        if category is None:
            if row["group_type"] == "model" and row["group"] == model:
                return row
        else:
            if (
                row["group_type"] == "category"
                and row["group"] == f"{model}:{category}"
            ):
                return row
    raise KeyError(f"Missing summary: {model}, {category}")


def print_comparison(reports, model, category=None):
    print("\nMODEL:", model.upper())
    if category:
        print("CATEGORY:", category)

    configurations = [
        ("original", reports["original"]),
        ("controlled_256", reports["controlled_256"]),
        ("controlled_512", reports["controlled_512"])
    ]

    available = []

    for name, report in configurations:
        if model in report["models"]:
            available.append((name, get_summary(report, model, category)))

    for k in K_VALUES:
        print(f"\nK={k}")
        for metric in METRICS:
            values = [
                f"{name}={row[f'{metric}@{k}']:.4f}"
                for name, row in available
            ]
            print(f"{metric:17} " + " | ".join(values))


def main():
    reports = {
        name: load_report(path)
        for name, path in FILES.items()
    }

    print("=" * 100)
    print("RAGBENCH THREE-EXPERIMENT COMPARISON")
    print("=" * 100)

    for name, report in reports.items():
        print(
            name,
            "| queries:", report["benchmark_query_count"],
            "| sequence length:", report.get("sequence_length", "not recorded"),
            "| models:", report["models"]
        )

    # Validate benchmark query identities and categories.
    reference = {
        (row["question_id"], row["category"], row["difficulty"])
        for row in reports["original"]["per_query_results"]
    }

    for name in ["controlled_256", "controlled_512"]:
        current = {
            (row["question_id"], row["category"], row["difficulty"])
            for row in reports[name]["per_query_results"]
        }

        if name == "controlled_512":
            current = {
                (row["question_id"], row["category"], row["difficulty"])
                for row in reports[name]["per_query_results"]
                if row["model"] == "bge"
            }

        if current != reference:
            raise ValueError(f"Benchmark mismatch in {name}")

    print("\nBENCHMARK IDENTITY CHECK: PASS")

    for model in ["minilm", "bge", "e5"]:
        print_comparison(reports, model)

    categories = [
        "rag",
        "information_retrieval",
        "large_language_models",
        "embedding_models",
        "rag_evaluation"
    ]

    print("\n" + "=" * 100)
    print("CATEGORY-WISE COMPARISON AT K=5")
    print("=" * 100)

    for category in categories:
        for model in ["minilm", "bge", "e5"]:
            print_comparison(
                reports, model, category
            )

    # Verify that the original and controlled 512 results
    # match for BGE and E5 at every K and category.
    print("\n" + "=" * 100)
    print("ORIGINAL VS CONTROLLED 512 CONSISTENCY")
    print("=" * 100)

    for model in ["bge", "e5"]:
        groups = [None] + categories

        for category in groups:
            old = get_summary(reports["original"], model, category)
            new = get_summary(reports["controlled_512"], model, category)

            for k in K_VALUES:
                for metric in METRICS:
                    key = f"{metric}@{k}"
                    if abs(old[key] - new[key]) > 1e-10:
                        raise AssertionError(
                            f"Mismatch: {model}, {category}, {key}: "
                            f"{old[key]} vs {new[key]}"
                        )

        print(f"{model.upper()}: exact metric match at all K values and categories")

    print("\nFINAL COMPARISON STATUS: PASS")
    print("Read-only comparison. No files modified.")


if __name__ == "__main__":
    main()
