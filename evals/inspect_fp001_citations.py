import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evals" / "results" / "paired_rag_v1"

FILES = {
    "dense": RESULTS / "dense_answers.json",
    "reranked": RESULTS / "reranked_answers.json",
}


def load_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def find_record(data, strategy):
    records = data if isinstance(data, list) else data.get("results", [])

    if isinstance(records, dict):
        records = list(records.values())

    for record in records:
        if record.get("question_id") == "FP-001" and record.get("strategy") == strategy:
            return record

    raise ValueError(f"FP-001 {strategy} record not found")


def print_section(title, value):
    print(f"\n{'=' * 20} {title} {'=' * 20}")
    print(json.dumps(value, indent=2, ensure_ascii=False))


def main():
    for strategy, path in FILES.items():
        if not path.exists():
            print(f"Missing file: {path}")
            continue

        record = find_record(load_json(path), strategy)

        print_section(
            f"{strategy.upper()} ANSWER",
            record.get("actual_answer"),
        )
        print_section(
            f"{strategy.upper()} SOURCES",
            record.get("sources"),
        )

    checkpoints = list(RESULTS.glob("*checkpoint*.json"))

    if not checkpoints:
        print("\nNo checkpoint JSON found.")
        return

    checkpoint_path = max(
        checkpoints,
        key=lambda p: p.stat().st_mtime,
    )
    checkpoint = load_json(checkpoint_path)

    print(f"\nCheckpoint: {checkpoint_path.name}")

    for strategy in ("dense", "reranked"):
        result = checkpoint.get("results", {}).get("FP-001", {}).get(strategy, {})

        print_section(
            f"{strategy.upper()} VALIDATION",
            result.get("citation_reference_validation"),
        )
        print_section(
            f"{strategy.upper()} CITATION SUPPORT",
            result.get("metrics", {}).get("citation_support"),
        )


if __name__ == "__main__":
    main()
