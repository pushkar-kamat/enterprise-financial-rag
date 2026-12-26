
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    ROOT / "evals/results/retrieval_holdout_boilerplate_ablation_v1.json"
)

ITERATIONS = 10_000
SEED = 42

METRICS = [
    "precision_at_5",
    "recall_at_5",
    "mrr_at_5",
    "ndcg_at_5",
]


def main():
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    original = {
        x["question_id"]: x
        for x in data["original_text"]["per_question"]
    }

    cleaned = {
        x["question_id"]: x
        for x in data["cleaned_text"]["per_question"]
    }

    qids = sorted(original.keys())

    if set(qids) != set(cleaned.keys()):
        raise ValueError("Question IDs differ between variants.")

    rng = np.random.default_rng(SEED)

    print("=" * 75)
    print("BOILERPLATE ABLATION: PAIRED BOOTSTRAP")
    print("=" * 75)

    for metric in METRICS:
        deltas = np.array([
            cleaned[qid]["metrics"][metric]
            - original[qid]["metrics"][metric]
            for qid in qids
        ])

        bootstrap_means = []

        for _ in range(ITERATIONS):
            sample_indices = rng.integers(
                0, len(deltas), size=len(deltas)
            )
            bootstrap_means.append(
                np.mean(deltas[sample_indices])
            )

        lower, upper = np.percentile(
            bootstrap_means, [2.5, 97.5]
        )

        improved = int(np.sum(deltas > 0))
        tied = int(np.sum(deltas == 0))
        regressed = int(np.sum(deltas < 0))

        print(f"\n{metric}")
        print(f"  Mean paired delta: {np.mean(deltas):+.6f}")
        print(f"  95% bootstrap CI: [{lower:+.6f}, {upper:+.6f}]")
        print(f"  Improved: {improved}")
        print(f"  Tied: {tied}")
        print(f"  Regressed: {regressed}")

    # --------------------------------------------------------
    # Inspect top-5 changes for the two largest movements.
    # --------------------------------------------------------

    for qid in ["HO-001", "HO-012"]:
        print("\n" + "=" * 75)
        print(f"{qid}: TOP-5 COMPARISON")
        print("=" * 75)

        for variant_name, source in [
            ("ORIGINAL", original),
            ("CLEANED", cleaned),
        ]:
            item = source[qid]

            print(
                f"\n{variant_name} | "
                f"nDCG@5={item['metrics']['ndcg_at_5']:.4f}"
            )

            for chunk in item["top5"]:
                print(
                    f"  Rank {chunk['rank']} | "
                    f"Grade {chunk['relevance_grade']} | "
                    f"Score {chunk['cross_encoder_score']:.4f} | "
                    f"{chunk['document']} | "
                    f"{chunk['section']} | "
                    f"chunk_id={chunk['chunk_id']}"
                )


if __name__ == "__main__":
    main()
