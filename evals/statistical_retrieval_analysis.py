
import json
import random
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]

REPORT_PATH = (
    ROOT / "evals/results/retrieval_benchmark_evaluation_v1.json"
)

BOOTSTRAP_ITERATIONS = 50_000
PERMUTATION_ITERATIONS = 100_000
SEED = 42

METRICS = [
    "mrr_direct_at_5",
    "ndcg_at_5",
    "precision_direct_at_5",
]


def percentile(sorted_values, probability):
    position = (len(sorted_values) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)

    weight = position - lower

    return (
        sorted_values[lower] * (1 - weight)
        + sorted_values[upper] * weight
    )


def paired_bootstrap(deltas, rng):
    n = len(deltas)
    estimates = []

    for _ in range(BOOTSTRAP_ITERATIONS):
        sample = [
            deltas[rng.randrange(n)]
            for _ in range(n)
        ]
        estimates.append(mean(sample))

    estimates.sort()

    return (
        percentile(estimates, 0.025),
        percentile(estimates, 0.975),
    )


def paired_permutation_test(deltas, rng):
    observed = abs(mean(deltas))
    extreme = 0

    for _ in range(PERMUTATION_ITERATIONS):
        permuted = [
            delta * rng.choice((-1, 1))
            for delta in deltas
        ]

        if abs(mean(permuted)) >= observed:
            extreme += 1

    # Plus-one correction for Monte Carlo permutation testing.
    return (extreme + 1) / (PERMUTATION_ITERATIONS + 1)


def main():
    report = json.loads(
        REPORT_PATH.read_text(encoding="utf-8")
    )

    dense = report["per_question"]["dense"]
    reranked = report["per_question"]["reranked"]

    rng = random.Random(SEED)

    print("========== STATISTICAL RETRIEVAL ANALYSIS ==========")
    print("Questions:", len(dense))
    print("Bootstrap iterations:", BOOTSTRAP_ITERATIONS)
    print("Permutation iterations:", PERMUTATION_ITERATIONS)

    for metric in METRICS:
        deltas = [
            reranked[qid][metric] - dense[qid][metric]
            for qid in sorted(dense)
        ]

        improvement = mean(deltas)

        ci_low, ci_high = paired_bootstrap(
            deltas, rng
        )

        p_value = paired_permutation_test(
            deltas, rng
        )

        print(f"\n--- {metric} ---")
        print(f"Mean improvement: {improvement:+.4f}")
        print(
            f"95% bootstrap CI: "
            f"[{ci_low:+.4f}, {ci_high:+.4f}]"
        )
        print(f"Permutation p-value: {p_value:.5f}")

        if ci_low > 0:
            print("Bootstrap CI excludes zero: YES")
        else:
            print("Bootstrap CI excludes zero: NO")

        if p_value < 0.05:
            print("Permutation test at 0.05: SIGNIFICANT")
        else:
            print("Permutation test at 0.05: NOT SIGNIFICANT")


if __name__ == "__main__":
    main()
