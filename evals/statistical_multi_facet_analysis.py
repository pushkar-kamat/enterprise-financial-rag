import json
import random
from pathlib import Path

random.seed(42)

INPUT = Path(
    "evals/results/multi_facet_reranker_comparison_v2.json"
)

BOOTSTRAP_SAMPLES = 50_000
PERMUTATION_SAMPLES = 100_000

METRICS = {
    "Recall@5": "gold_chunk_recall_at_5",
    "MRR@5": "gold_chunk_mrr_at_5",
    "Precision@5": "gold_chunk_precision_at_5",
}


def mean(values):
    return sum(values) / len(values)


def bootstrap_ci(differences):
    n = len(differences)
    estimates = []

    for _ in range(BOOTSTRAP_SAMPLES):
        sample = [
            differences[random.randrange(n)]
            for _ in range(n)
        ]
        estimates.append(mean(sample))

    estimates.sort()

    lower = estimates[int(0.025 * len(estimates))]
    upper = estimates[int(0.975 * len(estimates))]

    return lower, upper


def sign_flip_test(differences):
    observed = abs(mean(differences))
    n = len(differences)
    extreme = 0

    for _ in range(PERMUTATION_SAMPLES):
        permuted = sum(
            value if random.getrandbits(1) else -value
            for value in differences
        ) / n

        if abs(permuted) >= observed:
            extreme += 1

    return (extreme + 1) / (PERMUTATION_SAMPLES + 1)


def holm_adjust(p_values):
    ordered = sorted(
        enumerate(p_values),
        key=lambda item: item[1]
    )

    adjusted = [0.0] * len(p_values)
    running_max = 0.0
    count = len(p_values)

    for rank, (index, p_value) in enumerate(ordered):
        corrected = min(1.0, (count - rank) * p_value)
        running_max = max(running_max, corrected)
        adjusted[index] = running_max

    return adjusted


def main():
    report = json.loads(INPUT.read_text())
    questions = report["questions"]

    comparisons = [
        ("baseline", "max_facet"),
        ("baseline", "mean_facet"),
        ("mean_facet", "max_facet"),
    ]

    print("========== PAIRED MULTI-FACET STATISTICAL ANALYSIS ==========")
    print(f"Questions: {len(questions)}")
    print(f"Bootstrap samples: {BOOTSTRAP_SAMPLES}")
    print(f"Permutation samples: {PERMUTATION_SAMPLES}")

    primary_results = []

    for metric_name, metric_key in METRICS.items():
        for reference, candidate in comparisons:
            differences = [
                q["methods"][candidate]["metrics"][metric_key]
                - q["methods"][reference]["metrics"][metric_key]
                for q in questions
            ]

            wins = sum(x > 0 for x in differences)
            losses = sum(x < 0 for x in differences)
            ties = sum(x == 0 for x in differences)

            delta = mean(differences)
            ci_low, ci_high = bootstrap_ci(differences)
            p_value = sign_flip_test(differences)

            result = {
                "metric": metric_name,
                "reference": reference,
                "candidate": candidate,
                "delta": delta,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "p_value": p_value,
                "wins": wins,
                "ties": ties,
                "losses": losses,
            }

            primary_results.append(result)

    # Holm correction applies to the three primary max-vs-baseline tests.
    primary_indices = [
        i for i, result in enumerate(primary_results)
        if result["reference"] == "baseline"
        and result["candidate"] == "max_facet"
    ]

    adjusted = holm_adjust([
        primary_results[i]["p_value"]
        for i in primary_indices
    ])

    for index, adjusted_p in zip(primary_indices, adjusted):
        primary_results[index]["holm_adjusted_p"] = adjusted_p

    for result in primary_results:
        print(
            f"\n{result['candidate']} vs {result['reference']} "
            f"| {result['metric']}"
        )
        print(f"  Mean delta: {result['delta']:+.4f}")
        print(
            f"  95% bootstrap CI: "
            f"[{result['ci_low']:+.4f}, {result['ci_high']:+.4f}]"
        )
        print(f"  Sign-flip p-value: {result['p_value']:.5f}")

        if "holm_adjusted_p" in result:
            print(
                f"  Holm-adjusted p: "
                f"{result['holm_adjusted_p']:.5f}"
            )

        print(
            f"  Wins/Ties/Losses: "
            f"{result['wins']}/{result['ties']}/{result['losses']}"
        )

    output = {
        "n_questions": len(questions),
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "permutation_samples": PERMUTATION_SAMPLES,
        "random_seed": 42,
        "results": primary_results,
    }

    output_path = Path(
        "evals/results/statistical_multi_facet_analysis_v1.json"
    )
    output_path.write_text(json.dumps(output, indent=4))

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
