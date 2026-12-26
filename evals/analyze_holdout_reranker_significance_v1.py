
"""
Paired statistical significance analysis for the holdout reranker.

Input:
    evals/results/retrieval_holdout_reranker_benchmark_v1.json

Output:
    evals/results/retrieval_holdout_significance_v1.json

Method:
    - Paired bootstrap over 24 questions.
    - 10,000 bootstrap iterations.
    - 95% percentile confidence intervals.
    - Per-question wins, ties, and regressions.
    - No model inference or API calls.
"""

import json
from pathlib import Path

import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_PATH = Path(
    "evals/results/retrieval_holdout_reranker_benchmark_v1.json"
)

OUTPUT_PATH = Path(
    "evals/results/retrieval_holdout_significance_v1.json"
)

N_BOOTSTRAP = 10_000
CONFIDENCE_LEVEL = 0.95
RANDOM_SEED = 42
TIE_TOLERANCE = 1e-12

METRICS = [
    "precision@5",
    "recall@5",
    "mrr@5",
    "ndcg@5",
]


# ============================================================
# DATA LOADING AND VALIDATION
# ============================================================

def load_benchmark():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Missing input: {INPUT_PATH}")

    with INPUT_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)

    required_keys = [
        "metadata",
        "dense_baseline",
        "crossencoder_reranked",
    ]

    for key in required_keys:
        if key not in data:
            raise KeyError(f"Missing top-level key: {key}")

    dense_questions = data["dense_baseline"]["per_question"]
    reranked_questions = data["crossencoder_reranked"]["per_question"]

    if not isinstance(dense_questions, list):
        raise TypeError("dense_baseline.per_question must be a list")

    if not isinstance(reranked_questions, list):
        raise TypeError("crossencoder_reranked.per_question must be a list")

    if len(dense_questions) != len(reranked_questions):
        raise ValueError("Dense and reranked question counts differ")

    dense_map = {
        q["question_id"]: q["metrics"]
        for q in dense_questions
    }

    reranked_map = {
        q["question_id"]: q["metrics"]
        for q in reranked_questions
    }

    if len(dense_map) != len(dense_questions):
        raise ValueError("Duplicate question IDs in dense results")

    if len(reranked_map) != len(reranked_questions):
        raise ValueError("Duplicate question IDs in reranked results")

    if set(dense_map) != set(reranked_map):
        raise ValueError("Dense and reranked question IDs do not match")

    return data, dense_map, reranked_map


# ============================================================
# BOOTSTRAP ANALYSIS
# ============================================================

def analyze_metric(dense, reranked, rng):
    dense = np.asarray(dense, dtype=np.float64)
    reranked = np.asarray(reranked, dtype=np.float64)

    if len(dense) != len(reranked):
        raise ValueError("Metric arrays have different lengths")

    if not np.all(np.isfinite(dense)):
        raise ValueError("Non-finite dense metric values")

    if not np.all(np.isfinite(reranked)):
        raise ValueError("Non-finite reranked metric values")

    n = len(dense)
    deltas = reranked - dense

    bootstrap_deltas = np.empty(N_BOOTSTRAP)

    for i in range(N_BOOTSTRAP):
        # Same sampled question indices for both systems.
        indices = rng.integers(0, n, size=n)

        bootstrap_deltas[i] = np.mean(
            reranked[indices] - dense[indices]
        )

    alpha = 1.0 - CONFIDENCE_LEVEL

    lower = float(
        np.percentile(bootstrap_deltas, alpha / 2 * 100)
    )

    upper = float(
        np.percentile(bootstrap_deltas, (1 - alpha / 2) * 100)
    )

    wins = int(np.sum(deltas > TIE_TOLERANCE))
    losses = int(np.sum(deltas < -TIE_TOLERANCE))
    ties = int(n - wins - losses)

    return {
        "dense_mean": float(np.mean(dense)),
        "reranked_mean": float(np.mean(reranked)),
        "mean_delta": float(np.mean(deltas)),
        "median_question_delta": float(np.median(deltas)),
        "bootstrap_95_ci": {
            "lower": lower,
            "upper": upper,
        },
        "ci_includes_zero": bool(lower <= 0 <= upper),
        "question_outcomes": {
            "improved": wins,
            "unchanged": ties,
            "regressed": losses,
        },
        "bootstrap_iterations": N_BOOTSTRAP,
    }


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 65)
    print("HOLDOUT RERANKER STATISTICAL SIGNIFICANCE ANALYSIS")
    print("=" * 65)

    data, dense_map, reranked_map = load_benchmark()

    question_ids = sorted(dense_map.keys())
    question_count = len(question_ids)

    expected_count = data["metadata"].get("question_count")

    if expected_count is not None and question_count != expected_count:
        raise ValueError(
            f"Expected {expected_count} questions, found {question_count}"
        )

    print(f"Questions: {question_count}")
    print(f"Bootstrap iterations: {N_BOOTSTRAP}")
    print(f"Confidence level: {CONFIDENCE_LEVEL:.0%}")
    print("Resampling unit: question (paired)")

    rng = np.random.default_rng(RANDOM_SEED)

    results = {}

    # --------------------------------------------------------
    # Analyze all metrics
    # --------------------------------------------------------

    print("\n" + "-" * 65)
    print("METRIC RESULTS")
    print("-" * 65)

    for metric in METRICS:
        dense_values = []
        reranked_values = []

        for qid in question_ids:
            dense_metrics = dense_map[qid]
            reranked_metrics = reranked_map[qid]

            if metric not in dense_metrics or metric not in reranked_metrics:
                raise KeyError(f"{qid}: Missing metric {metric}")

            dense_values.append(float(dense_metrics[metric]))
            reranked_values.append(float(reranked_metrics[metric]))

        result = analyze_metric(
            dense_values,
            reranked_values,
            rng,
        )

        results[metric] = result

        ci = result["bootstrap_95_ci"]
        outcomes = result["question_outcomes"]

        print(f"\n{metric.upper()}")
        print(f"  Dense mean:       {result['dense_mean']:.4f}")
        print(f"  Reranked mean:    {result['reranked_mean']:.4f}")
        print(f"  Mean delta:       {result['mean_delta']:+.4f}")
        print(f"  Median delta:     {result['median_question_delta']:+.4f}")

        print(
            f"  95% bootstrap CI: "
            f"[{ci['lower']:+.4f}, {ci['upper']:+.4f}]"
        )

        print(
            f"  Improved: {outcomes['improved']} | "
            f"Tied: {outcomes['unchanged']} | "
            f"Regressed: {outcomes['regressed']}"
        )

        print(f"  CI includes zero: {result['ci_includes_zero']}")

    # --------------------------------------------------------
    # Per-question nDCG analysis
    # --------------------------------------------------------

    print("\n" + "-" * 65)
    print("PER-QUESTION nDCG@5 ANALYSIS")
    print("-" * 65)

    ndcg_analysis = []

    for qid in question_ids:
        dense = float(dense_map[qid]["ndcg@5"])
        reranked = float(reranked_map[qid]["ndcg@5"])
        delta = reranked - dense

        if delta > TIE_TOLERANCE:
            status = "improved"
        elif delta < -TIE_TOLERANCE:
            status = "regressed"
        else:
            status = "unchanged"

        ndcg_analysis.append({
            "question_id": qid,
            "dense_ndcg@5": dense,
            "reranked_ndcg@5": reranked,
            "delta": delta,
            "status": status,
        })

        print(f"{qid}: {delta:+.4f} ({status})")

    sorted_questions = sorted(
        ndcg_analysis,
        key=lambda x: x["delta"],
    )

    largest_regressions = sorted_questions[:5]
    largest_improvements = sorted_questions[-5:][::-1]

    print("\nLargest regressions:")
    for item in largest_regressions:
        print(f"  {item['question_id']}: {item['delta']:+.4f}")

    print("\nLargest improvements:")
    for item in largest_improvements:
        print(f"  {item['question_id']}: {item['delta']:+.4f}")

    # --------------------------------------------------------
    # Save report
    # --------------------------------------------------------

    report = {
        "metadata": {
            "analysis_name": "holdout_reranker_paired_bootstrap",
            "source_file": str(INPUT_PATH),
            "question_count": question_count,
            "bootstrap_iterations": N_BOOTSTRAP,
            "confidence_level": CONFIDENCE_LEVEL,
            "random_seed": RANDOM_SEED,
            "resampling_unit": "question",
            "method": "paired percentile bootstrap",
            "reranker_model": data["metadata"].get("reranker_model"),
            "relevance_source": data["metadata"].get("relevance_source"),
            "limitations": [
                "Only 24 holdout questions were evaluated.",
                "Relevance labels are provisional Gemini-assisted grades.",
                "Bootstrap intervals quantify question-sample variation, "
                "not relevance-label uncertainty or systematic judge bias.",
                "These intervals are descriptive and do not establish "
                "causal or universal superiority."
            ],
        },
        "metrics": results,
        "ndcg_question_analysis": {
            "all_questions": ndcg_analysis,
            "largest_regressions": largest_regressions,
            "largest_improvements": largest_improvements,
        },
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 65)
    print("ANALYSIS COMPLETE")
    print("=" * 65)
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
