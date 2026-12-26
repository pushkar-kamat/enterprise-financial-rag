import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT / "evals/datasets/retrieval_benchmark_v1.json"
OUTPUT_PATH = ROOT / "evals/results/hybrid_rrf_comparison_v2.json"

K_VALUES = (1, 3, 5, 10, 20)
RRF_K = 60


def load_json(path):
    with path.open() as file:
        return json.load(file)


def chunk_key(item):
    return (
        str(item["document"]),
        str(item["chunk_id"]),
    )


def validate_dataset(data):
    questions = data["questions"]

    if len(questions) != 20:
        raise ValueError(
            f"Expected 20 questions, found {len(questions)}"
        )

    question_ids = [q["id"] for q in questions]

    if len(question_ids) != len(set(question_ids)):
        raise ValueError("Duplicate question IDs.")

    total_candidates = 0

    for question in questions:
        qid = question["id"]
        candidates = question["candidates"]

        if len(candidates) != 20:
            raise ValueError(
                f"{qid}: expected 20 candidates, found {len(candidates)}"
            )

        keys = [chunk_key(c) for c in candidates]

        if len(keys) != len(set(keys)):
            raise ValueError(f"{qid}: duplicate candidate identities.")

        expected_ranks = set(range(1, 21))

        for rank_field in ("dense_rank", "reranked_rank"):
            ranks = {c[rank_field] for c in candidates}

            if ranks != expected_ranks:
                raise ValueError(
                    f"{qid}: invalid {rank_field} coverage: {ranks}"
                )

        for candidate in candidates:
            if candidate["relevance_grade"] not in (0, 1, 2):
                raise ValueError(
                    f"{qid}: invalid relevance grade."
                )

        total_candidates += len(candidates)

    if total_candidates != 400:
        raise ValueError(
            f"Expected 400 judgments, found {total_candidates}"
        )

    return questions


def reciprocal_rank_fusion(candidates):
    fused = []

    for candidate in candidates:
        dense_rank = candidate["dense_rank"]
        reranked_rank = candidate["reranked_rank"]

        score = (
            1.0 / (RRF_K + dense_rank)
            + 1.0 / (RRF_K + reranked_rank)
        )

        fused.append({
            **candidate,
            "rrf_score": score,
        })

    return sorted(
        fused,
        key=lambda item: (
            -item["rrf_score"],
            item["dense_rank"],
            item["reranked_rank"],
        ),
    )


def dcg_at_k(ranked, k):
    score = 0.0

    for rank, candidate in enumerate(ranked[:k], start=1):
        grade = candidate["relevance_grade"]
        gain = (2 ** grade) - 1
        score += gain / math.log2(rank + 1)

    return score


def ndcg_at_k(ranked, all_candidates, k):
    actual = dcg_at_k(ranked, k)

    ideal = sorted(
        (c["relevance_grade"] for c in all_candidates),
        reverse=True,
    )

    ideal_dcg = sum(
        ((2 ** grade) - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(ideal[:k], start=1)
    )

    return actual / ideal_dcg if ideal_dcg else 0.0


def precision_at_k(ranked, k, direct=False):
    selected = ranked[:k]

    if direct:
        relevant = sum(
            c["relevance_grade"] == 2 for c in selected
        )
    else:
        relevant = sum(
            c["relevance_grade"] >= 1 for c in selected
        )

    return relevant / k


def recall_at_k(ranked, all_candidates, k, direct=False):
    if direct:
        total_relevant = sum(
            c["relevance_grade"] == 2 for c in all_candidates
        )
        retrieved = sum(
            c["relevance_grade"] == 2 for c in ranked[:k]
        )
    else:
        total_relevant = sum(
            c["relevance_grade"] >= 1 for c in all_candidates
        )
        retrieved = sum(
            c["relevance_grade"] >= 1 for c in ranked[:k]
        )

    return retrieved / total_relevant if total_relevant else 0.0


def mrr_at_k(ranked, k, direct=False):
    for rank, candidate in enumerate(ranked[:k], start=1):
        grade = candidate["relevance_grade"]

        relevant = grade == 2 if direct else grade >= 1

        if relevant:
            return 1.0 / rank

    return 0.0


def evaluate_ranking(ranked, all_candidates):
    results = {}

    for k in K_VALUES:
        results[f"precision_any_at_{k}"] = precision_at_k(
            ranked, k
        )
        results[f"precision_direct_at_{k}"] = precision_at_k(
            ranked, k, direct=True
        )
        results[f"recall_any_at_{k}"] = recall_at_k(
            ranked, all_candidates, k
        )
        results[f"recall_direct_at_{k}"] = recall_at_k(
            ranked, all_candidates, k, direct=True
        )
        results[f"mrr_any_at_{k}"] = mrr_at_k(
            ranked, k
        )
        results[f"mrr_direct_at_{k}"] = mrr_at_k(
            ranked, k, direct=True
        )
        results[f"ndcg_at_{k}"] = ndcg_at_k(
            ranked, all_candidates, k
        )

    return results


def summarize(question_results):
    metric_names = question_results[0].keys()

    return {
        metric: mean(result[metric] for result in question_results)
        for metric in metric_names
    }


def compare_methods(methods, k=5):
    metrics = (
        f"precision_direct_at_{k}",
        f"recall_direct_at_{k}",
        f"mrr_direct_at_{k}",
        f"ndcg_at_{k}",
    )

    comparisons = {}

    for metric in metrics:
        values = {
            method: methods[method][metric]
            for method in methods
        }

        comparisons[metric] = values

    return comparisons


def main():
    data = load_json(DATASET_PATH)
    questions = validate_dataset(data)

    print("========== HYBRID RRF V2 ==========")
    print(f"Questions: {len(questions)}")
    print("Judgments: 400")
    print(f"RRF constant: {RRF_K}")
    print(f"K values: {K_VALUES}")

    method_results = {
        "dense": [],
        "cross_encoder": [],
        "hybrid_rrf": [],
    }

    report = {
        "metadata": {
            "experiment": "Hybrid RRF comparison v2",
            "dataset": "retrieval_benchmark_v1.json",
            "question_count": len(questions),
            "candidate_count": 400,
            "candidate_pool": (
                "Top 20 dense-retrieved candidates per question"
            ),
            "rrf_constant": RRF_K,
            "k_values": list(K_VALUES),
            "relevance_grades": {
                "0": "Irrelevant",
                "1": "Partial or contextual support",
                "2": "Direct supporting evidence",
            },
        },
        "questions": [],
    }

    for question in questions:
        qid = question["id"]
        candidates = question["candidates"]

        dense_ranked = sorted(
            candidates,
            key=lambda c: c["dense_rank"],
        )

        cross_ranked = sorted(
            candidates,
            key=lambda c: c["reranked_rank"],
        )

        hybrid_ranked = reciprocal_rank_fusion(candidates)

        rankings = {
            "dense": dense_ranked,
            "cross_encoder": cross_ranked,
            "hybrid_rrf": hybrid_ranked,
        }

        question_metrics = {}

        for method, ranking in rankings.items():
            metrics = evaluate_ranking(ranking, candidates)
            method_results[method].append(metrics)
            question_metrics[method] = metrics

        hybrid_top5 = []

        for candidate in hybrid_ranked[:5]:
            hybrid_top5.append({
                "document": candidate["document"],
                "section": candidate["section"],
                "chunk_id": candidate["chunk_id"],
                "dense_rank": candidate["dense_rank"],
                "reranked_rank": candidate["reranked_rank"],
                "rrf_score": candidate["rrf_score"],
                "relevance_grade": candidate["relevance_grade"],
            })

        report["questions"].append({
            "id": qid,
            "question": question["question"],
            "metrics": question_metrics,
            "hybrid_top5": hybrid_top5,
        })

    summaries = {
        method: summarize(results)
        for method, results in method_results.items()
    }

    report["summary"] = summaries

    report["deltas_vs_dense"] = {
        metric: summaries["hybrid_rrf"][metric]
        - summaries["dense"][metric]
        for metric in summaries["dense"]
    }

    report["deltas_vs_cross_encoder"] = {
        metric: summaries["hybrid_rrf"][metric]
        - summaries["cross_encoder"][metric]
        for metric in summaries["cross_encoder"]
    }

    report["comparisons_at_5"] = compare_methods(summaries, k=5)

    # Question-level wins, ties and losses for NDCG@5.
    wins = {"vs_dense": 0, "vs_cross_encoder": 0}
    ties = {"vs_dense": 0, "vs_cross_encoder": 0}
    losses = {"vs_dense": 0, "vs_cross_encoder": 0}

    for question in report["questions"]:
        hybrid = question["metrics"]["hybrid_rrf"]["ndcg_at_5"]
        dense = question["metrics"]["dense"]["ndcg_at_5"]
        cross = question["metrics"]["cross_encoder"]["ndcg_at_5"]

        for label, baseline in (
            ("vs_dense", dense),
            ("vs_cross_encoder", cross),
        ):
            delta = hybrid - baseline

            if delta > 1e-10:
                wins[label] += 1
            elif delta < -1e-10:
                losses[label] += 1
            else:
                ties[label] += 1

    report["ndcg_at_5_outcomes"] = {
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )

    print("\n========== MACRO AVERAGE RESULTS ==========")

    print(
        f"{'Metric':<25}"
        f"{'Dense':>12}"
        f"{'Cross-Enc.':>14}"
        f"{'Hybrid RRF':>14}"
    )

    primary_metrics = (
        "mrr_direct_at_5",
        "precision_direct_at_5",
        "recall_direct_at_5",
        "ndcg_at_5",
    )

    for metric in primary_metrics:
        print(
            f"{metric:<25}"
            f"{summaries['dense'][metric]:>12.4f}"
            f"{summaries['cross_encoder'][metric]:>14.4f}"
            f"{summaries['hybrid_rrf'][metric]:>14.4f}"
        )

    print("\n========== DELTA VS DENSE ==========")

    for metric in primary_metrics:
        print(
            f"{metric:<25}"
            f"{report['deltas_vs_dense'][metric]:+.4f}"
        )

    print("\n========== DELTA VS CROSS-ENCODER ==========")

    for metric in primary_metrics:
        print(
            f"{metric:<25}"
            f"{report['deltas_vs_cross_encoder'][metric]:+.4f}"
        )

    print("\n========== NDCG@5 QUESTION OUTCOMES ==========")
    print("Wins:", wins)
    print("Ties:", ties)
    print("Losses:", losses)

    print("\n========== TARGET QUESTIONS ==========")

    for qid in ("FP-013", "FP-015"):
        question = next(
            (q for q in report["questions"] if q["id"] == qid),
            None,
        )

        if question is None:
            continue

        print(f"\n{qid}: {question['question']}")

        for method in ("dense", "cross_encoder", "hybrid_rrf"):
            metrics = question["metrics"][method]
            print(
                f"{method:<15}"
                f"MRR={metrics['mrr_direct_at_5']:.4f} "
                f"NDCG={metrics['ndcg_at_5']:.4f} "
                f"Direct P={metrics['precision_direct_at_5']:.4f}"
            )

        print("Hybrid top 5:")

        for item in question["hybrid_top5"]:
            print(
                f"  Rank evidence grade={item['relevance_grade']} "
                f"| Dense={item['dense_rank']} "
                f"| Reranked={item['reranked_rank']} "
                f"| Chunk={item['chunk_id']} "
                f"| {item['section']}"
            )

    print(f"\nReport saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
