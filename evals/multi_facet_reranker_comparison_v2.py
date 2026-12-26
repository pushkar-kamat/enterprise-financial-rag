
import json
import runpy
from pathlib import Path
from statistics import mean

import torch
from sentence_transformers import CrossEncoder

ROOT = Path(__file__).resolve().parents[1]

FACETS_PATH = ROOT / "evals/datasets/multi_facet_queries_v2.json"
OUTPUT_PATH = ROOT / "evals/results/multi_facet_reranker_comparison_v2.json"
BASELINE_SCRIPT = ROOT / "evals/candidate_depth_comparison.py"

RERANKER_NAME = "BAAI/bge-reranker-v2-m3"
COLLECTION_NAME = "financial_policies_bge_large"
CANDIDATE_DEPTH = 50
FINAL_K = 5
BATCH_SIZE = 8

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def main():
    # Reuse verified retrieval and gold-evidence implementations.
    base = runpy.run_path(str(BASELINE_SCRIPT))

    qa_path = ROOT / "evals/datasets/financial_policy_qa.json"
    qa_data = json.loads(qa_path.read_text())
    facet_data = json.loads(FACETS_PATH.read_text())

    qa_questions = {q["id"]: q for q in qa_data}
    facet_questions = {
        q["id"]: q for q in facet_data["questions"]
    }

    if set(facet_questions) != {f"FP-{i:03d}" for i in range(1, 21)}:
        raise ValueError("Unexpected question IDs in facet dataset.")

    if not set(facet_questions).issubset(qa_questions):
        raise ValueError("Facet dataset contains unknown question IDs.")

    for qid, item in facet_questions.items():
        if not item.get("facets"):
            raise ValueError(f"{qid} must contain at least one facet.")

    gold_registry = base["GOLD_EVIDENCE"]
    retrieve_candidates = base["retrieve_candidates"]
    gold_chunk_keys = base["gold_chunk_keys"]
    gold_section_pairs = base["gold_section_pairs"]
    point_chunk_key = base["point_chunk_key"]
    ranking_metrics = base["ranking_metrics"]
    candidate_coverage = base["candidate_coverage"]
    validate_gold_against_qdrant = base["validate_gold_against_qdrant"]

    questions = [
        qa_questions[qid]
        for qid in facet_questions
    ]

    validate_gold_against_qdrant(questions)

    print("========== MULTI-FACET RERANKER EXPERIMENT ==========")
    print(f"Questions: {len(questions)}")
    print(f"Candidate depth: {CANDIDATE_DEPTH}")
    print(f"Final K: {FINAL_K}")
    print(f"Reranker: {RERANKER_NAME}")
    print(f"Device: {DEVICE}")

    reranker = CrossEncoder(
        RERANKER_NAME,
        max_length=512,
        device=DEVICE,
    )

    methods = ("baseline", "mean_facet", "max_facet")

    all_results = {
        method: []
        for method in methods
    }

    report = {
        "configuration": {
            "collection": COLLECTION_NAME,
            "reranker": RERANKER_NAME,
            "candidate_depth": CANDIDATE_DEPTH,
            "final_k": FINAL_K,
            "batch_size": BATCH_SIZE,
            "device": DEVICE,
            "facet_counts": {qid: len(item["facets"]) for qid, item in facet_questions.items()},
            "baseline": "Original question scored against each candidate.",
            "mean_facet": "Arithmetic mean of facet scores.",
            "max_facet": "Maximum facet score.",
            "candidate_pool": (
                "Top-50 dense candidates retrieved once using "
                "the original question. Identical pool for all methods."
            ),
            "gold_chunk_rule": (
                "Exact normalized document + section + chunk ID"
            ),
        },
        "questions": [],
    }

    for index, question in enumerate(questions, start=1):
        qid = question["id"]
        original_query = question["question"]
        facets = facet_questions[qid]["facets"]

        print(f"\n[{index}/{len(questions)}] {qid}")

        points = retrieve_candidates(original_query)

        if len(points) != CANDIDATE_DEPTH:
            raise RuntimeError(
                f"{qid}: expected {CANDIDATE_DEPTH} candidates, "
                f"received {len(points)}."
            )

        texts = []

        for point in points:
            text = (point.payload or {}).get("text", "").strip()

            if not text:
                raise ValueError(
                    f"Missing text for {qid}, point {point.id}"
                )

            texts.append(text)

        gold_chunks = gold_chunk_keys(question)
        gold_sections = gold_section_pairs(question)

        # Strategy 1: Original single-query baseline.
        baseline_pairs = [
            (original_query, text)
            for text in texts
        ]

        baseline_scores = reranker.predict(
            baseline_pairs,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
        )

        # Score each candidate against every facet.
        # Matrix shape: number of facets x number of candidates.
        facet_pairs = [
            (facet, text)
            for facet in facets
            for text in texts
        ]

        flat_facet_scores = reranker.predict(
            facet_pairs,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
        )

        if len(baseline_scores) != len(points):
            raise RuntimeError(f"Baseline score mismatch for {qid}.")

        if len(flat_facet_scores) != len(facets) * len(points):
            raise RuntimeError(f"Facet score mismatch for {qid}.")

        facet_matrix = [
            flat_facet_scores[
                i * len(points):(i + 1) * len(points)
            ]
            for i in range(len(facets))
        ]

        mean_scores = [
            float(mean(float(row[j]) for row in facet_matrix))
            for j in range(len(points))
        ]

        max_scores = [
            float(max(float(row[j]) for row in facet_matrix))
            for j in range(len(points))
        ]

        score_sets = {
            "baseline": [float(x) for x in baseline_scores],
            "mean_facet": mean_scores,
            "max_facet": max_scores,
        }

        dense_rank = {
            str(point.id): rank
            for rank, point in enumerate(points, start=1)
        }

        method_rankings = {}
        question_report = {
            "id": qid,
            "question": original_query,
            "facets": facets,
            "gold_chunk_count": len(gold_chunks),
            "gold_section_count": len(gold_sections),
            "candidate_coverage": candidate_coverage(
                points, gold_chunks, gold_sections
            ),
            "methods": {},
        }

        for method, scores in score_sets.items():
            scored = list(zip(points, scores))

            scored.sort(
                key=lambda item: item[1],
                reverse=True,
            )

            ranked_points = [
                point for point, _ in scored
            ]

            metrics = ranking_metrics(
                ranked_points,
                gold_chunks,
                gold_sections,
            )

            all_results[method].append(metrics)
            method_rankings[method] = {
                str(point.id): {
                    "rank": rank,
                    "score": score,
                }
                for rank, (point, score) in enumerate(
                    scored, start=1
                )
            }

            question_report["methods"][method] = {
                "metrics": metrics,
                "top5": [
                    {
                        "point_id": str(point.id),
                        "document": (point.payload or {}).get("document"),
                        "section": (point.payload or {}).get("section"),
                        "chunk_id": (point.payload or {}).get("chunk_id"),
                        "score": score,
                        "dense_rank": dense_rank[str(point.id)],
                        "is_gold_chunk": (
                            point_chunk_key(point) in gold_chunks
                        ),
                    }
                    for point, score in scored[:FINAL_K]
                ],
                "ranking": [
                    {
                        "rank": rank,
                        "point_id": str(point.id),
                        "document": (point.payload or {}).get("document"),
                        "section": (point.payload or {}).get("section"),
                        "chunk_id": (point.payload or {}).get("chunk_id"),
                        "score": score,
                        "is_gold_chunk": (
                            point_chunk_key(point) in gold_chunks
                        ),
                    }
                    for rank, (point, score) in enumerate(
                        scored, start=1
                    )
                ],
            }

        # Compare exact gold evidence positions across all strategies.
        gold_positions = []

        for document, section, chunk_id in gold_registry[qid]:
            key = base["chunk_key"](document, section, chunk_id)

            matching_point = next(
                (
                    point for point in points
                    if point_chunk_key(point) == key
                ),
                None,
            )

            record = {
                "document": document,
                "section": section,
                "chunk_id": chunk_id,
                "dense_rank": (
                    dense_rank[str(matching_point.id)]
                    if matching_point else None
                ),
            }

            for method in methods:
                record[f"{method}_rank"] = (
                    method_rankings[method][str(matching_point.id)]["rank"]
                    if matching_point else None
                )

            gold_positions.append(record)

        question_report["gold_evidence_positions"] = gold_positions
        report["questions"].append(question_report)

        for method in methods:
            metrics = question_report["methods"][method]["metrics"]
            print(
                f"{method:12s} | "
                f"Recall@5={metrics['gold_chunk_recall_at_5']:.3f} | "
                f"MRR@5={metrics['gold_chunk_mrr_at_5']:.3f}"
            )

    report["summary"] = {
        method: {
            "macro_average": {
                key: round(value, 6)
                for key, value in base["summarize"](
                    all_results[method]
                ).items()
            }
        }
        for method in methods
    }

    baseline = report["summary"]["baseline"]["macro_average"]

    report["summary"]["deltas_vs_baseline"] = {
        method: {
            metric: round(
                report["summary"][method]["macro_average"][metric]
                - baseline[metric],
                6,
            )
            for metric in baseline
        }
        for method in ("mean_facet", "max_facet")
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(report, indent=4, ensure_ascii=False)
    )

    print("\n========== AGGREGATE RESULTS ==========")

    for method in methods:
        metrics = report["summary"][method]["macro_average"]

        print(f"\n{method.upper()}")
        print(
            f"Gold chunk Recall@5: "
            f"{metrics['gold_chunk_recall_at_5']:.4f}"
        )
        print(
            f"Gold chunk MRR@5: "
            f"{metrics['gold_chunk_mrr_at_5']:.4f}"
        )
        print(
            f"Gold chunk Precision@5: "
            f"{metrics['gold_chunk_precision_at_5']:.4f}"
        )

    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
