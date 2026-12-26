
import json
from collections import Counter
from pathlib import Path

BENCHMARK_PATH = Path(
    "evals/results/retrieval_holdout_reranker_benchmark_v1.json"
)

CANDIDATES_PATH = Path(
    "evals/results/retrieval_holdout_candidates_v1.json"
)

GRADING_PATH = Path(
    "evals/results/retrieval_holdout_grading_report_v1.json"
)

OUTPUT_PATH = Path(
    "evals/results/retrieval_holdout_regression_audit_v1.json"
)

REGRESSION_IDS = {"HO-017", "HO-011", "HO-010", "HO-005", "HO-001"}


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    with path.open(encoding="utf-8") as f:
        return json.load(f)


def chunk_key(chunk):
    return (
        chunk["document"],
        chunk["section"],
        chunk["chunk_id"],
    )


def main():
    benchmark = load_json(BENCHMARK_PATH)
    candidates_data = load_json(CANDIDATES_PATH)
    grading_data = load_json(GRADING_PATH)

    candidate_questions = candidates_data["questions"]
    grading_questions = grading_data["questions"]

    candidate_map = {
        q["id"]: q["all_candidates"]
        for q in candidate_questions
    }

    grading_map = {
        q["id"]: q["chunks"]
        for q in grading_questions
    }

    dense_map = {
        q["question_id"]: q
        for q in benchmark["dense_baseline"]["per_question"]
    }

    reranked_map = {
        q["question_id"]: q
        for q in benchmark["crossencoder_reranked"]["per_question"]
    }

    audit = []

    for qid in sorted(REGRESSION_IDS):
        if qid not in candidate_map or qid not in grading_map:
            raise KeyError(f"Missing candidate or grading data for {qid}")

        candidates = candidate_map[qid]
        grades = grading_map[qid]

        grade_lookup = {
            chunk_key(chunk): chunk["relevance_grade"]
            for chunk in grades
        }

        # Reconstruct dense top-5 from the original candidate ranking.
        dense_top5 = sorted(
            candidates,
            key=lambda x: x["dense_rank"]
        )[:5]

        dense_results = []

        for chunk in dense_top5:
            key = chunk_key(chunk)

            if key not in grade_lookup:
                raise KeyError(f"Missing relevance grade: {qid} {key}")

            dense_results.append({
                "document": chunk["document"],
                "section": chunk["section"],
                "chunk_id": chunk["chunk_id"],
                "dense_rank": chunk["dense_rank"],
                "relevance_grade": grade_lookup[key],
            })

        # CrossEncoder top-5 from the existing benchmark.
        crossencoder_top5 = reranked_map[qid]["top_5"]

        crossencoder_results = []

        for chunk in crossencoder_top5:
            crossencoder_results.append({
                "document": chunk["document"],
                "section": chunk["section"],
                "chunk_id": chunk["chunk_id"],
                "dense_rank": chunk["dense_rank"],
                "cross_encoder_score": chunk["cross_encoder_score"],
                "relevance_grade": chunk["relevance_grade"],
            })

        dense_keys = {
            chunk_key(chunk)
            for chunk in dense_results
        }

        reranked_keys = {
            chunk_key(chunk)
            for chunk in crossencoder_results
        }

        dense_grades = [
            x["relevance_grade"] for x in dense_results
        ]

        reranked_grades = [
            x["relevance_grade"] for x in crossencoder_results
        ]

        dense_metrics = dense_map[qid]["metrics"]
        reranked_metrics = reranked_map[qid]["metrics"]

        item = {
            "question_id": qid,
            "question": next(
                q["question"]
                for q in candidate_questions
                if q["id"] == qid
            ),
            "ndcg_dense": dense_metrics["ndcg@5"],
            "ndcg_reranked": reranked_metrics["ndcg@5"],
            "ndcg_delta": (
                reranked_metrics["ndcg@5"]
                - dense_metrics["ndcg@5"]
            ),
            "dense_top5": dense_results,
            "crossencoder_top5": crossencoder_results,
            "comparison": {
                "overlap_count": len(dense_keys & reranked_keys),
                "dense_only_count": len(dense_keys - reranked_keys),
                "reranked_only_count": len(reranked_keys - dense_keys),
                "dense_grade_distribution": dict(
                    Counter(dense_grades)
                ),
                "reranked_grade_distribution": dict(
                    Counter(reranked_grades)
                ),
            },
        }

        audit.append(item)

        print("\n" + "=" * 75)
        print(qid, "| nDCG delta:", f"{item['ndcg_delta']:+.4f}")
        print("Question:", item["question"])

        print("\nDENSE TOP-5")
        for i, chunk in enumerate(dense_results, 1):
            print(
                f"{i}. Grade={chunk['relevance_grade']} | "
                f"Dense rank={chunk['dense_rank']} | "
                f"{chunk['section']} | "
                f"Chunk={chunk['chunk_id']}"
            )

        print("\nCROSSENCODER TOP-5")
        for i, chunk in enumerate(crossencoder_results, 1):
            print(
                f"{i}. Grade={chunk['relevance_grade']} | "
                f"CE score={chunk['cross_encoder_score']:.4f} | "
                f"Original dense rank={chunk['dense_rank']} | "
                f"{chunk['section']} | "
                f"Chunk={chunk['chunk_id']}"
            )

        print("\nComparison:", item["comparison"])

    report = {
        "metadata": {
            "audit_name": "reranker_regression_audit_v1",
            "question_count": len(audit),
            "source_benchmark": str(BENCHMARK_PATH),
            "relevance_source": "Provisional Gemini-assisted grades",
        },
        "questions": audit,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 75)
    print("REGRESSION AUDIT COMPLETE")
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
