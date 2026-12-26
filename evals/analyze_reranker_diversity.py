import json
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "evals/results/candidate_depth_comparison_v1.json"
OUTPUT_PATH = ROOT / "evals/results/reranker_diversity_analysis_v1.json"

DEPTH = "50"


def section_key(item):
    return (
        (item.get("document") or "").strip().casefold(),
        (item.get("section") or "").strip().casefold(),
    )


def analyze_question(question):
    depth_data = question["depths"][DEPTH]
    top5 = depth_data["reranked_top5"]

    section_counts = Counter(section_key(item) for item in top5)
    document_counts = Counter(
        (item.get("document") or "").strip().casefold()
        for item in top5
    )

    gold_chunks_found = sum(
        item["is_gold_chunk"] for item in top5
    )

    gold_sections_found = {
        section_key(item)
        for item in top5
        if item["is_gold_section"]
    }

    return {
        "id": question["id"],
        "question": question["question"],
        "unique_sections": len(section_counts),
        "max_chunks_from_one_section": (
            max(section_counts.values()) if section_counts else 0
        ),
        "unique_documents": len(document_counts),
        "all_five_from_one_document": (
            len(top5) == 5 and len(document_counts) == 1
        ),
        "gold_chunks_found_at_5": gold_chunks_found,
        "gold_chunk_count": question["gold_chunk_count"],
        "gold_chunk_recall_at_5": (
            gold_chunks_found / question["gold_chunk_count"]
            if question["gold_chunk_count"] else 0
        ),
        "gold_sections_found_at_5": len(gold_sections_found),
        "gold_section_count": question["gold_section_count"],
        "gold_section_recall_at_5": (
            len(gold_sections_found) / question["gold_section_count"]
            if question["gold_section_count"] else 0
        ),
        "top5_sections": [
            {
                "document": item["document"],
                "section": item["section"],
                "chunk_id": item["chunk_id"],
                "is_gold_chunk": item["is_gold_chunk"],
                "is_gold_section": item["is_gold_section"],
            }
            for item in top5
        ],
    }


def main():
    report = json.loads(INPUT_PATH.read_text())

    questions = [
        analyze_question(question)
        for question in report["questions"]
    ]

    summary = {
        "question_count": len(questions),
        "average_unique_sections": mean(
            q["unique_sections"] for q in questions
        ),
        "average_max_chunks_from_one_section": mean(
            q["max_chunks_from_one_section"] for q in questions
        ),
        "questions_with_all_five_from_one_document": sum(
            q["all_five_from_one_document"] for q in questions
        ),
        "average_gold_chunk_recall_at_5": mean(
            q["gold_chunk_recall_at_5"] for q in questions
        ),
        "average_gold_section_recall_at_5": mean(
            q["gold_section_recall_at_5"] for q in questions
        ),
    }

    output = {
        "configuration": {
            "source": str(INPUT_PATH),
            "candidate_depth": int(DEPTH),
            "final_k": 5,
        },
        "summary": summary,
        "questions": questions,
    }

    OUTPUT_PATH.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n"
    )

    print("\n========== RERANKER DIVERSITY ANALYSIS ==========")
    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\n========== QUESTION-LEVEL RESULTS ==========")

    for q in questions:
        print(
            f"{q['id']} | "
            f"sections={q['unique_sections']} | "
            f"max_section_chunks={q['max_chunks_from_one_section']} | "
            f"gold_chunk_recall={q['gold_chunk_recall_at_5']:.2f} | "
            f"gold_section_recall={q['gold_section_recall_at_5']:.2f}"
        )

    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()