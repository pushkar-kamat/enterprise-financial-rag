import json
from pathlib import Path
from statistics import mean

import torch
from sentence_transformers import CrossEncoder

from financial_rag.embeddings.model import embedding_model
from financial_rag.vectorstore.qdrant import qdrant_client

ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT / "evals/datasets/financial_policy_qa.json"
OUTPUT_PATH = ROOT / "evals/results/candidate_depth_comparison_v1.json"

COLLECTION_NAME = "financial_policies_bge_large"
RERANKER_NAME = "BAAI/bge-reranker-v2-m3"

CANDIDATE_DEPTHS = (20, 30, 50)
FINAL_K = 5
MAX_CANDIDATES = max(CANDIDATE_DEPTHS)

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"



def normalize(value):
    return " ".join(str(value or "").strip().casefold().split())


# Explicit, verified gold evidence.
# Each record: (document, section, chunk_id)
GOLD_EVIDENCE = {
    "FP-001": [
        ("01_Credit_Risk_Policy_CRP-001_v2.0.docx",
         "9. DTI, FOIR and Existing Obligations", 28),
    ],
    "FP-002": [
        ("02_Credit_Exception_Procedure_CEP-006_v1.3.docx",
         "6. Personal-Loan DTI Exception Bands", 19),
        ("03_Credit_Delegated_Authority_Schedule_CDAS-007_v2.1.docx",
         "8. Exception Authority", 25),
    ],
    "FP-003": [
        ("02_Credit_Exception_Procedure_CEP-006_v1.3.docx",
         "6. Personal-Loan DTI Exception Bands", 19),
        ("01_Credit_Risk_Policy_CRP-001_v2.0.docx",
         "9. DTI, FOIR and Existing Obligations", 28),
    ],
    "FP-004": [
        ("01_Credit_Risk_Policy_CRP-001_v2.0.docx",
         "9. DTI, FOIR and Existing Obligations", 28),
        ("02_Credit_Exception_Procedure_CEP-006_v1.3.docx",
         "6. Personal-Loan DTI Exception Bands", 19),
        ("02_Credit_Exception_Procedure_CEP-006_v1.3.docx",
         "6. Personal-Loan DTI Exception Bands", 20),
    ],
    "FP-005": [
        ("01_Credit_Risk_Policy_CRP-001_v2.0.docx",
         "9. DTI, FOIR and Existing Obligations", 29),
        ("04_Loan_Origination_Policy_LOP-002_v2.3.docx",
         "10. Affordability Assessment", 31),
        ("04_Loan_Origination_Policy_LOP-002_v2.3.docx",
         "10. Affordability Assessment", 32),
        ("02_Credit_Exception_Procedure_CEP-006_v1.3.docx",
         "6. Personal-Loan DTI Exception Bands", 20),
    ],
    "FP-006": [
        ("01_Credit_Risk_Policy_CRP-001_v2.0.docx",
         "Appendix C — Historical Threshold and Transition Record", 66),
        ("01_Credit_Risk_Policy_CRP-001_v2.0.docx",
         "Appendix C — Historical Threshold and Transition Record", 73),
    ],
    "FP-007": [
        ("01_Credit_Risk_Policy_CRP-001_v2.0.docx",
         "Appendix C — Historical Threshold and Transition Record", 73),
    ],
    "FP-008": [
        ("01_Credit_Risk_Policy_CRP-001_v2.0.docx",
         "Appendix C — Historical Threshold and Transition Record", 66),
        ("01_Credit_Risk_Policy_CRP-001_v2.0.docx",
         "Appendix C — Historical Threshold and Transition Record", 73),
    ],
    "FP-009": [
        ("01_Credit_Risk_Policy_CRP-001_v2.0.docx",
         "13. Credit Approval and Delegated Authority", 40),
        ("03_Credit_Delegated_Authority_Schedule_CDAS-007_v2.1.docx",
         "4. Personal Loan Authority", 13),
    ],
    "FP-010": [
        ("02_Credit_Exception_Procedure_CEP-006_v1.3.docx",
         "8. Approval Routing and Delegated Authority", 25),
        ("02_Credit_Exception_Procedure_CEP-006_v1.3.docx",
         "8. Approval Routing and Delegated Authority", 26),
        ("03_Credit_Delegated_Authority_Schedule_CDAS-007_v2.1.docx",
         "8. Exception Authority", 25),
        ("03_Credit_Delegated_Authority_Schedule_CDAS-007_v2.1.docx",
         "8. Exception Authority", 26),
    ],
    "FP-011": [
        ("01_Credit_Risk_Policy_CRP-001_v2.0.docx",
         "13. Credit Approval and Delegated Authority", 40),
        ("03_Credit_Delegated_Authority_Schedule_CDAS-007_v2.1.docx",
         "4. Personal Loan Authority", 13),
    ],
    "FP-012": [
        ("03_Credit_Delegated_Authority_Schedule_CDAS-007_v2.1.docx",
         "4. Personal Loan Authority", 14),
    ],
    "FP-013": [
        ("01_Credit_Risk_Policy_CRP-001_v2.0.docx",
         "14. Credit Exceptions, Overrides and Manual Underwriting", 43),
        ("02_Credit_Exception_Procedure_CEP-006_v1.3.docx",
         "13. Breach versus Exception", 40),
    ],
    "FP-014": [
        ("02_Credit_Exception_Procedure_CEP-006_v1.3.docx",
         "13. Breach versus Exception", 40),
    ],
    "FP-015": [
        ("02_Credit_Exception_Procedure_CEP-006_v1.3.docx",
         "6. Personal-Loan DTI Exception Bands", 20),
        ("04_Loan_Origination_Policy_LOP-002_v2.3.docx",
         "10. Affordability Assessment", 32),
    ],
    "FP-016": [
        ("01_Credit_Risk_Policy_CRP-001_v2.0.docx",
         "9. DTI, FOIR and Existing Obligations", 29),
        ("04_Loan_Origination_Policy_LOP-002_v2.3.docx",
         "10. Affordability Assessment", 31),
        ("04_Loan_Origination_Policy_LOP-002_v2.3.docx",
         "10. Affordability Assessment", 32),
    ],
    "FP-017": [
        ("04_Loan_Origination_Policy_LOP-002_v2.3.docx",
         "14. Manual Underwriting", 43),
        ("04_Loan_Origination_Policy_LOP-002_v2.3.docx",
         "14. Manual Underwriting", 44),
    ],
    "FP-018": [
        ("04_Loan_Origination_Policy_LOP-002_v2.3.docx",
         "15. Approval and Conditions", 46),
        ("04_Loan_Origination_Policy_LOP-002_v2.3.docx",
         "15. Approval and Conditions", 47),
    ],
    "FP-019": [
        ("04_Loan_Origination_Policy_LOP-002_v2.3.docx",
         "17. Amended Applications and Exceptions", 52),
        ("04_Loan_Origination_Policy_LOP-002_v2.3.docx",
         "17. Amended Applications and Exceptions", 53),
    ],
    "FP-020": [
        ("01_Credit_Risk_Policy_CRP-001_v2.0.docx",
         "14. Credit Exceptions, Overrides and Manual Underwriting", 44),
    ],
}


def chunk_key(document, section, chunk_id):
    return (
        normalize(document),
        normalize(section),
        str(chunk_id),
    )


def gold_chunk_keys(question):
    return {
        chunk_key(document, section, chunk_id)
        for document, section, chunk_id in GOLD_EVIDENCE[question["id"]]
    }


def gold_section_pairs(question):
    return {
        (normalize(document), normalize(section))
        for document, section, _ in GOLD_EVIDENCE[question["id"]]
    }


def point_chunk_key(point):
    payload = point.payload or {}
    return chunk_key(
        payload.get("document"),
        payload.get("section"),
        payload.get("chunk_id"),
    )


def retrieve_candidates(question):
    query_embedding = embedding_model.encode(
        question,
        normalize_embeddings=True,
    ).tolist()

    result = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=MAX_CANDIDATES,
        with_payload=True,
    )

    return result.points


def point_section_key(point):
    payload = point.payload or {}
    return (
        normalize(payload.get("document")),
        normalize(payload.get("section")),
    )


def is_chunk_relevant(point, gold_chunks):
    return point_chunk_key(point) in gold_chunks


def is_section_relevant(point, gold_sections):
    return point_section_key(point) in gold_sections


def ranking_metrics(ranked_points, gold_chunks, gold_sections):
    selected = ranked_points[:FINAL_K]

    relevant_chunk_ranks = [
        rank
        for rank, point in enumerate(selected, start=1)
        if is_chunk_relevant(point, gold_chunks)
    ]

    relevant_section_ranks = [
        rank
        for rank, point in enumerate(selected, start=1)
        if is_section_relevant(point, gold_sections)
    ]

    unique_relevant_chunks = {
        point_chunk_key(point)
        for point in selected
        if is_chunk_relevant(point, gold_chunks)
    }

    unique_relevant_sections = {
        point_section_key(point)
        for point in selected
        if is_section_relevant(point, gold_sections)
    }

    return {
        "gold_chunk_hit_at_5": float(bool(relevant_chunk_ranks)),
        "gold_chunk_precision_at_5": (
            len(unique_relevant_chunks) / FINAL_K
        ),
        "gold_chunk_recall_at_5": (
            len(unique_relevant_chunks) / len(gold_chunks)
            if gold_chunks else 0.0
        ),
        "gold_chunk_mrr_at_5": (
            1.0 / relevant_chunk_ranks[0]
            if relevant_chunk_ranks else 0.0
        ),
        "section_hit_at_5": float(bool(relevant_section_ranks)),
        "section_precision_at_5": (
            len(unique_relevant_sections) / FINAL_K
        ),
        "section_recall_at_5": (
            len(unique_relevant_sections) / len(gold_sections)
            if gold_sections else 0.0
        ),
        "section_mrr_at_5": (
            1.0 / relevant_section_ranks[0]
            if relevant_section_ranks else 0.0
        ),
    }


def summarize(results):
    if not results:
        raise ValueError("Cannot summarize empty results.")

    metrics = results[0].keys()

    if any(item.keys() != results[0].keys() for item in results):
        raise ValueError("Inconsistent metric keys across questions.")

    return {
        metric: mean(item[metric] for item in results)
        for metric in metrics
    }


def candidate_coverage(points, gold_chunks, gold_sections):
    retrieved_chunks = {
        point_chunk_key(point)
        for point in points
    }

    retrieved_sections = {
        point_section_key(point)
        for point in points
    }

    found_chunks = retrieved_chunks & gold_chunks
    found_sections = retrieved_sections & gold_sections

    return {
        "gold_chunks_found": len(found_chunks),
        "gold_chunks_total": len(gold_chunks),
        "gold_chunk_coverage": (
            len(found_chunks) / len(gold_chunks)
            if gold_chunks else 0.0
        ),
        "gold_sections_found": len(found_sections),
        "gold_sections_total": len(gold_sections),
        "gold_section_coverage": (
            len(found_sections) / len(gold_sections)
            if gold_sections else 0.0
        ),
    }


def validate_gold_against_qdrant(questions):
    points, _ = qdrant_client.scroll(
        collection_name=COLLECTION_NAME,
        limit=1000,
        with_payload=True,
        with_vectors=False,
    )

    corpus_keys = {
        point_chunk_key(point)
        for point in points
        if point.payload
    }

    missing = []

    for question in questions:
        qid = question["id"]

        for document, section, chunk_id in GOLD_EVIDENCE[qid]:
            key = chunk_key(document, section, chunk_id)

            if key not in corpus_keys:
                missing.append({
                    "question": qid,
                    "document": document,
                    "section": section,
                    "chunk_id": chunk_id,
                })

    if missing:
        print("\nGOLD EVIDENCE VALIDATION FAILED")

        for item in missing:
            print(item)

        raise ValueError(
            f"{len(missing)} gold evidence records missing from Qdrant."
        )

    print(
        f"Gold evidence validation passed: "
        f"{sum(len(v) for v in GOLD_EVIDENCE.values())} records."
    )


def main():
    questions = json.loads(DATASET_PATH.read_text())

    if set(GOLD_EVIDENCE) != {q["id"] for q in questions}:
        raise ValueError("Gold evidence registry does not match QA dataset.")

    for q in questions:
        if not GOLD_EVIDENCE[q["id"]]:
            raise ValueError(f"Missing gold evidence: {q['id']}")

    print(
        "Gold evidence records:",
        sum(len(v) for v in GOLD_EVIDENCE.values()),
    )

    if len(questions) != 20:
        raise ValueError(
            f"Expected 20 questions, found {len(questions)}"
        )

    print("========== CANDIDATE DEPTH EXPERIMENT ==========")
    print(f"Questions: {len(questions)}")
    print(f"Candidate depths: {CANDIDATE_DEPTHS}")
    print(f"Final K: {FINAL_K}")
    print(f"Device: {DEVICE}")

    validate_gold_against_qdrant(questions)

    reranker = CrossEncoder(
        RERANKER_NAME,
        max_length=512,
        device=DEVICE,
    )

    results = {
        depth: {
            "dense": [],
            "reranked": [],
            "coverage": [],
        }
        for depth in CANDIDATE_DEPTHS
    }

    report = {
        "configuration": {
            "collection": COLLECTION_NAME,
            "embedding_model": "BAAI/bge-large-en-v1.5",
            "reranker": RERANKER_NAME,
            "candidate_depths": list(CANDIDATE_DEPTHS),
            "final_k": FINAL_K,
            "device": DEVICE,
            "gold_chunk_rule": "Exact document + section + chunk ID",
            "gold_section_rule": "Exact normalized document + section",
            "retrieval_note": (
                "One top-50 dense retrieval per question; "
                "nested candidate pools evaluated."
            ),
        },
        "questions": [],
    }

    for index, question in enumerate(questions, start=1):
        qid = question["id"]

        print(f"\n[{index:02d}/{len(questions)}] {qid}")

        points = retrieve_candidates(question["question"])

        if not points:
            raise RuntimeError(f"No candidates for {qid}")

        if len(points) != MAX_CANDIDATES:
            print(
                f"WARNING: Qdrant returned {len(points)} candidates "
                f"instead of {MAX_CANDIDATES}"
            )

        gold_chunks = gold_chunk_keys(question)
        gold_sections = gold_section_pairs(question)

        pairs = []

        for point in points:
            text = (point.payload or {}).get("text", "").strip()

            if not text:
                raise ValueError(
                    f"Missing chunk text for {qid}, Qdrant point {point.id}"
                )

            pairs.append((question["question"], text))

        scores = reranker.predict(
            pairs,
            batch_size=8,
            show_progress_bar=False,
        )

        scored = [
            (point, float(score))
            for point, score in zip(points, scores)
        ]

        scored.sort(
            key=lambda item: item[1],
            reverse=True,
        )

        question_report = {
            "id": qid,
            "question": question["question"],
            "gold_chunk_count": len(gold_chunks),
            "gold_section_count": len(gold_sections),
            "depths": {},
        }

        for depth in CANDIDATE_DEPTHS:
            pool = points[:depth]
            pool_ids = {str(point.id) for point in pool}

            depth_scored = [
                item for item in scored
                if str(item[0].id) in pool_ids
            ]

            dense_ranked = pool
            reranked_points = [
                point for point, score in depth_scored
            ]

            dense_metrics = ranking_metrics(
                dense_ranked,
                gold_chunks,
                gold_sections,
            )

            reranked_metrics = ranking_metrics(
                reranked_points,
                gold_chunks,
                gold_sections,
            )

            coverage = candidate_coverage(
                pool,
                gold_chunks,
                gold_sections,
            )

            results[depth]["dense"].append(dense_metrics)
            results[depth]["reranked"].append(reranked_metrics)
            results[depth]["coverage"].append(coverage)

            question_report["depths"][str(depth)] = {
                "candidate_count": len(pool),
                "coverage": coverage,
                "dense_metrics": dense_metrics,
                "reranked_metrics": reranked_metrics,
                "reranked_top5": [
                    {
                        "document": point.payload.get("document"),
                        "section": point.payload.get("section"),
                        "chunk_id": point.payload.get("chunk_id"),
                        "reranker_score": score,
                        "is_gold_chunk": is_chunk_relevant(
                            point, gold_chunks
                        ),
                        "is_gold_section": is_section_relevant(
                            point, gold_sections
                        ),
                    }
                    for point, score in depth_scored[:FINAL_K]
                ],
            }

            print(
                f"  Top-{depth}: "
                f"coverage={coverage['gold_chunk_coverage']:.3f} "
                f"| dense MRR={dense_metrics['gold_chunk_mrr_at_5']:.3f} "
                f"| reranked MRR="
                f"{reranked_metrics['gold_chunk_mrr_at_5']:.3f}"
            )

        report["questions"].append(question_report)

    report["summary"] = {}

    for depth in CANDIDATE_DEPTHS:
        report["summary"][str(depth)] = {
            "candidate_coverage": summarize(
                results[depth]["coverage"]
            ),
            "dense": summarize(results[depth]["dense"]),
            "reranked": summarize(results[depth]["reranked"]),
        }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )

    print("\n========== MACRO AVERAGE RESULTS ==========")
    print(
        f"{'Depth':<10}"
        f"{'Coverage':>12}"
        f"{'Dense MRR':>12}"
        f"{'Rerank MRR':>14}"
        f"{'Recall@5':>14}"
    )

    for depth in CANDIDATE_DEPTHS:
        summary = report["summary"][str(depth)]

        print(
            f"{depth:<10}"
            f"{summary['candidate_coverage']['gold_chunk_coverage']:>12.4f}"
            f"{summary['dense']['gold_chunk_mrr_at_5']:>12.4f}"
            f"{summary['reranked']['gold_chunk_mrr_at_5']:>14.4f}"
            f"{summary['reranked']['gold_chunk_recall_at_5']:>14.4f}"
        )

    print(f"\nReport saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
