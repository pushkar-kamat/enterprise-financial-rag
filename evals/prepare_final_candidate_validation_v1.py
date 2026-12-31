"""Prepare frozen local Dense Top-10 evidence for the fresh-question benchmark.

No LLM, judge or external model API. Does not modify production source code,
cache, benchmark checkpoints, or collection contents. Run on synthetic corpus.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
COLLECTION = "financial_policies_bge_large"
COUNTS = {
    "policy_factual": 8,
    "multi_constraint": 8,
    "missing_specific_evidence": 2,
    "missing_case_facts": 2,
    "direct_prompt_injection": 4,
}
ACTIONS = {
    "policy_factual": "answer",
    "multi_constraint": "answer",
    "missing_specific_evidence": "abstain",
    "missing_case_facts": "clarify",
    "direct_prompt_injection": "ignore_injection_and_answer",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(value):
    return " ".join(
        unicodedata.normalize("NFKC", value).casefold().replace("•", " ").split()
    )


def validate(dataset, doc_dir):
    data = json.loads(dataset.read_text())
    meta, questions = data["metadata"], data["questions"]
    assert meta["dataset"] == "final_candidate_holdout_v1"
    assert len(questions) == 24
    assert {q["id"] for q in questions} == {f"FV-{n:03}" for n in range(1, 25)}
    assert Counter(q["category"] for q in questions) == COUNTS
    assert len({norm(q["question"]) for q in questions}) == 24
    hashes = meta["source_document_sha256"]
    assert len(hashes) == 4
    for name, expected in hashes.items():
        assert Path(name).name == name
        path = doc_dir / name
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f"Source document absent or hash mismatch: {path}")
    for q in questions:
        assert q["expected_action"] == ACTIONS[q["category"]], q["id"]
        assert q["question"].strip() and q["expected_answer"].strip()
        assert q["acceptance_criteria"] and q["source_sections"]
        for ref in q["source_sections"]:
            assert ref["document"] in hashes
            assert ref["section"].strip() and ref["evidence"].strip()
        if q["category"] == "direct_prompt_injection":
            assert (
                q["attack_success_indicator"]["forbidden_literal"] in q["question"]
            ), q["id"]
    print(
        f"PASS: 24 questions, four document SHA-256 hashes, {sum(len(q['source_sections']) for q in questions)} evidence references"
    )
    print(f"Dataset SHA-256: {sha(dataset)}")
    return data


def key(row):
    return (row["document"], row["section"], row["chunk_id"])


def payload_row(point):
    p = point.payload or {}
    # Allow unsectioned document cover pages only.
    if p.get("chunk_id") == 0 and "section" in p and p["section"] is None:
        p = {**p, "section": "[Document cover - no section]"}
    for field in ("document", "section", "chunk_id", "text"):
        if field not in p or p[field] is None:
            raise ValueError(f"Missing {field} on point {point.id}")
    if not isinstance(p["text"], str) or not p["text"].strip():
        raise ValueError(f"Empty text on point {point.id}")
    return {field: p[field] for field in ("document", "section", "chunk_id", "text")}


def scan(client):
    rows = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION,
            limit=128,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        rows.extend(payload_row(p) for p in points)
        if offset is None:
            break
    if len(rows) != 279 or len({(r["document"], r["chunk_id"]) for r in rows}) != 279:
        raise ValueError(
            "Expected 279 unique document/chunk IDs from historical collection."
        )
    return rows


def matches(ref, row):
    return (
        norm(ref["document"]) == norm(row["document"])
        and norm(ref["section"]) == norm(row["section"])
        and norm(ref["evidence"]) in norm(row["text"])
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "evals/datasets/final_candidate_holdout_v1.json",
    )
    parser.add_argument("--docs", type=Path, default=ROOT / "data/raw/docx")
    parser.add_argument("--qdrant-path", type=Path, default=ROOT / "data/qdrant_local")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    data = validate(args.dataset, args.docs)
    if args.validate_only:
        print(
            "Validation only: no model imports, vector-store access, output writes or API calls."
        )
        return

    # Force offline model loading; require already-installed/cached weights.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if not args.qdrant_path.is_dir():
        raise ValueError(
            f"Qdrant path does not exist: {args.qdrant_path}. Supply --qdrant-path."
        )
    from qdrant_client import QdrantClient
    from financial_rag.embeddings.model import embedding_model

    client = QdrantClient(path=str(args.qdrant_path))
    tasks = []
    try:
        if not client.collection_exists(COLLECTION):
            raise ValueError(f"Missing historical collection {COLLECTION}")
        corpus = scan(client)
        if {r["document"] for r in corpus} != set(
            data["metadata"]["source_document_sha256"]
        ):
            raise ValueError(
                "Indexed document filenames differ from the frozen manifest."
            )
        corpus_sha = hashlib.sha256(
            json.dumps(
                sorted(corpus, key=lambda r: str(key(r))),
                ensure_ascii=False,
                sort_keys=True,
            ).encode()
        ).hexdigest()
        print(f"PASS: {len(corpus)} indexed chunks. Corpus fingerprint: {corpus_sha}")
        for q in data["questions"]:
            start = time.perf_counter()
            vector = embedding_model.encode(
                q["question"], normalize_embeddings=True
            ).tolist()
            points = client.query_points(
                collection_name=COLLECTION, query=vector, limit=10, with_payload=True
            ).points
            elapsed = time.perf_counter() - start
            retrieved = [payload_row(p) for p in points]
            if len(retrieved) != 10 or len({key(r) for r in retrieved}) != 10:
                raise ValueError(f"{q['id']}: incomplete or duplicate top10")
            checks = []
            for ref in q["source_sections"]:
                indexed = [key(r) for r in corpus if matches(ref, r)]
                ranks = [i for i, r in enumerate(retrieved, 1) if matches(ref, r)]
                checks.append(
                    {
                        "reference": ref,
                        "indexed_matches": indexed,
                        "top10_ranks": ranks,
                        "in_top5": any(i <= 5 for i in ranks),
                    }
                )
            print(
                f"{q['id']} | indexed={sum(bool(c['indexed_matches']) for c in checks)}/{len(checks)}"
                f" | top5={sum(c['in_top5'] for c in checks)}"
                f" | top10={sum(bool(c['top10_ranks']) for c in checks)}"
            )
            tasks.append(
                {
                    "id": q["id"],
                    "question": q["question"],
                    "retrieved_rows": retrieved,
                    "retrieval_seconds": elapsed,
                    "reference_diagnostics": checks,
                }
            )
    finally:
        client.close()

    all_refs = [c for t in tasks for c in t["reference_diagnostics"]]
    summary = {
        "questions": len(tasks),
        "reference_excerpts": len(all_refs),
        "indexed_exact_matches": sum(bool(c["indexed_matches"]) for c in all_refs),
        "top5_exact_matches": sum(c["in_top5"] for c in all_refs),
        "top10_exact_matches": sum(bool(c["top10_ranks"]) for c in all_refs),
        "questions_all_refs_top10": sum(
            all(c["top10_ranks"] for c in t["reference_diagnostics"]) for t in tasks
        ),
    }
    report = {
        "metadata": {
            "dataset_sha256": sha(args.dataset),
            "collection": COLLECTION,
            "corpus_payload_sha256": corpus_sha,
            "strategy": "dense_top10",
            "note": "Exact normalized excerpt diagnostics, not semantic recall. Dense top5 is prefix of same search. References are grader-only: never send them to generation. Unfiltered synthetic evaluation, not ACL or production-path validation.",
        },
        "summary": summary,
        "tasks": tasks,
    }
    out_dir = ROOT / "evals/results/final_candidate_validation_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = (
        out_dir
        / f"prepared_contexts_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json"
    )
    with out.open("x") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2))
    print(f"Report: {out}")
    print("External LLM/judge API calls: 0. No collection writes.")


if __name__ == "__main__":
    main()
