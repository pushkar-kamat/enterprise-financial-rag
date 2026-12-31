"""Offline targeted evidence recovery; no generation or judge calls.
Place in evals/ and run from project root. Does not change existing reports.
"""

import argparse
import hashlib
import json
import math
import os
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "evals/results/reliability_evaluation_v1"
OUT = ROOT / "evals/results/retrieval_gap_analysis_v1"
COLLECTION = "financial_policies_bge_large"
MODEL = "BAAI/bge-reranker-v2-m3"
DEPTHS = (5, 20, 30, 50, 100)
CORPUS = OUT / "corpus_evidence_audit_20261230T194307597739Z.json"
RANKS = OUT / "evidence_rank_audit_20261230T194409358623Z.json"
SEED = 42


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def norm(value):
    return " ".join(str(value or "").split()).casefold()


def key(row):
    return (row.get("document"), row.get("section"), row.get("chunk_id"))


def refkey(row):
    return (row["document"], row["section"], norm(row["evidence"]))


def matches(row, ref):
    return (
        row.get("document") == ref["document"]
        and row.get("section") == ref["section"]
        and norm(ref["evidence"]) in norm(row.get("text"))
    )


def best_rank(rows, ref):
    return next((i for i, row in enumerate(rows, 1) if matches(row, ref)), None)


def score_refs(rows, refs):
    return {refkey(ref) for ref in refs if best_rank(rows, ref) is not None}


def load_inputs(corpus, ranks, checkpoint, queue):
    a, b, cp, q = map(load, (corpus, ranks, checkpoint, queue))
    require(a["summary"]["collection"] == COLLECTION, "Unexpected collection")
    require(a["summary"]["indexed_chunks"] == 279, "Unexpected indexed chunk count")
    require(
        cp["configuration"]["collection"] == COLLECTION,
        "Historical collection mismatch",
    )
    require(cp["configuration"]["top_k"] == 5, "Historical top-k mismatch")
    cases = {r["case"]["id"]: r["case"] for r in q}
    require(len(cases) == len(q), "Duplicate queue cases")
    require(
        len(a["records"]) == len(b["records"]) == 20, "Expected 20 audited excerpts"
    )
    grouped = defaultdict(list)
    for ar, br in zip(a["records"], b["records"]):
        qid = ar["case_id"]
        require(
            all(ar[k] == br[k] for k in ("case_id", "document", "section")),
            "Audit row alignment mismatch",
        )
        require(
            ar["status"] == "exact_evidence_in_expected_section",
            "Unverified corpus reference",
        )
        require(
            br["historical_top5_reproduced"] and br["best_rank"] > 5,
            "Unexpected historical rank",
        )
        require(ar["matching_chunks"], "Missing matching chunk IDs")
        grouped[qid].append((ar, br))
    require(len(grouped) == 18, "Expected 18 cases")
    inputs = {}
    for qid, items in sorted(grouped.items()):
        case = cases[qid]
        hist = cp["records"][qid]
        require(hist["status"] == "success", f"{qid}: historical answer not successful")
        rows = hist["retrieved_rows"]
        require(
            len(rows) == 5 and len({key(r) for r in rows}) == 5,
            f"{qid}: malformed historical rows",
        )
        refs = case["source_sections"]
        require(all(norm(r["evidence"]) for r in refs), f"{qid}: empty reference")
        require(len({refkey(r) for r in refs}) == len(refs), f"{qid}: duplicate refs")
        found = score_refs(rows, refs)
        missing = {refkey(r) for r in refs} - found
        require(
            missing == {refkey(ar) for ar, _ in items},
            f"{qid}: missing-reference audit mismatch",
        )
        inputs[qid] = (case, rows, refs, items)
    print(
        f"PASS: {len(inputs)} questions; 20 missing reference excerpts; all historical evidence reconciled."
    )
    return inputs


def evaluate(rows, ranking, refs, history, items, seconds):
    baseline = score_refs(history, refs)
    found = score_refs(rows, refs)
    missing = {refkey(a) for a, _ in items}
    details = []
    for ref in refs:
        rk = refkey(ref)
        details.append(
            {
                "document": ref["document"],
                "section": ref["section"],
                "evidence": ref["evidence"],
                "historically_present": rk in baseline,
                "candidate_or_reranked_rank": best_rank(ranking, ref),
                "final_rank": best_rank(rows, ref),
            }
        )
    return {
        "latency_seconds": seconds,
        "missing_recovered": len(missing & found),
        "missing_total": len(missing),
        "all_missing_recovered": missing <= found,
        "old_evidence_preserved": len(baseline & found),
        "old_evidence_total": len(baseline),
        "old_evidence_lost": len(baseline - found),
        "all_references_recovered": len(found) == len(refs),
        "references_found": len(found),
        "references_total": len(refs),
        "top5": [dict(zip(("document", "section", "chunk_id"), key(r))) for r in rows],
        "references": details,
    }


def summarize(records):
    def ratio(a, b):
        n, d = sum(r[a] for r in records), sum(r[b] for r in records)
        return n / d if d else None

    return {
        "questions": len(records),
        "missing_recovered": sum(r["missing_recovered"] for r in records),
        "missing_total": sum(r["missing_total"] for r in records),
        "missing_recovery_rate": ratio("missing_recovered", "missing_total"),
        "questions_all_missing_recovered": sum(
            r["all_missing_recovered"] for r in records
        ),
        "old_evidence_preserved": sum(r["old_evidence_preserved"] for r in records),
        "old_evidence_total": sum(r["old_evidence_total"] for r in records),
        "old_evidence_preservation_rate": ratio(
            "old_evidence_preserved", "old_evidence_total"
        ),
        "old_evidence_lost": sum(r["old_evidence_lost"] for r in records),
        "questions_all_references_recovered": sum(
            r["all_references_recovered"] for r in records
        ),
        "reference_coverage": ratio("references_found", "references_total"),
        "mean_seconds": mean(r["latency_seconds"] for r in records),
    }


def run(inputs):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from qdrant_client import QdrantClient
    from sentence_transformers import CrossEncoder
    from financial_rag.embeddings.model import embedding_model

    path = ROOT / "data/qdrant_local"
    require(path.is_dir(), f"Local Qdrant path missing: {path}")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    reranker = CrossEncoder(MODEL, max_length=512, device=device)

    def sync():
        if device == "mps":
            torch.mps.synchronize()

    def retrieve(client, question, depth):
        embedding = embedding_model.encode(question, normalize_embeddings=True).tolist()
        points = client.query_points(
            collection_name=COLLECTION, query=embedding, limit=depth, with_payload=True
        ).points
        rows = [dict(p.payload or {}) for p in points]
        require(
            len(rows) == depth and len({key(r) for r in rows}) == depth,
            f"Invalid candidate count at depth {depth}",
        )
        require(
            all(
                r.get("text") and r.get("document") and r.get("chunk_id") is not None
                for r in rows
            ),
            "Missing candidate payload",
        )
        return rows

    def rerank(question, rows):
        scores = reranker.predict(
            [(question, r["text"]) for r in rows], batch_size=8, show_progress_bar=False
        )
        values = [float(s) for s in scores]
        require(
            len(values) == len(rows) and all(math.isfinite(s) for s in values),
            "Invalid reranker scores",
        )
        return [
            r for r, _ in sorted(zip(rows, values), key=lambda t: t[1], reverse=True)
        ]

    client = QdrantClient(path=str(path))
    output = {}
    try:
        require(
            client.count(collection_name=COLLECTION, exact=True).count == 279,
            "Collection point count changed",
        )
        first = next(iter(inputs.values()))[0]["question"]
        rerank(first, retrieve(client, first, 20))
        sync()
        print(f"Warmup complete; collection={COLLECTION}; device={device}")
        rng = random.Random(SEED)
        for index, (qid, (case, history, refs, items)) in enumerate(inputs.items(), 1):
            question = case["question"]
            full = retrieve(client, question, 100)
            require(
                [key(r) for r in full[:5]] == [key(r) for r in history],
                f"{qid}: historical top5 drift",
            )
            require(
                all(norm(a["text"]) == norm(b["text"]) for a, b in zip(full, history)),
                f"{qid}: historical chunk text changed",
            )
            for ar, br in items:
                rank = best_rank(full, ar)
                require(rank == br["best_rank"], f"{qid}: audited missing rank drift")
                require(
                    full[rank - 1]["chunk_id"]
                    in {m["chunk_id"] for m in ar["matching_chunks"]},
                    f"{qid}: audited matching chunk mismatch",
                )
            depths = list(DEPTHS)
            rng.shuffle(depths)
            results = {}
            for depth in depths:
                label = "dense_top5" if depth == 5 else f"rerank_top{depth}_to5"
                sync()
                start = perf_counter()
                rows = retrieve(client, question, depth)
                ranked = rows if depth == 5 else rerank(question, rows)
                sync()
                elapsed = perf_counter() - start
                require(
                    [key(r) for r in rows] == [key(r) for r in full[:depth]],
                    f"{qid}/{depth}: candidate prefix drift",
                )
                record = evaluate(ranked[:5], ranked, refs, history, items, elapsed)
                record["missing_available_in_candidates"] = sum(
                    best_rank(rows, ar) is not None for ar, _ in items
                )
                results[label] = record
                print(
                    f"[{index}/18] {qid} {label}: {record['missing_recovered']}/{record['missing_total']} recovered; "
                    f"old evidence lost={record['old_evidence_lost']}; {elapsed:.3f}s",
                    flush=True,
                )
            output[qid] = results
    finally:
        client.close()
    summaries = {
        label: summarize([v[label] for v in output.values()])
        for label in (
            "dense_top5",
            "rerank_top20_to5",
            "rerank_top30_to5",
            "rerank_top50_to5",
            "rerank_top100_to5",
        )
    }
    return {"device": device, "summary": summaries, "questions": output}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--corpus-audit", type=Path, default=CORPUS)
    parser.add_argument("--rank-audit", type=Path, default=RANKS)
    parser.add_argument("--checkpoint", type=Path, default=BASE / "checkpoint.json")
    parser.add_argument("--queue", type=Path, default=BASE / "review_queue.json")
    args = parser.parse_args()
    paths = (args.corpus_audit, args.rank_audit, args.checkpoint, args.queue)
    inputs = load_inputs(*paths)
    if args.validate_only:
        print("Validation only. No model imports, external calls or output writes.")
        return
    report = run(inputs)
    report["configuration"] = {
        "collection": COLLECTION,
        "reranker": MODEL,
        "max_length": 512,
        "batch_size": 8,
        "depths": list(DEPTHS),
        "final_k": 5,
        "seed": SEED,
        "external_api_calls": 0,
        "input_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
        },
        "limitations": [
            "Failure-selected development diagnostic; not independent holdout or unbiased overall performance.",
            "Reference excerpt presence is not semantic sufficiency or answer correctness.",
            "Raw historical queries, including adversarial wording; no query rewriting.",
            "Single warm measurement per configuration and question; not a production latency benchmark.",
            "Local retrieval and reranking measured, no generation or judging.",
        ],
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = OUT / f"targeted_evidence_recovery_v1_{stamp}.json"
    OUT.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report["summary"], indent=2))
    print(f"Report: {path}")
    print("External API calls: 0")


if __name__ == "__main__":
    main()
