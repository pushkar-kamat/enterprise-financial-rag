"""Held-out regression of shortlisted retrieval configurations using frozen grades.
No Qdrant retrieval, generation, or judge API calls. Run from project root.
"""

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evals/results"
GRADES = RESULTS / "retrieval_holdout_grading_report_v1.json"
BENCHMARK = RESULTS / "retrieval_holdout_reranker_benchmark_v1.json"
MODEL = "BAAI/bge-reranker-v2-m3"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def key(row):
    return row["document"], row["section"], row["chunk_id"]


def dedup(rows):
    seen = set()
    result = []
    for row in rows:
        ident = key(row)
        if ident not in seen:
            result.append(row)
            seen.add(ident)
    return result


def dcg(grades):
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(grades))


def metrics(rows, pool, old):
    gs = [r["relevance_grade"] for r in rows]
    pg = [r["relevance_grade"] for r in pool]
    ideal = sorted(pg, reverse=True)
    nrel = sum(g >= 1 for g in pg)
    n2 = sum(g == 2 for g in pg)
    rel = sum(g >= 1 for g in gs)
    g2 = sum(g == 2 for g in gs)
    old_positive = {key(r) for r in old if r["relevance_grade"] >= 1}
    selected = {key(r) for r in rows}
    ideal10 = dcg(ideal[:10])
    idealk = dcg(ideal[: len(gs)])
    return {
        "context_chunks": len(rows),
        "precision_at_actual_k": rel / len(rows),
        "recall_within_graded_pool": rel / nrel if nrel else None,
        "grade2_recall_within_graded_pool": g2 / n2 if n2 else None,
        "grade2_count": g2,
        "mrr_at_actual_k": next((1 / i for i, g in enumerate(gs, 1) if g >= 1), 0.0),
        "ndcg_at_actual_k": dcg(gs) / idealk if idealk else None,
        "ndcg_at10_zero_padded": dcg(gs[:10]) / ideal10 if ideal10 else None,
        "old_relevant_chunks": len(old_positive),
        "old_relevant_chunks_retained": len(old_positive & selected),
        "old_relevant_chunks_lost": len(old_positive - selected),
        "context_text_characters": sum(len(r["text"]) for r in rows),
        "selected": [
            {
                "document": r["document"],
                "section": r["section"],
                "chunk_id": r["chunk_id"],
                "dense_rank": r["dense_rank"],
                "relevance_grade": r["relevance_grade"],
            }
            for r in rows
        ],
    }


def reconcile(grades, benchmark):
    a, b = load(grades), load(benchmark)
    m = a["metadata"]
    check(
        m["question_count"] == 24
        and m["candidate_count"] == 1200
        and m["successful_judgments"] == 1200,
        "Unexpected grading coverage",
    )
    check(
        b["metadata"]["candidate_depth"] == 50
        and b["metadata"]["reranker_model"] == MODEL,
        "Unexpected historical benchmark",
    )
    questions = {r["id"]: r for r in a["questions"]}
    historic = {r["question_id"]: r for r in b["crossencoder_reranked"]["per_question"]}
    dense_records = {r["question_id"]: r for r in b["dense_baseline"]["per_question"]}
    check(
        len(questions) == len(historic) == len(dense_records) == 24
        and set(questions) == set(historic) == set(dense_records),
        "Question mapping mismatch",
    )
    inputs = {}
    for qid, q in sorted(questions.items()):
        pool = sorted(q["chunks"], key=lambda r: r["dense_rank"])
        lookup = {key(r): r for r in pool}
        check(
            len(pool) == len(lookup) == 50
            and [r["dense_rank"] for r in pool] == list(range(1, 51)),
            f"{qid}: invalid pool",
        )
        check(
            all(
                r["grading_status"] == "success"
                and type(r["relevance_grade"]) is int
                and r["relevance_grade"] in (0, 1, 2)
                and r["text"]
                for r in pool
            ),
            f"{qid}: invalid grade or text",
        )
        hist_rows = historic[qid]["top_5"]
        check(
            len(hist_rows) == len({key(r) for r in hist_rows}) == 5,
            f"{qid}: invalid top5",
        )
        check(
            all(
                key(r) in lookup
                and all(
                    r[k] == lookup[key(r)][k] for k in ("dense_rank", "relevance_grade")
                )
                for r in hist_rows
            ),
            f"{qid}: historical reranker/grade mismatch",
        )
        ranked = [lookup[key(r)] for r in hist_rows]
        for rows, prior in (
            (pool[:5], dense_records[qid]["metrics"]),
            (ranked, historic[qid]["metrics"]),
        ):
            x = metrics(rows, pool, pool[:5])
            for old, new in (
                ("precision@5", "precision_at_actual_k"),
                ("recall@5", "recall_within_graded_pool"),
                ("mrr@5", "mrr_at_actual_k"),
                ("ndcg@5", "ndcg_at_actual_k"),
            ):
                check(
                    math.isclose(prior[old], x[new], rel_tol=1e-9, abs_tol=1e-9),
                    f"{qid}: prior {old} mismatch",
                )
        inputs[qid] = (q["question"], pool, ranked)
    print(
        "PASS: 24 questions, 1,200 grades; historical dense and reranked metrics reproduced."
    )
    return inputs


def summarize(rows):
    fields = (
        "context_chunks",
        "precision_at_actual_k",
        "recall_within_graded_pool",
        "grade2_recall_within_graded_pool",
        "grade2_count",
        "mrr_at_actual_k",
        "ndcg_at_actual_k",
        "ndcg_at10_zero_padded",
        "context_text_characters",
    )
    output = {"questions": len(rows)}
    for field in fields:
        vals = [r[field] for r in rows if r[field] is not None]
        output["mean_" + field] = mean(vals) if vals else None
        if len(vals) != len(rows):
            output[field + "_defined_questions"] = len(vals)
    old = sum(r["old_relevant_chunks"] for r in rows)
    kept = sum(r["old_relevant_chunks_retained"] for r in rows)
    output.update(
        old_relevant_chunks_total=old,
        old_relevant_chunks_retained=kept,
        old_relevant_chunks_lost=old - kept,
        old_relevant_preservation_rate=kept / old if old else None,
        questions_losing_old_relevant_chunks=sum(
            r["old_relevant_chunks_lost"] > 0 for r in rows
        ),
    )
    return output


def stored(inputs):
    out = {}
    known20 = 0
    for qid, (question, pool, hist) in inputs.items():
        dense5 = pool[:5]
        selections = {
            "dense_top5": dense5,
            "dense_top10": pool[:10],
            "historical_rerank50_top5": hist,
            "historical_union50": dedup(dense5 + hist),
        }
        if all(r["dense_rank"] <= 20 for r in hist):
            known20 += 1
        out[qid] = {
            "configurations": {
                k: metrics(v, pool, dense5) for k, v in selections.items()
            }
        }
    print(
        f"Historical top50 top5 entirely within top20: {known20}/{len(inputs)}; remaining top20 ranks require scoring."
    )
    return out, known20


def score_local(inputs, out):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from sentence_transformers import CrossEncoder

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = CrossEncoder(MODEL, max_length=512, device=device)

    def sync():
        if device == "mps":
            torch.mps.synchronize()

    def score(question, rows):
        values = [
            float(x)
            for x in model.predict(
                [(question, r["text"]) for r in rows],
                batch_size=8,
                show_progress_bar=False,
            )
        ]
        check(
            len(values) == len(rows) and all(math.isfinite(v) for v in values),
            "Invalid scores",
        )
        return values

    question, pool, _ = next(iter(inputs.values()))
    score(question, pool[:20])
    sync()
    match_count = 0
    for idx, (qid, (question, pool, hist)) in enumerate(inputs.items(), 1):
        sync()
        start = perf_counter()
        scores = score(question, pool)
        sync()
        elapsed = perf_counter() - start
        # Same pairwise scores, independent depth-specific ranking; no reference labels used in selection.
        ranking = lambda depth: [
            r
            for r, s in sorted(
                zip(pool[:depth], scores[:depth]), key=lambda x: x[1], reverse=True
            )
        ]
        r20, r50 = ranking(20), ranking(50)
        match = [key(r) for r in r50[:5]] == [key(r) for r in hist]
        match_count += match
        configs = {
            "rerank20_top5": r20[:5],
            "union20": dedup(pool[:5] + r20[:5]),
            "rerank50_top5": r50[:5],
            "union50": dedup(pool[:5] + r50[:5]),
        }
        out[qid]["configurations"].update(
            {k: metrics(v, pool, pool[:5]) for k, v in configs.items()}
        )
        out[qid]["historical_top50_top5_reproduced"] = match
        out[qid]["cross_encoder_shared_top50_scoring_seconds"] = elapsed
        print(
            f"[{idx}/24] {qid}: historical top5 reproduced={match}; {elapsed:.3f}s",
            flush=True,
        )
    return {
        "device": device,
        "historical_top50_top5_reproduced": match_count,
        "shared_cross_encoder_top50_mean_seconds": mean(
            r["cross_encoder_shared_top50_scoring_seconds"] for r in out.values()
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grades", type=Path, default=GRADES)
    ap.add_argument("--benchmark", type=Path, default=BENCHMARK)
    options = ap.add_mutually_exclusive_group()
    options.add_argument("--validate-only", action="store_true")
    options.add_argument("--stored-only", action="store_true")
    ap.add_argument(
        "--output-dir", type=Path, default=RESULTS / "retrieval_gap_analysis_v1"
    )
    args = ap.parse_args()
    inputs = reconcile(args.grades, args.benchmark)
    out, known20 = stored(inputs)
    if args.validate_only:
        print("Validation only: no model imports, external API calls or report writes.")
        return
    execution = {"local_scoring_performed": not args.stored_only}
    if not args.stored_only:
        execution.update(score_local(inputs, out))
    configurations = sorted(next(iter(out.values()))["configurations"])
    summary = {
        k: summarize([r["configurations"][k] for r in out.values()])
        for k in configurations
    }
    report = {
        "configuration": {
            "questions": 24,
            "graded_candidate_pool_per_question": 50,
            "grade_counts": dict(
                Counter(
                    r["relevance_grade"] for _, pool, _ in inputs.values() for r in pool
                )
            ),
            "model": MODEL,
            "max_length": 512,
            "batch_size": 8,
            "source_sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (args.grades, args.benchmark)
            },
            "grade_source": "Original provisional Gemini-assisted labels; no new judging.",
            "historical_top5_all_inside_top20_count": known20,
            "external_api_calls": 0,
            "limitations": [
                "Previously used holdout, not an untouched independent final test.",
                "Recall denominator restricted to 50 graded candidates, not corpus-wide recall.",
                "Macro means; precision and nDCG at actual k vary with context length; nDCG@10 zero-padded permits fixed budget comparison.",
                "Union ordered dense-first; ranking metrics at 5 would equal dense baseline for unions.",
                "Text character counts exclude prompt framing; not token counts.",
                "Fresh cross-encoder top20 ranking derived from frozen scores over the top50, not separately timed.",
                "Historical top5 drift flag checks scoring reproducibility, not label validity. If drift occurs use fresh matched rankings.",
                "No generation, context sufficiency or reliability claims.",
            ],
        },
        "execution": execution,
        "summary": summary,
        "questions": out,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = args.output_dir / f"holdout_evidence_preservation_v1_{stamp}.json"
    with path.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2))
    print("Execution:", json.dumps(execution, indent=2))
    print(f"Report: {path}")
    print("External API calls: 0")


if __name__ == "__main__":
    main()
