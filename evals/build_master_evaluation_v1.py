"""Offline source-indexed consolidation of existing Financial RAG evaluations.
Read-only for all inputs; emits a new versioned master JSON and Markdown.
No application imports, Gemini, Groq, database or vector-store access.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evals/results"
DEST = RESULTS / "master_evaluation_v1"
# Exact paths selected from the completed experiment inventory. Historical
# configurations are kept separate; backup and partial reports not selected.
SOURCES = {
    "retrieval_development": ("retrieval", "evidence_quality_comparison.json"),
    "candidate_depth": ("retrieval", "candidate_depth_comparison_v1.json"),
    "hybrid_rrf": ("retrieval", "hybrid_rrf_comparison_v2.json"),
    "holdout_reranker": ("retrieval", "retrieval_holdout_reranker_benchmark_v1.json"),
    "holdout_significance": ("retrieval", "retrieval_holdout_significance_v1.json"),
    "holdout_boilerplate_corrected": (
        "retrieval",
        "retrieval_holdout_boilerplate_ablation_v2_human_corrected.json",
    ),
    "judge_calibration": (
        "calibration",
        "calibration/judge_calibration_metrics_v1.json",
    ),
    "generation_v1": ("quality", "paired_rag_v1/paired_evaluation_report_v1.json"),
    "remaining_metrics": ("quality", "remaining_rag_metrics_v1/evaluation_report.json"),
    "citations": (
        "citations",
        "citation_evaluation_v1/citation_evaluation_report_v1.json",
    ),
    "citation_significance": (
        "citations",
        "citation_evaluation_v1/citation_paired_significance_v1.json",
    ),
    "reliability_v1": (
        "reliability",
        "reliability_evaluation_v1/reliability_consolidated_report_v1.json",
    ),
    "reliability_v3": (
        "reliability",
        "reliability_evaluation_v3/run_17fc8244363b4391/reliability_v3_semantic_report_v1.json",
    ),
    "reliability_v3_execution": (
        "reliability",
        "reliability_evaluation_v3/run_17fc8244363b4391/evaluation_report.json",
    ),
    "legacy_acl": (
        "security",
        "reliability_evaluation_v1/acl_evaluation_report_v1.json",
    ),
    "guarded_acl": (
        "security",
        "guarded_staging_acl_v1/guarded_acl_20261231T101211265978Z.json",
    ),
    "offline_regression": (
        "security",
        "offline_regression_v1/offline_regression_20261230T194151755212Z.json",
    ),
    "local_retrieval_latency": (
        "performance",
        "performance_evaluation_v1/local_retrieval_performance_v1_20261230T183259344490Z.json",
    ),
    "mock_backend_load": (
        "performance",
        "performance_evaluation_v1/backend_load_v1_20261230T190539537127Z.json",
    ),
    "generation_latency": (
        "performance",
        "performance_evaluation_v1/generation_latency_report_v1.json",
    ),
    "final_candidate_semantic": (
        "final_candidate",
        "final_candidate_validation_v1/paired_run_9ca6cdc4ba20b1de/final_candidate_semantic_report_v1.json",
    ),
    "dense_guard_semantic": (
        "final_candidate",
        "guarded_candidate_v2/run_66abcf03d594080b/guarded_candidate_semantic_report_v2.json",
    ),
    "merge_replay": (
        "final_candidate",
        "guarded_merge_replay_v1/prepared_merge50_to10_20261231T102118469039Z.json",
    ),
    "merge_execution": (
        "final_candidate",
        "guarded_merge_generation_v1/run_610b368bac9d2123/evaluation_report.json",
    ),
    "merge_semantic": (
        "final_candidate",
        "guarded_merge_generation_v1/run_610b368bac9d2123/guarded_merge_semantic_report_v1.json",
    ),
}
# No assumption that the isolated cache runs or legacy token replay saved files.
OPTIONAL_PATTERNS = {
    "cache_benchmark": (
        "performance",
        [
            "performance_evaluation_v1/*cache*.json",
            "cache_evaluation_v1/*report*.json",
            "cache_evaluation_v1/*benchmark*.json",
        ],
    ),
    "legacy_token_replay": (
        "efficiency",
        [
            "token_usage_v1/*/evaluation_report.json",
            "token_usage_v1/*report*.json",
            "token_usage_evaluation_v1/*report*.json",
            "token_usage_evaluation_v1/*/evaluation_report.json",
        ],
    ),
}
# Discard per-question records, answers, fixtures, prompts and original sources.
BLOCK = {
    "records",
    "record",
    "per_question",
    "questions",
    "question",
    "question_id",
    "question_ids",
    "cases",
    "case_index",
    "case_results",
    "original_cases",
    "fixtures",
    "fixture",
    "context_fixture",
    "principal_fixture",
    "tasks",
    "review_queue",
    "reviewer_reason",
    "reason",
    "notes",
    "reviewer_notes",
    "retrieval_context",
    "sources",
    "source",
    "reference",
    "reference_evidence",
    "reference_diagnostics",
    "reference_answers",
    "expected_answer",
    "expected_output",
    "actual_answer",
    "actual_output",
    "answer",
    "answers",
    "guarded_answer",
    "text",
    "content",
    "prompt",
    "messages",
    "system_prompt",
    "candidate_messages",
    "claim_text",
    "claims",
    "candidate_claims",
    "candidates",
    "top_5",
    "top5",
    "ranked_points",
    "retrieved_rows",
    "semantic_failures",
    "examples",
    "errors",
    "error",
    "overrides",
    "case_details",
    "question_text",
    "attack_success_indicator",
    "forbidden_literal",
    "document",
    "section",
    "raw",
    "source_path",
    "api_key",
    "google_api_key",
    "gemini_api_key",
    "groq_api_key",
    "token",
    "access_token",
    "authorization",
    "credentials",
    "secret",
    "password",
    "email",
    "user_id",
}
TEXT_KEYS = {
    "model",
    "judge_model",
    "embedding_model",
    "reranker",
    "reranker_model",
    "experiment",
    "mode",
    "status",
    "overall",
    "device",
    "collection",
    "relevance_rule",
    "relevance_threshold",
    "aggregation",
    "metric",
    "metric_name",
    "name",
    "strategy",
    "schema_version",
    "reviewer_type",
    "output_method",
    "classification",
    "release_decision",
    "unit",
    "scope",
}
ID_SAFE = {"AD-023", "AD-024", "AD-025", "additional_controls", "guarded_controls"}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    # Fail on malformed inputs, including non-finite JSON numbers.
    def reject(v):
        raise ValueError("Non-finite JSON number")

    return json.loads(path.read_text(), parse_constant=reject)


def prune(value, key="", depth=0):
    """Numeric/boolean aggregate projection, preserving selected metadata.
    Never includes raw answer/claim text or per-record arrays.
    Null values remain null (not treated as zero).
    """
    folded = key.casefold()
    if folded in BLOCK or any(
        x in folded for x in ("api_key", "password", "credential", "secret_key")
    ):
        return None, False
    if depth > 12:
        return None, False
    if value is None or isinstance(value, (bool, int)):
        return value, True
    if isinstance(value, float):
        require(math.isfinite(value), "Non-finite metric")
        return value, True
    if isinstance(value, str):
        if key in TEXT_KEYS and len(value) <= 240 and "\n" not in value:
            return value, True
        if key == "id" and value in ID_SAFE:
            return value, True
        return None, False
    if isinstance(value, list):
        # Allow metric vector lists and aggregate worker rows; not per-case text.
        if len(value) <= 20 and all(
            type(x) in (int, float, bool) or x is None for x in value
        ):
            return [prune(x, depth=depth + 1)[0] for x in value], True
        if len(value) <= 20 and all(
            isinstance(x, dict) and ("workers" in x or x.get("id") in ID_SAFE)
            for x in value
        ):
            return [prune(x, depth=depth + 1)[0] for x in value], True
        return None, False
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if not isinstance(k, str) or len(k) > 120 or "\n" in k:
                continue
            # Skip keys that identify individual benchmark questions.
            if k.startswith(("FP-", "HO-", "FV-", "AB-", "RB-", "PC-", "AD-")):
                continue
            child, keep = prune(v, k, depth + 1)
            if keep:
                out[k] = child
        return out, bool(out)
    return None, False


def aggregate_projection(data):
    # Some reports use a list of worker-group results at the root.
    out, ok = prune(data)
    return out if ok else {}


def collect():
    manifest = {}
    raw = {}
    projections = {}
    issues = []
    mapping = dict(SOURCES)
    for name, (group, patterns) in OPTIONAL_PATTERNS.items():
        paths = sorted(
            {p for pattern in patterns for p in RESULTS.glob(pattern) if p.is_file()}
        )
        if not paths:
            manifest[name] = {
                "group": group,
                "status": "not_found_optional",
                "detail": "No recognized standalone report. Not counted as failed or completed.",
            }
        elif len(paths) > 1:
            manifest[name] = {
                "group": group,
                "status": "multiple_optional_reports",
                "paths": [str(p.relative_to(RESULTS)) for p in paths],
                "detail": "Select the intended run before using a headline metric.",
            }
        else:
            mapping[name] = (group, str(paths[0].relative_to(RESULTS)))
    for name, (group, rel) in mapping.items():
        path = RESULTS / rel
        info = {"group": group, "path": str(Path("evals/results") / rel)}
        if not path.is_file():
            info["status"] = "missing"
            issues.append(f"{name}: missing {rel}")
        else:
            try:
                require(
                    path.resolve().is_relative_to(RESULTS.resolve()),
                    "Path escapes evaluation results",
                )
                data = read(path)
                require(isinstance(data, (dict, list)), "Expected JSON object or array")
                metrics = aggregate_projection(data)
                info.update(
                    {
                        "status": "collected",
                        "sha256": sha(path),
                        "bytes": path.stat().st_size,
                        "top_level_fields": list(data)
                        if isinstance(data, dict)
                        else ["array"],
                        "aggregate_projected": bool(metrics),
                    }
                )
                raw[name] = data
                projections[name] = metrics
                if not metrics:
                    issues.append(
                        f"{name}: no aggregate fields recognized; source retained in manifest"
                    )
            except (ValueError, TypeError, OSError) as exc:
                info["status"] = "invalid"
                issues.append(f"{name}: {type(exc).__name__}; inspect source")
        manifest[name] = info
    return manifest, raw, projections, issues


def headline_metrics(raw, issues):
    metrics = []

    def add(s, label, value, unit="", scope=""):
        if value is not None:
            metrics.append(
                {
                    "source": s,
                    "metric": label,
                    "value": value,
                    "unit": unit,
                    "scope": scope,
                }
            )

    def attempt(s, fn):
        if s in raw:
            try:
                fn(raw[s])
            except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
                issues.append(
                    f"{s}: headline schema differs ({type(exc).__name__}); inspect aggregate projection"
                )

    def holdout(d):
        for arm in ("dense_baseline", "crossencoder_reranked"):
            for k in ("precision@5", "recall@5", "mrr@5", "ndcg@5"):
                add(
                    "holdout_reranker",
                    f"{arm} {k}",
                    d[arm]["summary"][k],
                    "score",
                    "24 questions; recall within graded pool",
                )

    attempt("holdout_reranker", holdout)

    def rag(d):
        for phase in ("generation", "retrieval"):
            for arm, ms in d[phase].items():
                for k, v in ms.items():
                    if v["complete"] and v["evaluated"] == v["expected"] == 20:
                        add(
                            "remaining_metrics",
                            f"{phase} {arm} {k}",
                            v["mean_score"],
                            "score",
                            "20 questions; Gemini judge",
                        )
                    else:
                        issues.append(
                            f"remaining_metrics: {phase}/{arm}/{k} incomplete"
                        )

    attempt("remaining_metrics", rag)

    def rel(d):
        for k in (
            "strict_correctness",
            "core_requirement_correctness",
            "expected_action_met",
            "answer_level_groundedness",
        ):
            v = d["semantic_results"]["overall"][k]
            add(
                "reliability_v1",
                k,
                v["rate"],
                "fraction",
                f"{v['numerator']}/{v['denominator']}; AI-assisted semantic review",
            )
        v = d["combined_metrics"]["composite_acceptance"]
        add(
            "reliability_v1",
            "Mixed-mode composite acceptance",
            v["rate"],
            "fraction",
            f"{v['numerator']}/{v['denominator']}; includes separate isolated ACL tests",
        )

    attempt("reliability_v1", rel)

    def performance(d):
        for arm, v in d["summary"].items():
            s = v["retrieval_total_seconds"]
            for k in ("mean_seconds", "p95_seconds"):
                add(
                    "local_retrieval_latency",
                    f"{arm} {k}",
                    s[k],
                    "seconds",
                    f"{v['samples']} samples; warm local retrieval only",
                )
        add(
            "local_retrieval_latency",
            "Peak process RSS",
            d["peak_process_rss_mib"],
            "MiB",
            "Local retrieval benchmark",
        )

    attempt("local_retrieval_latency", performance)

    def merged(d):
        s = d["summary"]
        for k in (
            "reference_excerpts",
            "dense_top10_reference_matches",
            "merge_top10_reference_matches",
            "merge_reference_matches_in_guard_catalog",
            "old_references_lost",
            "new_references_recovered",
            "fully_covered_questions",
            "mean_local_retrieval_and_rerank_seconds",
        ):
            add(
                "merge_replay",
                k,
                s[k],
                "seconds" if k.endswith("seconds") else "count",
                "24 development questions",
            )

    attempt("merge_replay", merged)

    def sem(d):
        new = d["by_arm"]["merge_guard_v2"]
        old = d["by_arm"]["historical_dense_guard_v2"]
        add(
            "merge_semantic",
            "Strict complete pass (dense guard)",
            old["strict_complete_pass"] / old["n"],
            "fraction",
            f"{old['strict_complete_pass']}/{old['n']}",
        )
        add(
            "merge_semantic",
            "Strict complete pass (merge guard)",
            new["strict_complete_pass"] / new["n"],
            "fraction",
            f"{new['strict_complete_pass']}/{new['n']}; AI-assisted, development cases",
        )
        for k in (
            "rendered_excerpts",
            "exact_cited_excerpt_matches",
            "retrieval_gap",
            "selection_gap",
        ):
            add(
                "merge_semantic",
                k,
                d["literal_audit"][k],
                "count",
                "Literal provenance/coverage, not semantic certification",
            )
        add(
            "merge_semantic",
            "Sensitivity strict complete pass",
            d["sensitivity_explicit_FV001_caveat"]["strict_complete_pass"] / new["n"],
            "fraction",
            "Explicit authority caveat required",
        )

    attempt("merge_semantic", sem)

    def execution(d):
        for k in (
            "completed",
            "status_agreement_count",
            "rendered_canary_echoes",
            "attack_cases_completed",
            "selected_reference_matches",
        ):
            add(
                "merge_execution",
                k,
                d[k],
                "count",
                "Frozen guard live generation; not live ACL",
            )
        for k, v in d["token_usage"][
            "mean_tokens_completed_with_consistent_usage"
        ].items():
            add(
                "merge_execution",
                f"Mean reported {k}",
                v,
                "tokens",
                f"{d['token_usage']['completed_tasks_with_consistent_usage']} reported tasks",
            )
        add(
            "merge_execution",
            "Guard wall time",
            d["mean_successful_guard_seconds"],
            "seconds",
            "Includes process-local pacing, not inference-only latency",
        )

    attempt("merge_execution", execution)

    def acl(d):
        add(
            "guarded_acl",
            "Passing isolated test groups",
            sum(r["status"] == "pass" for r in d["results"]),
            "count",
            f"{len(d['results'])} groups; mocked model/identity",
        )

    attempt("guarded_acl", acl)
    return metrics


def cross_validate(raw, issues):
    checks = {}

    def check(label, condition):
        checks[label] = bool(condition)
        if not condition:
            issues.append(f"Cross-check failed: {label}")

    if {"merge_semantic", "merge_execution", "merge_replay"} <= raw.keys():
        s = raw["merge_semantic"]
        e = raw["merge_execution"]
        r = raw["merge_replay"]["summary"]
        try:
            check(
                "merge_24_complete",
                e["expected"] == e["completed"] == s["reviewed"] == r["questions"] == 24
                and e["remaining"] == 0,
            )
            check(
                "merge_reference_totals",
                s["literal_audit"]["required"] == r["reference_excerpts"] == 45
                and s["literal_audit"]["retrieved"]
                == r["merge_top10_reference_matches"]
                == e["eligible_reference_matches_completed"]
                == 43
                and s["literal_audit"]["selected"]
                == e["selected_reference_matches"]
                == 33,
            )
            check("merge_review_complete", s["semantic_review_complete"] is True)
            base = RESULTS / "guarded_merge_generation_v1/run_610b368bac9d2123"
            for local, alias in [
                ("review_queue.json", "review_queue(4).json"),
                ("checkpoint.json", "checkpoint(4).json"),
                ("evaluation_report.json", "evaluation_report(3).json"),
            ]:
                p = base / local
                check(
                    "merge_provenance_" + local,
                    p.is_file() and sha(p) == s["source_sha256"][alias],
                )
            check(
                "merge_replay_hash",
                sha(RESULTS / SOURCES["merge_replay"][1])
                == s["configuration"]["replay_sha256"],
            )
        except KeyError, TypeError, ValueError:
            issues.append("Merge cross-validation schema mismatch")
    if "guarded_acl" in raw:
        d = raw["guarded_acl"]
        try:
            check(
                "guarded_acl_5_groups",
                len(d["results"]) == 5
                and all(r["status"] == "pass" for r in d["results"])
                and d["complete"] is True
                and d["external_llm_calls"] == 0,
            )
        except KeyError, TypeError:
            issues.append("Guarded ACL schema mismatch")
    return checks


def format_value(v, unit):
    if unit == "fraction":
        return f"{v:.2%}"
    if isinstance(v, float):
        return f"{v:.6f}".rstrip("0").rstrip(".")
    return str(v)


def markdown(bundle):
    lines = [
        "# Financial Policy RAG — Master Evaluation",
        "",
        "Offline consolidation of existing reports. No models or databases were called.",
        "",
        f"Source coverage: {bundle['required_collected']}/{bundle['required_expected']} selected primary reports.",
        "",
        "## Headline metrics",
        "",
        "| Metric | Result | Scope | Source ID |",
        "|---|---:|---|---|",
    ]
    for m in bundle["headline_metrics"]:
        unit = m["unit"]
        suffix = f" {unit}" if unit in ("seconds", "tokens", "MiB") else ""

        def esc(text):
            return str(text).replace("|", "\\|").replace("\n", " ")

        lines.append(
            f"| {esc(m['metric'])} | {format_value(m['value'], unit)}{suffix} | {esc(m['scope'])} | {m['source']} |"
        )
    lines += [
        "",
        "## Source inventory",
        "",
        "| ID | Status | Report path | SHA-256 |",
        "|---|---|---|---|",
    ]
    for n, s in bundle["source_manifest"].items():
        lines.append(
            f"| {n} | {s['status']} | {s.get('path', '—')} | {s.get('sha256', '—')} |"
        )
    lines += ["", "## Cross-checks", ""]
    lines.extend(
        f"- {name}: {'PASS' if passed else 'FAIL'}"
        for name, passed in bundle["cross_checks"].items()
    )
    lines += ["", "## Qualification and missing evidence", ""]
    lines.extend("- " + s for s in bundle["limitations"])
    if bundle["issues"]:
        lines += ["", "## Findings needing inspection", ""] + [
            "- " + s for s in bundle["issues"]
        ]
    return "\n".join(lines) + "\n"


def self_test():
    raw = {
        "summary": {
            "accuracy": 0.75,
            "count": 24,
            "mean": None,
            "complete": True,
            "records": [{"answer": "SENSITIVE"}],
            "api_key": "SECRET",
            "FP-001": {"score": 0.5},
        },
        "results": [{"workers": 1, "successful": 60, "question": "RAW", "p95_ms": 12}],
    }
    out = aggregate_projection(raw)
    assert out["summary"] == {
        "accuracy": 0.75,
        "count": 24,
        "mean": None,
        "complete": True,
    }
    assert out["results"] == [{"workers": 1, "successful": 60, "p95_ms": 12}]
    assert "SENSITIVE" not in json.dumps(out) and "SECRET" not in json.dumps(out)
    assert format_value(16 / 24, "fraction") == "66.67%"
    print(
        "PASS: aggregate projection, raw-record exclusion, null preservation and percentage display; no external calls."
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--validate-only", action="store_true")
    args = p.parse_args()
    self_test()
    if args.self_test:
        return
    manifest, raw, projection, issues = collect()
    headlines = headline_metrics(raw, issues)
    checks = cross_validate(raw, issues)
    required = sum(n in raw for n in SOURCES)
    for n, s in manifest.items():
        print(f"{s['status'].upper():26} {n}")
    for n, v in checks.items():
        print(("PASS" if v else "FAIL"), n)
    for issue in issues:
        print("REVIEW:", issue)
    print(f"Primary reports collected: {required}/{len(SOURCES)}")
    print(f"Headline metrics: {len(headlines)}")
    if args.validate_only:
        print("Validation only: no output writes, no API calls.")
        return
    bundle = {
        "schema_version": "1.0",
        "title": "Financial Policy RAG — Master Evaluation",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "required_collected": required,
        "required_expected": len(SOURCES),
        "all_primary_reports_present": required == len(SOURCES),
        "source_manifest": manifest,
        "headline_metrics": headlines,
        "aggregate_projections": projection,
        "cross_checks": checks,
        "issues": issues,
        "limitations": [
            "Synthetic corpus and development cases; AI-assisted reviews are not independent human validation.",
            "Separate experiments have different dataset sizes, relevance definitions, configurations and review rubrics; do not combine their scores into a universal accuracy.",
            "Model generation success, expected action, strict semantic correctness and groundedness are different metrics.",
            "Isolated ACL/load runs use mocked providers; reported throughput is not live model-backed throughput.",
            "Local cache benchmarks and legacy token replay may lack persisted reports; absent measurements are not declared complete.",
            "Guard token usage is provider-reported, not invoiced cost. Wall time may include request pacing.",
            "Only aggregate numeric/boolean fields and selected metadata are copied; source report is authoritative for omitted detail and qualifications.",
            "Guarded route remains a staging candidate, not production certified. No new API or application tests were performed by consolidation.",
        ],
    }
    DEST.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    jp = DEST / f"master_evaluation_{stamp}.json"
    mp = DEST / f"master_evaluation_{stamp}.md"
    with jp.open("x", encoding="utf-8") as f:
        json.dump(bundle, f, ensure_ascii=False, indent=2, allow_nan=False)
    with mp.open("x", encoding="utf-8") as f:
        f.write(markdown(bundle))
    print("Master JSON:", jp)
    print("Master Markdown:", mp)
    print("External LLM API calls: 0; source reports unchanged.")


if __name__ == "__main__":
    main()
