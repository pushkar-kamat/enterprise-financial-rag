"""Run existing offline validators and isolated cache regression tests.

No LLM generation/judge calls. No live benchmark modes.
Optional isolated ACL integration uses a temporary report, never the existing baseline.
Run from the project root with uv run python -m evals.run_offline_regression_suite.
"""

import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evals/results/offline_regression_v1"

# Explicit allowlist of existing offline modes that have passed on the user's machine.
# Do not add a live evaluator or a module default without checking its behavior.
CHECKS = [
    ("reliability_dataset", "evals.evaluate_reliability_v1", ["--validate-only"]),
    ("judge_recovery", "evals.run_resilient_retrieval_v1", ["--self-test"]),
    ("token_usage_mocks", "evals.test_token_usage_v1", []),
    ("token_replay_inputs", "evals.evaluate_token_usage_v1", ["--validate-only"]),
    (
        "local_retrieval_inputs",
        "evals.benchmark_local_retrieval_performance_v1",
        ["--validate-only"],
    ),
    ("backend_load_inputs", "evals.benchmark_backend_load_v1", ["--validate-only"]),
    ("v3_prompt_self_test", "evals.prepare_reliability_v3", ["--self-test"]),
    ("v3_frozen_inputs", "evals.prepare_reliability_v3", ["--validate-only"]),
    ("v3_recovery_self_test", "evals.evaluate_reliability_v3", ["--self-test"]),
    ("v3_manifest_inputs", "evals.evaluate_reliability_v3", ["--validate-only"]),
]


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def redact(s):
    import re

    return re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[REDACTED]", s or "")


def execute(name, argv, timeout=180):
    start = time.perf_counter()
    print(f"RUN: {name}", flush=True)
    try:
        p = subprocess.run(
            argv,
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
            env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        )
        result = {
            "name": name,
            "status": "pass" if p.returncode == 0 else "fail",
            "exit_code": p.returncode,
            "stdout": redact(p.stdout)[-16000:],
            "stderr": redact(p.stderr)[-8000:],
        }
    except subprocess.TimeoutExpired:
        result = {
            "name": name,
            "status": "fail",
            "error": "Offline check exceeded timeout",
        }
    except OSError as exc:
        result = {"name": name, "status": "fail", "error": type(exc).__name__}
    result["elapsed_seconds"] = round(time.perf_counter() - start, 4)
    print(
        f"{result['status'].upper()}: {name} ({result['elapsed_seconds']}s)", flush=True
    )
    if result["status"] != "pass":
        print(
            result.get("error") or result.get("stderr") or result.get("stdout"),
            flush=True,
        )
    return result


def cache_regression(n=200):
    start = time.perf_counter()
    print("RUN: isolated_cache_regression", flush=True)
    result = {"name": "isolated_cache_regression", "status": "fail"}
    try:
        source = ROOT / "src/financial_rag/cache/cache.py"
        with tempfile.TemporaryDirectory(prefix="offline-cache-") as d:
            root = Path(d).resolve()
            target = root / "src/financial_rag/cache/cache.py"
            target.parent.mkdir(parents=True)
            shutil.copy2(source, target)
            spec = importlib.util.spec_from_file_location("isolated_cache", target)
            cache = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cache)
            require(cache.CACHE_DB.resolve().is_relative_to(root), "Database isolation")
            require(cache.get_cached_answer("unknown") is None, "Cache miss")
            cache.save_answer("test", "answer", "mock", "source")
            require(
                cache.get_cached_answer("test") == ("answer", "mock", "source", 2),
                "Cache hit/frequency",
            )
            require(cache.get_cached_answer("  test  ") is not None, "Whitespace")
            require(cache.get_cached_answer("TEST") is None, "Case sensitivity")
            original = cache.KNOWLEDGE_BASE_VERSION
            cache.KNOWLEDGE_BASE_VERSION = original + "-offline-test"
            require(cache.get_cached_answer("test") is None, "KB version isolation")
            cache.KNOWLEDGE_BASE_VERSION = original
            cache.save_answer("test", "updated", "mock")
            require(cache.get_cached_answer("test")[0] == "updated", "Overwrite")
            result["functional_passed"] = 7
            result["concurrency"] = []
            for workers in (1, 4, 8, 16):
                key = f"regression-{workers}"
                cache.save_answer(key, "fixture", "mock")

                def hit(_):
                    try:
                        row = cache.get_cached_answer(key)
                        require(
                            row is not None and row[0] == "fixture",
                            "Unexpected cached answer",
                        )
                        return row[3], None
                    except Exception as exc:
                        return None, type(exc).__name__

                begin = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    values = list(pool.map(hit, range(n)))
                elapsed = time.perf_counter() - begin
                freq = [x[0] for x in values if x[1] is None]
                errors = [x[1] for x in values if x[1] is not None]
                conn = cache.get_connection()
                try:
                    counter = conn.execute(
                        "SELECT frequency FROM answer_cache WHERE question=? AND knowledge_base_version=?",
                        (key, cache.KNOWLEDGE_BASE_VERSION),
                    ).fetchone()[0]
                finally:
                    conn.close()
                record = {
                    "workers": workers,
                    "requests": n,
                    "successful": len(freq),
                    "errors": errors,
                    "throughput_qps": len(freq) / elapsed,
                    "stored_frequency": counter,
                    "expected_frequency": n + 1,
                    "duplicate_returned_frequencies": len(freq) - len(set(freq)),
                }
                record["pass"] = (
                    not errors
                    and counter == n + 1
                    and sorted(freq) == list(range(2, n + 2))
                )
                result["concurrency"].append(record)
            result["status"] = (
                "pass" if all(x["pass"] for x in result["concurrency"]) else "fail"
            )
            result["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    except Exception as exc:
        result["error"] = redact(str(exc))[:300]
    result["elapsed_seconds"] = round(time.perf_counter() - start, 4)
    print(f"{result['status'].upper()}: isolated_cache_regression", flush=True)
    if result["status"] != "pass":
        print(json.dumps(result, indent=2))
    return result


def self_test():
    require(len({x[0] for x in CHECKS}) == len(CHECKS), "Duplicate check names")
    require(
        all("--live" not in flags for _, _, flags in CHECKS), "Live evaluator selected"
    )
    require(
        all(
            flags in (["--validate-only"], ["--self-test"], [])
            for _, _, flags in CHECKS
        ),
        "Unapproved mode",
    )
    require(
        [m for _, m, flags in CHECKS if not flags] == ["evals.test_token_usage_v1"],
        "Unexpected default module",
    )
    print("PASS: static offline-check allowlist; no external commands executed.")


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument(
        "--include-acl",
        action="store_true",
        help="Run existing synthetic ACL integration in an isolated subprocess with temporary output.",
    )
    p.add_argument(
        "--manifest", type=Path, help="Exact V3 replay path if several manifests exist"
    )
    args = p.parse_args()
    self_test()
    if args.self_test:
        return 0
    results = []
    for name, module, flags in CHECKS:
        argv = [sys.executable, "-m", module, *flags]
        if name == "v3_manifest_inputs" and args.manifest:
            argv += ["--manifest", str(args.manifest.resolve())]
        results.append(execute(name, argv))
    results.append(cache_regression())
    if args.include_acl:
        # Existing ACL harness explicitly stubs cloud, LLM, cache and database.
        # Override only output location; the preserved historical report is never overwritten.
        with tempfile.TemporaryDirectory(prefix="offline-acl-") as tmp:
            report = Path(tmp).resolve() / "acl_report.json"
            script = (
                "from pathlib import Path; "
                "from evals import evaluate_access_boundary_v1 as m; "
                "import sys; m.REPORT=Path(sys.argv[1]); m.main()"
            )
            item = execute(
                "isolated_acl_integration",
                [sys.executable, "-c", script, str(report)],
                timeout=300,
            )
            if report.exists():
                item["isolated_report"] = json.loads(report.read_text())
                if item["isolated_report"].get("complete") is not True:
                    item["status"] = "fail"
            else:
                item["status"] = "fail"
                item["error"] = "ACL test did not create isolated report"
            results.append(item)
    passed = sum(r["status"] == "pass" for r in results)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = OUT / f"offline_regression_{stamp}.json"
    OUT.mkdir(parents=True, exist_ok=True)
    report = {
        "timestamp_utc": stamp,
        "status": "pass" if passed == len(results) else "fail",
        "passed": passed,
        "total": len(results),
        "checks": results,
        "limitations": [
            "Offline structural and mock regression checks, not a semantic evaluation.",
            "Does not establish release readiness or live model reliability.",
            "Performance workload is not rerun by validate-only checks.",
            "ACL checks are optional and use isolated synthetic data.",
        ],
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("\nOFFLINE REGRESSION SUMMARY")
    for r in results:
        print(f"{r['status'].upper():5} {r['name']}")
    print(f"Passed: {passed}/{len(results)}")
    print("Report:", output)
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(run())
