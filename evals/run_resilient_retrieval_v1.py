"""Resume remaining RAG retrieval metrics without changing fingerprinted scripts."""

import asyncio
import functools
import re
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

MIN_INTERVAL = 6.0
MAX_ATTEMPTS = 3
BACKOFF = (30, 60)
MAX_RETRY_WAIT = 120
STOP = None
REQUESTS = 0
LOCK = threading.Lock()
LAST_START = None


def wait_for_slot():
    global LAST_START, REQUESTS
    with LOCK:
        if LAST_START is not None:
            delay = MIN_INTERVAL - (time.monotonic() - LAST_START)
            if delay > 0:
                print(f"  [Rate limiter] Waiting {delay:.1f}s", flush=True)
                time.sleep(delay)
        LAST_START = time.monotonic()
        REQUESTS += 1
        print(f"  [Gemini SDK invocation #{REQUESTS}]", flush=True)


def install_limiter():
    from google.genai import models

    original_sync = models.Models.generate_content
    original_async = models.AsyncModels.generate_content

    @functools.wraps(original_sync)
    def sync(self, *args, **kwargs):
        wait_for_slot()
        return original_sync(self, *args, **kwargs)

    @functools.wraps(original_async)
    async def async_(self, *args, **kwargs):
        await asyncio.to_thread(wait_for_slot)
        return await original_async(self, *args, **kwargs)

    models.Models.generate_content = sync
    models.AsyncModels.generate_content = async_


def exception_text(exc):
    parts = []
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        parts.append(f"{type(exc).__name__}: {exc}")
        exc = exc.__cause__ or exc.__context__
    return "\n".join(parts)


def classify(error):
    s = error.casefold()
    is_quota = "429" in s or "resource_exhausted" in s or "quota exceeded" in s
    if is_quota:
        if any(
            x in s
            for x in (
                "requests per day",
                "requestsperday",
                "daily limit",
                "daily quota",
                "per day limit",
            )
        ):
            return "daily_quota"
        if any(
            x in s
            for x in (
                "requests per minute",
                "requestsperminute",
                "tokens per minute",
                "tokensperminute",
                "per minute limit",
            )
        ):
            return "minute_quota"
        return "unknown_quota"
    if any(
        x in s
        for x in (
            "503",
            "unavailable",
            "502",
            "504",
            "500 internal",
            "readtimeout",
            "connecttimeout",
            "timed out",
            "connection reset",
        )
    ):
        return "temporary_service_error"
    return "unexpected_error"


def suggested_wait(error):
    found = re.findall(
        r"(?:retry\s+in\s+|retryDelay['\"]?\s*:\s*['\"]?)(\d+(?:\.\d+)?)\s*s\b",
        error,
        flags=re.I,
    )
    return max([float(x) for x in found], default=0.0)


def safe_message(error):
    # Avoid printing long error payloads or potential credential values.
    return re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[REDACTED]", error)[:1000]


def evaluate_with_recovery(metric, test_case, *, sleep=time.sleep):
    global STOP
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            metric.measure(test_case)
            return {
                "score": metric.score,
                "reason": getattr(metric, "reason", None),
                "success": getattr(metric, "success", None),
                "status": "success",
                "attempts": attempt,
            }
        except Exception as exc:
            error = exception_text(exc)
            category = classify(error)
            print(
                f"    Attempt {attempt}/{MAX_ATTEMPTS}: {category}: {safe_message(error)[:250]}",
                flush=True,
            )
            retryable = category in ("minute_quota", "temporary_service_error")
            delay = (
                max(BACKOFF[attempt - 1], suggested_wait(error) + 2)
                if attempt < MAX_ATTEMPTS
                else 0
            )
            if not retryable or attempt == MAX_ATTEMPTS or delay > MAX_RETRY_WAIT:
                STOP = category
                return {
                    "score": None,
                    "reason": None,
                    "success": None,
                    "status": "error",
                    "error": safe_message(error),
                    "attempts": attempt,
                    "failure_category": category,
                }
            print(
                f"    [Backoff] Waiting {delay:.1f}s before restarting this metric.",
                flush=True,
            )
            sleep(delay)
    raise AssertionError("Unreachable retry state")


def main():
    global STOP
    # Only the retrieval phase is supported by this recovery launcher.
    args = sys.argv[1:]
    if "--phase" not in args and not any(x.startswith("--phase=") for x in args):
        sys.argv.extend(["--phase", "retrieval"])
    import argparse

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--phase", choices=("retrieval",), default="retrieval")
    parser.parse_known_args()

    from evals import evaluate_remaining_rag_metrics_v1 as target
    import fcntl

    target.OUTPUT.mkdir(parents=True, exist_ok=True)
    lockfile = target.OUTPUT / ".resilient_retrieval.lock"
    with lockfile.open("a") as active_run:
        try:
            fcntl.flock(active_run.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another resilient retrieval launcher is already running.")
            return 2
        # This uses the ORIGINAL function, including its existing thresholds,
        # judge, reason settings and unchanged metric implementations.
        original_factory = target.get_retrieval_metrics

        def sequential_metrics(judge):
            metrics = original_factory(judge)
            for name, metric in metrics.items():
                if not hasattr(metric, "async_mode"):
                    raise RuntimeError(f"Cannot verify sequential mode for {name}")
                metric.async_mode = False
                if metric.async_mode is not False:
                    raise RuntimeError(f"Unable to disable async mode for {name}")
            print("PASS: Retrieval metric async_mode=False", flush=True)
            return metrics

        install_limiter()
        target.get_retrieval_metrics = sequential_metrics
        target.evaluate_one = evaluate_with_recovery

        # Keep execution-mode metadata separate; the original evaluator retains
        # its normal input fingerprint, result format and checkpoint validation.
        import json

        runlog = target.OUTPUT / "resilient_retrieval_runs_v1.jsonl"

        def log(event, **details):
            with runlog.open("a") as f:
                f.write(
                    json.dumps(
                        {
                            "time_utc": datetime.now(timezone.utc).isoformat(),
                            "event": event,
                            **details,
                        }
                    )
                    + "\n"
                )

        print("RESILIENT RETRIEVAL EVALUATION", flush=True)
        print(
            "6s SDK invocation interval | sequential metrics | maximum 3 attempts",
            flush=True,
        )
        log(
            "start",
            judge=target.JUDGE_MODEL,
            min_interval=MIN_INTERVAL,
            async_mode=False,
            max_attempts=MAX_ATTEMPTS,
            backoff=list(BACKOFF),
        )
        try:
            target.main()
        except RuntimeError as exc:
            if STOP is not None and str(exc).startswith(
                "Evaluation failed. Checkpoint preserved."
            ):
                print(
                    f"\nPAUSED: {STOP}. Existing checkpoint and report preserved.",
                    flush=True,
                )
                log("paused", category=STOP, sdk_invocations=REQUESTS)
                return 75
            log("unexpected_failure", sdk_invocations=REQUESTS)
            raise
        except KeyboardInterrupt:
            print(
                "\nInterrupted. Previously saved metric results are preserved.",
                flush=True,
            )
            log("interrupted", sdk_invocations=REQUESTS)
            return 130
        log("finished_selected_questions", sdk_invocations=REQUESTS)
        print(f"Gemini SDK invocations this run: {REQUESTS}", flush=True)
        return 0


def self_test():
    global STOP

    class Metric:
        def __init__(self, errors):
            self.errors = iter(errors)
            self.score = 0.75
            self.reason = "synthetic"
            self.success = True
            self.calls = 0

        def measure(self, _):
            self.calls += 1
            error = next(self.errors, None)
            if error:
                raise RuntimeError(error)

    waits = []
    m = Metric(["503 UNAVAILABLE", "503 UNAVAILABLE", None])
    assert evaluate_with_recovery(m, None, sleep=waits.append)["status"] == "success"
    assert waits == [30, 60] and m.calls == 3
    waits.clear()
    m = Metric(
        ["429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel-FreeTier"]
    )
    assert (
        evaluate_with_recovery(m, None, sleep=waits.append)["failure_category"]
        == "daily_quota"
    )
    assert m.calls == 1 and not waits
    m = Metric(["429 requests per minute. Please retry in 40.5s.", None])
    assert evaluate_with_recovery(m, None, sleep=waits.append)["status"] == "success"
    assert waits == [42.5]
    waits.clear()
    m = Metric(["503 UNAVAILABLE"] * 3)
    assert evaluate_with_recovery(m, None, sleep=waits.append)["attempts"] == 3
    assert waits == [30, 60]
    waits.clear()
    m = Metric(["401 authentication failure"])
    assert evaluate_with_recovery(m, None, sleep=waits.append)["attempts"] == 1
    assert not waits
    STOP = None
    print("PASS: all 5 offline recovery tests; no API calls made.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    else:
        raise SystemExit(main())
