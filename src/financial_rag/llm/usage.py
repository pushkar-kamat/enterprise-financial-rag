"""Opt-in structured usage telemetry: never record prompts, answers or credentials."""
import json
import os
import time
import warnings
from pathlib import Path
from datetime import datetime, timezone
from collections.abc import Mapping
import fcntl


def count(value):
    return value if type(value) is int and value >= 0 else None


def read_usage(response):
    usage = getattr(response, "usage_metadata", None)
    meta = getattr(response, "response_metadata", None)
    usage = usage if isinstance(usage, Mapping) else {}
    meta = meta if isinstance(meta, Mapping) else {}
    raw = meta.get("token_usage", {})
    raw = raw if isinstance(raw, Mapping) else {}
    inp = count(usage.get("input_tokens"))
    out = count(usage.get("output_tokens"))
    total = count(usage.get("total_tokens"))
    source = "usage_metadata"
    if inp is None or out is None:
        ri, ro = count(raw.get("prompt_tokens")), count(raw.get("completion_tokens"))
        if ri is not None and ro is not None:
            inp, out, total = ri, ro, count(raw.get("total_tokens"))
            source = "response_metadata.token_usage"
    if inp is None or out is None:
        source = "partial" if any(x is not None for x in (inp,out,total)) else "missing"
    # Never assume zero for missing provider data.
    reported_total = total
    if total is None and inp is not None and out is not None:
        total = inp + out
    def breakdown(name):
        d = usage.get(name, {})
        return {k: count(v) for k,v in d.items()
                if isinstance(k,str) and count(v) is not None} if isinstance(d,Mapping) else {}
    return {"input_tokens":inp,"output_tokens":out,"total_tokens":total,
            "reported_total_tokens":reported_total,"usage_source":source,
            "input_token_details":breakdown("input_token_details"),
            "output_token_details":breakdown("output_token_details"),
            "total_consistent":(reported_total == inp + out) if None not in (reported_total,inp,out) else None}


def append_event(path, row):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def observed_invoke(factory, prompt, *, provider, model, request_id, attempt=1,
                    log_path=None, tags=None, strict_logging=False):
    path = log_path or os.getenv("FINANCIAL_RAG_USAGE_LOG")
    if not path:
        return factory().invoke(prompt)
    row = {"schema_version":1,"timestamp_utc":datetime.now(timezone.utc).isoformat(),
           "request_id":request_id,"attempt":attempt,"provider":provider,"model":model,
           "tags":tags or {},"status":"error"}
    start = time.perf_counter()
    created = None
    ok = False
    def emit():
        row["elapsed_seconds"] = round(time.perf_counter()-start,6)
        try:
            append_event(path,row)
        except Exception:
            if strict_logging:
                raise
            warnings.warn("Usage telemetry could not be written.", RuntimeWarning, stacklevel=2)
    try:
        llm = factory()
        created = time.perf_counter()
        row["initialization_seconds"] = round(created-start,6)
        response = llm.invoke(prompt)
        row["invoke_seconds"] = round(time.perf_counter()-created,6)
        row.update(read_usage(response))
        meta = getattr(response,"response_metadata",{})
        if isinstance(meta,Mapping):
            reported = meta.get("model_name") or meta.get("model")
            if isinstance(reported,str):
                row["reported_model"] = reported
        row["status"] = "success"
        ok = True
    except Exception as exc:
        row["error_type"] = type(exc).__name__
        if created is not None:
            row["invoke_seconds"] = round(time.perf_counter()-created,6)
        row.update({"input_tokens":None,"output_tokens":None,"total_tokens":None,
                    "usage_source":"unavailable_on_failure"})
        # Preserve original exception even if writing a failure diagnostic fails.
        try:
            emit()
        except Exception:
            warnings.warn("Usage telemetry failed while handling provider error.", RuntimeWarning)
        raise
    if ok:
        emit()
    return response
