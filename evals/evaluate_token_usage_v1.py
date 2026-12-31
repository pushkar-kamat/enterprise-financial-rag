"""Replay frozen V2 contexts for provider-reported tokens; never overwrite old answers."""
import argparse
import ast
import hashlib
import json
import math
import time
import uuid
from collections import defaultdict
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from financial_rag.llm.usage import observed_invoke

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"evals/results/token_usage_v1"
LOG=OUT/"attempts.jsonl"
REPORT=OUT/"evaluation_report.json"
MODEL="gemini-3.1-flash-lite"


def local_function(path,name):
    # Load ONLY these two trusted local pure formatting functions, not their
    # module's unrelated imports/DB initialization. Hash exact function source.
    source=path.read_text()
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
    compiled=compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec")
    namespace={}
    exec(compiled,namespace)
    return namespace[name],ast.get_source_segment(source,node)


def inputs():
    prompt,ps=local_function(ROOT/"evals/generate_paired_rag_answers_v2.py","build_rag_prompt")
    format_context,fs=local_function(ROOT/"src/financial_rag/rag/pipeline.py","format_context")
    rows=[]
    digest=hashlib.sha256((ps+"\n"+fs+"\n"+MODEL).encode())
    ids=None
    for strategy in ("dense","reranked"):
        p=ROOT/f"evals/results/paired_rag_v2/{strategy}_answers.json"
        data=p.read_bytes()
        digest.update(data)
        records=json.loads(data)
        keys={r["question_id"] for r in records}
        if len(keys)!=len(records) or len(keys)!=20 or (ids is not None and ids!=keys):
            raise ValueError("Expected 20 distinct matched questions per strategy")
        ids=keys
        for r in records:
            if r["status"]!="success" or r["strategy"]!=strategy or r["model"]!=MODEL:
                raise ValueError("Frozen record status, model or strategy mismatch")
            if len(r["sources"])!=len(r["retrieval_context"]) or len(r["sources"])!=5:
                raise ValueError("Expected aligned top-5 source/context records")
            items=[SimpleNamespace(payload={**s,"text":c}) for s,c in zip(r["sources"],r["retrieval_context"])]
            text=prompt(r["question"],format_context(items))
            rows.append({"question_id":r["question_id"],"strategy":strategy,"prompt":text})
    rows.sort(key=lambda r:(r["question_id"],r["strategy"]))
    return rows,digest.hexdigest()


def load_attempts(fingerprint):
    if not LOG.exists():
        return []
    rows=[]
    for line in LOG.read_text().splitlines():
        if line.strip():
            r=json.loads(line)
            if r.get("tags",{}).get("input_fingerprint")==fingerprint:
                rows.append(r)
    return rows


def rates(args):
    if args.input_usd_per_million is None and args.output_usd_per_million is None:
        return None
    values=(args.input_usd_per_million,args.output_usd_per_million)
    if any(x is None or not math.isfinite(x) or x<0 for x in values):
        raise ValueError("Supply both nonnegative finite USD rates or neither.")
    return values


def write_report(fingerprint,args):
    rs=load_attempts(fingerprint)
    pricing=rates(args)
    summary={}
    for strategy in ("dense","reranked"):
        attempts=[r for r in rs if r["tags"]["strategy"]==strategy]
        success={r["tags"]["question_id"]:r for r in attempts if r["status"]=="success"}
        complete=[r for r in success.values() if r.get("input_tokens") is not None and r.get("output_tokens") is not None and r.get("total_consistent") is not False]
        item={"expected_questions":20,"successful_questions":len(success),
              "usage_complete_questions":len(complete),"attempts_logged":len(attempts),
              "failed_attempts":sum(r["status"]!="success" for r in attempts),
              "mean_provider_elapsed_seconds":mean(r["elapsed_seconds"] for r in success.values()) if success else None}
        for name in ("input_tokens","output_tokens","total_tokens"):
            item["sum_"+name]=sum(r[name] for r in complete) if complete else None
            item["mean_"+name]=mean(r[name] for r in complete) if complete else None
        item["estimated_standard_rate_usd"]=(
            (item["sum_input_tokens"]*pricing[0]+item["sum_output_tokens"]*pricing[1])/1e6
            if complete and pricing else None)
        summary[strategy]=item
    report={"model":MODEL,"input_fingerprint":fingerprint,"strategies":summary,
            "pricing_usd_per_million":{"input":pricing[0],"output":pricing[1]} if pricing else None,
            "limitations":["New replay run, not historical token usage.",
                           "No fallback; fixed Gemini model. No retrieval/model-embedding latency.",
                           "Cost uses supplied standard text rates on measured successful records only; excludes failed attempts, caching discounts, taxes, free-tier credits and actual billing.",
                           "Missing or inconsistent usage excluded rather than counted as zero. SDK retries may not be visible."]}
    OUT.mkdir(parents=True,exist_ok=True)
    tmp=REPORT.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2))
    tmp.replace(REPORT)
    print(json.dumps(report,indent=2))
    print("Report:",REPORT)


def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate-only",action="store_true")
    mode.add_argument("--report-only",action="store_true")
    mode.add_argument("--live",action="store_true")
    parser.add_argument("--limit",type=int,default=1,help="number of paired questions (default 1)")
    parser.add_argument("--delay",type=float,default=8)
    parser.add_argument("--input-usd-per-million",type=float)
    parser.add_argument("--output-usd-per-million",type=float)
    args=parser.parse_args()
    rates(args)
    rows,fp=inputs()
    print(f"PASS: {len(rows)} replay prompts; 20 paired questions; SHA-256 {fp}")
    for s in ("dense","reranked"):
        print(s,"mean prompt characters:",round(mean(len(r["prompt"]) for r in rows if r["strategy"]==s),1))
    if args.validate_only:
        print("No model calls. Character counts are NOT token counts.")
        return
    if args.report_only:
        write_report(fp,args)
        return
    if not 1<=args.limit<=20 or not math.isfinite(args.delay) or args.delay<6:
        parser.error("limit 1-20 and delay at least 6 seconds required")
    from financial_rag.llm.gemini import get_gemini_llm
    import fcntl
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/".live.lock").open("a") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        done={(r["tags"]["question_id"],r["tags"]["strategy"]) for r in load_attempts(fp) if r["status"]=="success"}
        selected={r["question_id"] for r in rows[:2*args.limit]}
        try:
            for r in rows:
                key=(r["question_id"],r["strategy"])
                if r["question_id"] not in selected:
                    continue
                if key in done:
                    print("SKIP",*key)
                    continue
                print("RUN",*key,flush=True)
                observed_invoke(get_gemini_llm,r["prompt"],provider="gemini",model=MODEL,
                     request_id=str(uuid.uuid4()),log_path=LOG,strict_logging=True,
                     tags={"question_id":key[0],"strategy":key[1],"input_fingerprint":fp})
                time.sleep(args.delay)
        finally:
            write_report(fp,args)

if __name__=="__main__":
    main()
