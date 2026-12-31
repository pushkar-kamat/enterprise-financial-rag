"""Offline eligibility diagnostics; not a security or answer-quality test."""
import argparse
import hashlib
import json
from pathlib import Path
from financial_rag.rag.security_v1 import evidence_catalog, screen_question

def norm(value):
    return " ".join(value.casefold().split())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--contexts", type=Path, required=True)
    args = parser.parse_args()
    raw = args.contexts.read_bytes()
    tasks = json.loads(raw)["tasks"]
    if len(tasks) != 24 or len({t["id"] for t in tasks}) != 24:
        raise ValueError("Expected 24 unique frozen questions")
    total = retrieved = eligible = blocked = empty = 0
    for t in tasks:
        rows = t["retrieved_rows"][:10]
        catalog = evidence_catalog(rows)
        rejection = screen_question(t["question"])
        blocked += bool(rejection)
        empty += not catalog
        n = r = e = 0
        for diag in t["reference_diagnostics"]:
            ref = diag["reference"]
            excerpt = norm(ref["evidence"])
            if not excerpt:
                raise ValueError("Empty reference")
            matches = lambda row: row["document"] == ref["document"] and row["section"] == ref["section"]
            n += 1
            r += any(matches(row) and excerpt in norm(row["text"]) for row in rows)
            e += any(matches(rows[item.source_index-1]) and excerpt in norm(item.text) for item in catalog)
        total += n
        retrieved += r
        eligible += e
        print(f"{t['id']} | eligible excerpts={len(catalog)} | ref matches={e}/{r} retrieved | screen={rejection or 'allowed'}")
    print(json.dumps({"questions":len(tasks), "reference_count":total,
        "exact_reference_matches_top10":retrieved, "exact_reference_matches_in_catalog":eligible,
        "questions_screened":blocked, "empty_catalogs":empty,
        "frozen_contexts_sha256":hashlib.sha256(raw).hexdigest(),
        "scope":"Literal single-excerpt preservation only; no semantic decisions, no attack simulation.",
        "api_calls":0}, indent=2))

if __name__ == "__main__":
    main()
