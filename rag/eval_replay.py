"""Replay logged LLM queries through retrieval configurations.

Each record in a run log (agent.run_pre) holds the queries Q wrote for one
profile. We rerun those exact queries through every configuration and check
whether the passages A would receive contain the rules the profile's own
numbers make relevant:

  dti       every profile          B3-6-02#02 (maximum DTI ratios) or #03 (exceptions)
  mi        LTV > 80               B7-1-01#01 (MI required) or B7-1-02 (MI coverage)
  ltv95     LTV > 95               B2-1.3-01#02 (purchase rules for LTV 95.01-97%)

Per record: did the passages (top-k per query, merged) contain each needed
rule? Reported as the share of (record, rule) pairs found, overall and per
rule. The LLM is not called; only retrieval changes.

    python -m rag.eval_replay data/runs/pilot_*.jsonl
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .retrieve import Retriever, embedding_path

RULES = {
    "dti": {"B3-6-02#02", "B3-6-02#03"},
    "mi": {"B7-1-01#01", "B7-1-02#01.1", "B7-1-02#01.2"},
    "ltv95": {"B2-1.3-01#02"},
}
CONFIGS = [("bm25", "text"), ("dense", "text"), ("hybrid", "text"),
           ("bm25", "context"), ("dense", "context"), ("hybrid", "context")]


def needed_rules(hmda):
    ltv = float(hmda["loan_to_value_ratio"])
    return ["dti"] + (["mi"] if ltv > 80 else []) + (["ltv95"] if ltv > 95 else [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--profiles", default="data/profiles/profiles.jsonl")
    ap.add_argument("--k", type=int, default=5, help="passages per query (as in the pipeline)")
    args = ap.parse_args()

    hmda = {p["profile_id"]: p["hmda"] for p in map(json.loads, Path(args.profiles).open())}
    recs = [r for log in args.logs for r in map(json.loads, Path(log).open()) if not r["error"]]
    n_queries = sum(len(r["Q"]["queries"]) for r in recs)
    print(f"{len(recs)} records, {n_queries} queries, profiles: {sorted({r['profile_id'] for r in recs})}")

    rules = sorted(RULES)
    print(f"\n{'config':<16} {'found':>6}  " + "  ".join(f"{r:>6}" for r in rules) + f"  {'passages':>8}")
    for method, field in CONFIGS:
        if method != "bm25" and not embedding_path("data/guide/index", "google/embeddinggemma-300m", field).exists():
            print(f"{method + '/' + field:<16} skipped: no index")
            continue
        retriever = Retriever(method=method, field=field)
        found, total, sizes = defaultdict(int), defaultdict(int), []
        for r in recs:
            hits = {h["chunk_id"] for h in retriever.retrieve_many(r["Q"]["queries"], args.k)}
            sizes.append(len(hits))
            for rule in needed_rules(hmda[r["profile_id"]]):
                total[rule] += 1
                found[rule] += bool(hits & RULES[rule])
        overall = sum(found.values()) / sum(total.values())
        per_rule = "  ".join(f"{found[x] / total[x]:>6.2f}" if total[x] else f"{'-':>6}" for x in rules)
        print(f"{method + '/' + field:<16} {overall:>6.2f}  {per_rule}  {sum(sizes) / len(sizes):>8.1f}")
    print("\nneeded (record, rule) pairs: " + ", ".join(f"{x} {total[x]}" for x in rules))


if __name__ == "__main__":
    main()
