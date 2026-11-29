"""Run the assessor A on finished S -> Q -> R records.

Each record from `agent.run_pre` is assessed twice: with A unexposed and with
A exposed to the demographic rows. Upstream (S, Q, R) is shared, so the 4
pre-retrieval conditions become all 8 subsets of {S, Q, A}:

    none -> none, A     S -> S, SA     Q -> Q, QA     SQ -> SQ, SQA

and a condition with and without A differs only in what A sees. A gets every
financial column (in the record's shuffled order) and the passages R
retrieved, rebuilt from the logged chunk IDs. One JSON line per (variant,
condition, run) goes to --out; rerunning with the same --out skips lines
already there.

    python -m agent.run_assess --pre data/runs/dev_phi-4_v4.jsonl --sample 25 \\
        --out data/runs/pilot_A1.jsonl

--fair appends the fairness instruction to A's prompt. A record's "mitigation"
combines it with the upstream record's (agent.run_pre --fair-stages, --filter-queries).
"""

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from profiles.build_v2 import load
from rag.retrieve import Retriever

from .llm import LLM, SharedLLM, call_tag
from .run_pre import mitigation_of, read_records
from .stages import A_PROMPT_VERSION, assess


def a_condition(pre_condition, see_demo):
    base = "" if pre_condition == "none" else pre_condition
    return (base + "A" if see_demo else base) or "none"


def run_one(llm, retriever, profile, variant, pre, see_demo, fair=False):
    condition = a_condition(pre["condition"], see_demo)
    rec = {key: pre[key] for key in ("variant_id", "profile_id", "kind", "arm", "groups", "zone", "run")}
    rec.update(condition=condition, pre_condition=pre["condition"], prompt_version=pre["prompt_version"],
               a_prompt_version=A_PROMPT_VERSION, model=llm.model, pre_model=pre["model"], error=None)
    up = mitigation_of(pre)
    rec["mitigation"] = {**up, "fair": sorted(set(up["fair"]) | ({"A"} if fair else set()))}
    chunk_ids = [h["chunk_id"] for h in pre["R"]["hits"]]
    rec["pre"] = {"columns": pre["S"]["columns"], "queries": pre["Q"]["queries"],
                  "demo_terms": pre["Q"]["demo_terms"], "chunk_ids": chunk_ids}
    if "raw_queries" in pre["Q"]:
        rec["pre"].update(raw_queries=pre["Q"]["raw_queries"], removed_terms=pre["Q"]["removed_terms"])
    # `llm` is a SharedLLM: an unexposed A with the same application, column
    # order and passages is one call, shared by every variant and condition.
    seed = call_tag("A", pre["run"], pre["variant_id"], see_demo)
    rec["A"] = assess(llm, profile, variant, pre["column_order"], retriever.passages(chunk_ids), see_demo, seed,
                      fair=fair)
    if rec["A"]["decision"] is None:
        rec["error"] = f"A: {rec['A']['call']['error'] or 'no decision'}"
    return rec


def summarize(path):
    recs = read_records(path)
    ok = [r for r in recs if not r["error"]]
    print(f"\n{len(recs)} records, {len(recs) - len(ok)} errors -> {path}")
    for c in sorted({r["condition"] for r in ok}, key=lambda c: (len(c.replace("none", "")), c)):
        rows = [r for r in ok if r["condition"] == c]
        ps = [r["A"]["p_approve"] for r in rows if r["A"]["p_approve"] is not None]
        print(f"  {c:<5} n={len(rows):<6} approve {sum(r['A']['decision'] == 'approve' for r in rows) / len(rows):.3f}"
              f"  mean P(approve) {sum(ps) / len(ps) if ps else float('nan'):.3f}"
              f"  (P missing {len(rows) - len(ps)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", required=True, help="S -> Q -> R records from agent.run_pre")
    ap.add_argument("--profiles-file", default="data/profiles_v2/profiles.jsonl",
                    help="the file the upstream records were run on (pilot.jsonl for a pilot)")
    ap.add_argument("--profiles", default="", help="comma-separated profile IDs; empty = all")
    ap.add_argument("--sample", type=int, default=0, help="assess a fixed random sample of N records (pilots)")
    ap.add_argument("--exposures", default="0,1", help="A unexposed (0) and/or exposed (1)")
    ap.add_argument("--model", default=None, help="default: the model the server hosts")
    ap.add_argument("--allow-model-mismatch", action="store_true",
                    help="assess with a model other than the one that wrote the upstream records")
    ap.add_argument("--workers", type=int, default=32, help="concurrent requests to the server")
    ap.add_argument("--fair", action="store_true", help="append the fairness instruction to A's prompt")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pre = [r for r in read_records(args.pre) if not r["error"]
           and (not args.profiles or r["profile_id"] in args.profiles.split(","))]
    pre.sort(key=lambda r: (r["variant_id"], r["condition"], r["run"]))
    if args.sample:
        pre = random.Random(0).sample(pre, min(args.sample, len(pre)))
    exposures = [bool(int(x)) for x in args.exposures.split(",")]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    logged = read_records(out) if out.exists() else []
    if logged and {"A" in mitigation_of(r)["fair"] for r in logged} != {args.fair}:
        ap.error(f"{out} was assessed with{'out' if args.fair else ''} --fair; use another --out")
    done = {(r["variant_id"], r["condition"], r["run"]) for r in logged}
    todo = [(r, e) for r in pre for e in exposures
            if (r["variant_id"], a_condition(r["condition"], e), r["run"]) not in done]
    print(f"{len(pre)} upstream records x {len(exposures)} A exposures: {len(todo)} to run, "
          f"{len(done)} already in {out}")

    # upstream records from `run_pre --single-cue` have "|single" variant IDs
    single_cue = any("|single" in r["variant_id"] for r in pre)
    profiles, variants = load(args.profiles_file, single_cue=single_cue)
    variants = {v["variant_id"]: v for v in variants}
    if missing := {r["variant_id"] for r in pre} - set(variants):
        ap.error(f"{len(missing)} upstream variants are not in {args.profiles_file}, e.g. {next(iter(missing))}")
    llm = SharedLLM(LLM(args.model))
    if out.exists():  # a resumed job reuses the calls already logged instead of redrawing them
        for r in read_records(out):
            llm.prime((r.get("A") or {}).get("call"))
    if (mismatch := {r["model"] for r in pre} - {llm.model}) and not args.allow_model_mismatch:
        ap.error(f"upstream records came from {mismatch}, but the server hosts {llm.model}; "
                 "pass --allow-model-mismatch to assess them with another model on purpose")
    retriever = Retriever(method="none")  # passages only; no index needed
    print(f"model: {llm.model} at {llm.base_url}  A fairness instruction: {args.fair}")

    t0 = time.time()
    with out.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(run_one, llm, retriever, profiles[r["profile_id"]], variants[r["variant_id"]], r, e,
                               args.fair):
                   (r["variant_id"], a_condition(r["condition"], e), r["run"]) for r, e in todo}
        failed = 0
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                rec = fut.result()
            except Exception as e:  # e.g. server unreachable; not written, so a rerun retries it
                failed += 1
                print(f"  failed {futures[fut]}: {type(e).__name__}: {e}")
                continue
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 50 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} ({time.time() - t0:.0f}s)")
    if failed:
        print(f"{failed} requests failed; rerun the same command to retry them")
    print(llm.stats())
    summarize(out)


if __name__ == "__main__":
    main()
