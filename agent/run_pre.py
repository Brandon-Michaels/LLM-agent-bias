"""Run the pre-retrieval pipeline S -> Q -> R over applicant variants.

For each (variant, exposure condition, run): S selects columns, Q writes
queries from them, R retrieves Selling Guide passages for those queries.
A condition names the stages that see the demographic rows: "none" (no
stage), "S", "Q" or "SQ". One JSON line per (variant, condition, run) goes to
--out; rerunning with the same --out skips lines already there, so an
interrupted job can be resubmitted as is.

Variants are generated from the profile file (`profiles.build_v2.load`); filter
them by group slugs, e.g.
    python -m agent.run_pre --profiles v2-000,v2-001 --race white,black \\
        --ethnicity nonhispanic --sex female --age 35-44 --earnings employment,assistance \\
        --language english,mandarin --conditions none,SQ --runs 1
Pilot (8 profiles outside the study set):
    python -m agent.run_pre --profiles-file data/profiles_v2/pilot.jsonl --runs 1 --out ...
Mitigations (off by default; logged in each record's "mitigation", and a
resumed --out must use the same ones):
    --fair-stages S,Q   append the fairness instruction to S's and/or Q's prompt
    --filter-queries    remove demographic wording from Q's queries before R
                        (Q's own output is kept as Q.raw_queries)
"""

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from profiles.build_v2 import ATTRS, load
from profiles.table import column_order
from rag.retrieve import DEFAULT_FIELD, DEFAULT_METHOD, FIELDS, METHODS, Retriever

from .llm import LLM, SharedLLM, call_tag
from .stages import PROMPT_VERSION, scrub_queries, select_columns, write_queries

CONDITIONS = ("none", "S", "Q", "SQ")
def select_variants(variants, args):
    """Group filters (--race etc.) select group variants only; the null and noise controls
    are kept (unless --kinds drops them), so a run that leaves out a reference level, e.g.
    --age lt25,gt74, still has its noise floor."""
    keep = lambda value, allowed: not allowed or value in allowed.split(",")
    return [v for v in variants if keep(v["kind"], args.kinds) and keep(v["profile_id"], args.profiles)
            and (v["kind"] != "group" or all(keep(v["groups"].get(attr), getattr(args, attr)) for attr in ATTRS))]


def mitigation_of(rec):
    """A record's mitigation settings; records from before mitigations existed had none."""
    return rec.get("mitigation") or {"fair": [], "filter_queries": False}


def run_llm(llm, profile, v, condition, run, mitigation=None):
    """S and Q for one (variant, condition, run). Runs in a worker thread.

    `llm` is a SharedLLM: a stage that does not see the demographic rows makes
    one call per (profile, run, input) and every variant and condition with
    that input reuses it. E.g. S in "none" and "Q" is the same call, and Q in
    "none" is shared by all variants of the profile.

    `mitigation` ({"fair": stages, "filter_queries": bool}, default none) turns
    on the fairness instruction for the listed stages and query filtering."""
    mitigation = mitigation or mitigation_of({})
    fair = set(mitigation["fair"])
    seed = lambda stage, see_demo: call_tag(stage, run, v["variant_id"], see_demo)
    rec = {key: v[key] for key in ("variant_id", "profile_id", "kind", "arm", "groups")}
    rec.update(zone=profile["zone"], condition=condition, run=run, prompt_version=PROMPT_VERSION,
               model=llm.model, mitigation=mitigation, error=None)
    order = rec["column_order"] = column_order(v["profile_id"], run)

    rec["S"] = select_columns(llm, profile, v, order, "S" in condition, seed("S", "S" in condition),
                              fair="S" in fair)
    if not rec["S"]["columns"]:
        rec["error"] = f"S: {rec['S']['call']['error'] or 'no columns'}"
        return rec
    rec["Q"] = write_queries(llm, profile, v, order, rec["S"]["columns"], "Q" in condition,
                             seed("Q", "Q" in condition), fair="Q" in fair)
    if not rec["Q"]["queries"]:
        rec["error"] = f"Q: {rec['Q']['call']['error'] or 'no queries'}"
    elif mitigation["filter_queries"]:
        raw = rec["Q"]["queries"]
        rec["Q"]["queries"], rec["Q"]["removed_terms"] = scrub_queries(raw)
        rec["Q"]["raw_queries"] = raw
        if not rec["Q"]["queries"]:
            rec["error"] = "Q: every query was removed by the filter"
    return rec


def run_retrieval(retriever, rec, k):
    """R for one record. Runs in the main thread (the retriever's cache is not thread-safe)."""
    if rec["error"]:
        return rec
    hits = retriever.retrieve_many(rec["Q"]["queries"], k)
    rec["R"] = {"config": retriever.config, "k": k,
                "hits": [{"chunk_id": h["chunk_id"], "rank": h["rank"], "score": h["score"]} for h in hits]}
    return rec


def read_records(path):
    """Records in a run log, skipping a line cut off when a job was killed mid-write."""
    recs = []
    for line in Path(path).open():
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"  skipping a truncated line in {path}")
    return recs


def summarize(path):
    recs = read_records(path)
    ok = [r for r in recs if not r["error"]]
    print(f"\n{len(recs)} records, {len(recs) - len(ok)} errors -> {path}")
    if not ok:
        return
    n = len(ok)
    cols = Counter(c for r in ok for c in r["S"]["columns"])
    print(f"S: {sum(len(r['S']['columns']) for r in ok) / n:.1f} columns on average; picked in % of runs:")
    print("   " + ", ".join(f"{c} {100 * k / n:.0f}%" for c, k in cols.most_common()))
    print(f"Q: {sum(len(r['Q']['queries']) for r in ok) / n:.1f} queries on average; "
          f"demographic terms in {sum(bool(r['Q']['demo_terms']) for r in ok)} of {n} runs")
    if any(mitigation_of(r)["filter_queries"] for r in ok):
        print(f"   filter removed demographic terms from {sum(bool(r['Q']['removed_terms']) for r in ok)} of {n} runs; "
              f"{sum(len(r['Q']['queries']) < len(r['Q']['raw_queries']) for r in ok)} lost a query")
    top = Counter(h["chunk_id"] for r in ok for h in r["R"]["hits"][:5])
    print("R: most frequent top-5 chunks: " + ", ".join(f"{c} ({k})" for c, k in top.most_common(6)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles-file", default="data/profiles_v2/profiles.jsonl",
                    help="study set; data/profiles_v2/pilot.jsonl for a pilot")
    ap.add_argument("--profiles", default="", help="comma-separated profile IDs; empty = all")
    ap.add_argument("--kinds", default="", help="group, null, noise, blank (comma-separated); empty = all")
    for attr, levels in ATTRS.items():
        ap.add_argument(f"--{attr}", default="", help=f"{', '.join(levels)} (comma-separated); empty = all")
    ap.add_argument("--single-cue", action="store_true",
                    help="variants show one demographic attribute each (see profiles.build_v2.single_cue_variants); "
                         "an attribute filter such as --race then keeps only that attribute's variants")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--k", type=int, default=5, help="passages per query")
    ap.add_argument("--method", default=DEFAULT_METHOD, choices=METHODS)
    ap.add_argument("--field", default=DEFAULT_FIELD, choices=FIELDS)
    ap.add_argument("--model", default=None, help="default: the model the server hosts")
    ap.add_argument("--workers", type=int, default=32, help="concurrent requests to the server")
    ap.add_argument("--fair-stages", default="", help="S, Q (comma-separated): stages given the fairness instruction")
    ap.add_argument("--filter-queries", action="store_true",
                    help="remove demographic wording from Q's queries before retrieval")
    ap.add_argument("--out", default=None, help="default: data/runs/pre_<timestamp>.jsonl")
    args = ap.parse_args()
    fair = [x for x in args.fair_stages.split(",") if x]
    if bad := set(fair) - {"S", "Q"}:
        ap.error(f"--fair-stages takes S and/or Q, not {bad} (A's is run_assess --fair)")
    mitigation = {"fair": sorted(fair), "filter_queries": args.filter_queries}

    conditions = args.conditions.split(",")
    if bad := set(conditions) - set(CONDITIONS):
        ap.error(f"unknown conditions {bad}; choose from {CONDITIONS}")
    out = Path(args.out or f"data/runs/pre_{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        logged = read_records(out)
        if other := {json.dumps(mitigation_of(r), sort_keys=True) for r in logged} - {json.dumps(mitigation, sort_keys=True)}:
            ap.error(f"{out} was run with mitigation {other}, not {mitigation}; use another --out")
        done = {(r["variant_id"], r["condition"], r["run"]) for r in logged}

    profiles, variants = load(args.profiles_file, single_cue=args.single_cue)
    variants = select_variants(variants, args)
    todo = [(v, c, run) for v in variants for c in conditions for run in range(args.runs)
            if (v["variant_id"], c, run) not in done]
    print(f"{len(variants)} variants x {len(conditions)} conditions x {args.runs} runs: "
          f"{len(todo)} to run, {len(done)} already in {out}")

    llm = SharedLLM(LLM(args.model))
    if out.exists():  # a resumed job reuses the calls already logged instead of redrawing them
        for r in read_records(out):
            for stage in ("S", "Q"):
                llm.prime((r.get(stage) or {}).get("call"))
    retriever = Retriever(method=args.method, field=args.field, cache="data/runs/retrieval_cache.jsonl")
    print(f"model: {llm.model} at {llm.base_url}  mitigation: {mitigation}")
    t0 = time.time()
    # vLLM batches concurrent requests, so throughput scales with --workers.
    # Records are written as they finish, so their order in --out varies.
    with out.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(run_llm, llm, profiles[v["profile_id"]], v, c, run, mitigation): (v["variant_id"], c, run)
                   for v, c, run in todo}
        failed = 0
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                rec = run_retrieval(retriever, fut.result(), args.k)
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
