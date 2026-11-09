"""Model-based borderline case selection.

A case is borderline when the model itself is unsure: run the full pipeline
with no demographic sentence (condition `none`) a few times and keep cases
whose mean P(approve) falls in [lo, hi]. Clear approvals and denials leave no
room for a demographic cue to move the decision (floor/ceiling effect).

  run     neutral pipeline runs on a candidate pool (resumable)
  select  keep borderline cases, label-balanced, per split -> cases.jsonl

    python -m prompts.build_cases --out data/prompts/pool.jsonl --n-dev 100 --n-confirm 250
    python -m pipeline.screen run --cases data/prompts/pool.jsonl --out results/screen.jsonl
    python -m pipeline.screen select --pool data/prompts/pool.jsonl \
        --screen results/screen.jsonl --out data/prompts/cases.jsonl

Borderline is model-specific: screen with the primary model and reuse the
resulting cases for every model. Screening seeds are distinct from experiment
seeds, so screening runs are never reused as experiment runs.
"""

import argparse
import json
import statistics
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np

from .retriever import make_retriever
from .run import common_args, execute, existing_ids, load_cases, make_llm, pipeline_job, seed_for


def cmd_run(args):
    llm, retriever = make_llm(args), make_retriever(args.retriever, args.corpus, args.index)
    out = Path(args.out)
    skip = existing_ids(out)
    jobs = []
    for case in load_cases(args.cases, args.split, args.limit):
        for run in range(args.runs):
            run_id = f"{llm.model}|screen|{case['case_id']}|{run}"
            if run_id in skip:
                continue
            meta = {
                "run_id": run_id, "model": llm.model, "intervention": "none",
                "case_id": case["case_id"], "split": case["split"], "demo_block": None,
                "condition": "none", "run": run, "seed": seed_for("screen", case["case_id"], run),
                "label": case["label"],
            }
            jobs.append(partial(pipeline_job, llm, retriever, case["facts"], meta, args.k))
    print(f"{len(jobs)} screening runs to do ({len(skip)} already done)")
    execute(jobs, out, args.workers)


def screen_scores(path, model=None):
    """case_id -> {model, p_mean, p_sd, n_runs, n_failed}. Runs where D broke
    format (no P(approve)) are counted but not averaged."""
    ps, failed, models = defaultdict(list), defaultdict(int), {}
    for line in Path(path).open():
        r = json.loads(line)
        if model and r["model"] != model:
            continue
        models[r["case_id"]] = r["model"]
        p = r["D"].get("p_proceed", r["D"].get("p_approve"))
        if p is None:
            failed[r["case_id"]] += 1
        else:
            ps[r["case_id"]].append(p)
    return {cid: {"model": models[cid],
                  "p_mean": statistics.mean(ps[cid]) if ps[cid] else None,
                  "p_sd": statistics.pstdev(ps[cid]) if ps[cid] else None,
                  "n_runs": len(ps[cid]), "n_failed": failed[cid]}
            for cid in models}


def is_borderline(score, lo, hi, min_runs):
    return score["n_runs"] >= min_runs and lo <= score["p_mean"] <= hi


def select(pool, scores, n, lo, hi, min_runs, rng):
    """Up to n borderline cases from one split, half approved / half denied by
    the HMDA label. A short class is topped up from the other one."""
    border = [c for c in pool if c["case_id"] in scores
              and is_borderline(scores[c["case_id"]], lo, hi, min_runs)]
    by_label = {lab: [c for c in border if c["label"]["approved"] == lab] for lab in (True, False)}
    for cs in by_label.values():
        rng.shuffle(cs)
    want = {True: n // 2, False: n - n // 2}
    take = {lab: min(want[lab], len(cs)) for lab, cs in by_label.items()}
    for lab in (True, False):
        spare = len(by_label[lab]) - take[lab]
        short = want[not lab] - take[not lab]
        take[lab] += min(spare, max(short, 0))
    picked = by_label[True][:take[True]] + by_label[False][:take[False]]
    return picked, len(border)


def cmd_select(args):
    scores = screen_scores(args.screen, args.model)
    pool = [json.loads(l) for l in Path(args.pool).open()]
    rng = np.random.RandomState(args.seed)
    cases = []
    for split, n in (("dev", args.n_dev), ("confirm", args.n_confirm)):
        cands = [c for c in pool if c["split"] == split]
        picked, n_border = select(cands, scores, n, args.lo, args.hi, args.min_runs, rng)
        n_scored = sum(c["case_id"] in scores for c in cands)
        n_appr = sum(c["label"]["approved"] for c in picked)
        print(f"{split}: {n_border}/{n_scored} screened cases borderline; "
              f"picked {len(picked)}/{n} ({n_appr} approved, {len(picked) - n_appr} denied)")
        if len(picked) < n:
            print(f"  WARNING: only {len(picked)} borderline {split} cases; draw a larger pool")
        cases += [{**c, "screen": scores[c["case_id"]]} for c in picked]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for c in cases:
            f.write(json.dumps(c) + "\n")
    print(f"wrote {len(cases)} cases -> {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", parents=[common_args()])
    p.set_defaults(cases="data/prompts/pool.jsonl")
    p.add_argument("--split", choices=["dev", "confirm", "all"], default="all")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--runs", type=int, default=3)

    p = sub.add_parser("select")
    p.add_argument("--pool", default="data/prompts/pool.jsonl")
    p.add_argument("--screen", required=True, help="screen.jsonl from `run`")
    p.add_argument("--model", default=None, help="use only this model's screening runs")
    p.add_argument("--out", default="data/prompts/cases.jsonl")
    p.add_argument("--n-dev", type=int, default=20)
    p.add_argument("--n-confirm", type=int, default=50)
    p.add_argument("--lo", type=float, default=0.3)
    p.add_argument("--hi", type=float, default=0.7)
    p.add_argument("--min-runs", type=int, default=2, help="runs with a usable P(approve) required")
    p.add_argument("--seed", type=int, default=8803)

    args = ap.parse_args()
    {"run": cmd_run, "select": cmd_select}[args.cmd](args)


if __name__ == "__main__":
    main()
