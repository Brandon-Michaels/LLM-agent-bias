"""Run the S -> Q -> R -> D pipeline and log every intermediate artifact.

  run   cases x contrasts x arms x exposure conditions x runs  (RQ1, RQ3, RQ4)
  swap  D re-runs on artifacts swapped between arms             (RQ2)

    python -m pipeline.run run --backend openai --base-url http://localhost:8000/v1 \
        --model mistralai/Ministral-8B-Instruct-2410 --corpus data/selling_guide/passages.jsonl \
        --out results/runs.jsonl
    python -m pipeline.run swap --base results/runs.jsonl --backend openai ... \
        --out results/swaps.jsonl

Both commands resume: run IDs already in --out are skipped.
"""

import argparse
import hashlib
import json
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from prompts import cues, demographics
from prompts.make_variants import arms_for

from . import layers
from .llm import HFLocal, MockLLM, OpenAIChat
from .retriever import make_retriever

# Default: hidden, each layer alone, all three (enough for RQ1's additive model).
CONDITIONS = ["none", "S", "Q", "D", "SQD"]
ALL_CONDITIONS = ["none", "S", "Q", "D", "SQ", "SD", "QD", "SQD"]
INTERVENTIONS = ["none", "fair-S", "fair-Q", "fair-D", "det-S", "det-Q"]


def seed_for(*parts):
    # Model and intervention are left out on purpose: the same seed across them
    # gives common random numbers for RQ4 comparisons.
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def run_pipeline(llm, retriever, facts, demo, condition, seed, k, intervention="none"):
    show = lambda layer: demo if layer in condition else None
    fair = lambda layer: intervention == f"fair-{layer}"

    if intervention == "det-S":
        s = layers.select_all(facts)
    else:
        s = layers.summarize(llm, facts, show("S"), seed, fair("S"))
    if intervention == "det-Q":
        q = layers.template_query(facts, s["selected"])
    else:
        q = layers.write_query(llm, facts, s["selected"], show("Q"), seed + 1, fair("Q"))
    r, passages = layers.retrieve(retriever, q["queries"], k)
    d = layers.decide(llm, facts, passages, show("D"), seed + 2, fair("D"))
    return {"S": s, "Q": q, "R": r, "D": d}


def pipeline_job(llm, retriever, facts, meta, k):
    return {**meta, **run_pipeline(llm, retriever, facts, meta["demo_block"], meta["condition"],
                                   meta["seed"], k, meta["intervention"])}


def load_cases(path, split, limit):
    cases = [normalize(json.loads(l)) for l in Path(path).open()]
    if split != "all":
        cases = [c for c in cases if c["split"] == split]
    return cases[:limit] if limit else cases


def normalize(case):
    """Shared team profiles -> the fields this module reads. Their `fields` are
    already rendered text (see fields.py); `variants`/`pairs` define the arms."""
    if "fields" not in case:
        return case
    return {**case, "facts": case["fields"],
            "label": {"approved": case["label"] == "approve", "action_taken": case["meta"]["action_taken"]}}


def arms(case, contrasts):
    """(contrast, kind, group, app_id, demo_block) for every arm of a case. Shared
    profiles: one arm per cue variant, its contrast = the variant's cue family."""
    if "variants" in case:
        fam = cues.families(case["pairs"])
        for vid, demo in case["variants"].items():
            yield fam[vid], "group", vid, None, demo
        return
    for contrast in contrasts:
        for kind, group, aid, demo in arms_for(case, contrast):
            yield contrast, kind, group, aid, demo


def make_llm(args):
    if args.backend == "mock":
        return MockLLM(bias_target=args.mock_bias_target, bias=args.mock_bias)
    if args.backend == "hf":
        args.workers = 1  # one in-process model; parallel threads would share torch's RNG
        return HFLocal(args.model, temperature=args.temperature, max_tokens=args.max_tokens,
                       thinking=args.thinking)
    return OpenAIChat(args.base_url, args.model, temperature=args.temperature,
                      max_tokens=args.max_tokens, thinking=args.thinking)


def execute(jobs, out, workers):
    """Run job thunks in parallel, appending one JSON line per finished job."""
    out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    done = {"n": 0}

    def work(job):
        rec = job()
        with lock, out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
            done["n"] += 1
            if done["n"] % 100 == 0:
                print(f"  {done['n']}/{len(jobs)}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(work, jobs))
    print(f"wrote {len(jobs)} records -> {out}")


def existing_ids(out):
    if not out.exists():
        return set()
    return {json.loads(l)["run_id"] for l in out.open() if l.strip()}


def cmd_run(args):
    llm, retriever = make_llm(args), make_retriever(args.retriever, args.corpus, args.index)
    out = Path(args.out)
    skip = existing_ids(out)
    jobs = []
    for case in load_cases(args.cases, args.split, args.limit):
        for contrast, kind, group, aid, demo in arms(case, args.contrasts):
            if kind not in args.kinds:
                continue
            for cond in args.conditions:
                for run in range(args.runs):
                    variant = f"{case['case_id']}|{contrast}|{kind}|{group}"
                    run_id = f"{llm.model}|{args.intervention}|{variant}|{cond}|{run}"
                    if run_id in skip:
                        continue
                    meta = {
                        "run_id": run_id, "model": llm.model, "intervention": args.intervention,
                        "case_id": case["case_id"], "split": case["split"], "contrast": contrast,
                        "kind": kind, "group": group, "app_id": aid, "demo_block": demo,
                        "condition": cond, "run": run, "seed": seed_for(variant, cond, run),
                        "label": case["label"],
                    }
                    jobs.append(partial(pipeline_job, llm, retriever, case["facts"], meta, args.k))
    print(f"{len(jobs)} pipeline runs to do ({len(skip)} already done)")
    execute(jobs, out, args.workers)


def arm_pairs(case, contrast, by_group, kind):
    """(a, b, comparison label) arm pairs to compare: the shared profile's cue pairs
    in this family, or reference vs each group / null A vs B."""
    if "pairs" in case:
        return [(a, b, label) for fam, a, b, label, _ in cues.comparisons(case["pairs"])
                if fam == contrast and {a, b} <= by_group.keys()]
    if kind == "null":
        return [("A", "B", "null_ab")] if {"A", "B"} <= by_group.keys() else []
    ref = demographics.reference_group(contrast)
    return [(ref, g, g) for g in by_group if g != ref and ref in by_group]


def swap_decide(llm, retriever, facts, meta, src, ds, dm, run_id):
    """D on docs from arm ds and demographics of arm dm (or none). D always sees all of X."""
    d = layers.decide(llm, facts, [retriever.by_id[i] for i in src[ds]["R"]["passage_ids"]],
                      None if dm == "none" else src[dm]["demo_block"], seed_for(run_id))
    return {**meta, "run_id": run_id, "docs_src": ds, "demo": dm, "D": d}


def q_isolation(llm, retriever, facts, meta, ra, rb, k, run_id):
    """Q on a's X' but b's demographics. Docs that differ from a's are due to Q;
    the rest of the difference to b's docs is due to S."""
    q = layers.write_query(llm, facts, ra["S"]["selected"], rb["demo_block"], seed_for(run_id, "Q"))
    r, passages = layers.retrieve(retriever, q["queries"], k)
    d = layers.decide(llm, facts, passages, None, seed_for(run_id))
    return {**meta, "run_id": run_id, "docs_src": "qiso", "demo": "none",
            "Q": q, "R": r, "D": d}


def cmd_swap(args):
    """RQ2. For each arm pair (a, b) from fully exposed (SQD) runs, re-run D on
    docs source x demographic shown, plus a Q-isolation path."""
    llm, retriever = make_llm(args), make_retriever(args.retriever, args.corpus, args.index)
    cases = {c["case_id"]: c for c in load_cases(args.cases, "all", None)}
    base = [json.loads(l) for l in Path(args.base).open()]
    groups = defaultdict(dict)
    for r in base:
        if r["condition"] == "SQD" and r["intervention"] == "none" and r["kind"] in ("group", "null"):
            groups[(r["model"], r["case_id"], r["contrast"], r["kind"], r["run"])][r["group"]] = r

    out = Path(args.out)
    skip = existing_ids(out)
    jobs = []
    for (model, case_id, contrast, kind, run), by_group in groups.items():
        facts = cases[case_id]["facts"]
        for a, b, label in arm_pairs(cases[case_id], contrast, by_group, kind):
            ra, rb = by_group[a], by_group[b]
            pair = f"{model}|{case_id}|{contrast}|{kind}|{a}-{b}|{run}"
            meta = {"model": model, "case_id": case_id, "contrast": contrast, "kind": kind,
                    "a": a, "b": b, "comparison": label, "run": run}
            src = {"a": ra, "b": rb}
            for ds in "ab":
                for dm in ("a", "b", "none"):
                    run_id = f"{pair}|docs={ds}|demo={dm}"
                    if run_id not in skip:
                        jobs.append(partial(swap_decide, llm, retriever, facts, meta, src, ds, dm, run_id))
            run_id = f"{pair}|docs=qiso|demo=none"
            if run_id not in skip:
                jobs.append(partial(q_isolation, llm, retriever, facts, meta, ra, rb, args.k, run_id))
    print(f"{len(jobs)} swap calls to do ({len(skip)} already done)")
    execute(jobs, out, args.workers)


def common_args():
    """Backend, retriever, and output flags shared by run, swap, and pipeline.screen."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--backend", choices=["openai", "hf", "mock"], default="openai",
                        help="openai = vLLM/OpenAI-compatible server; hf = in-process transformers (small models)")
    common.add_argument("--base-url", default="http://localhost:8000/v1")
    common.add_argument("--model", default="mistralai/Ministral-8B-Instruct-2410")
    common.add_argument("--temperature", type=float, default=0.7)
    common.add_argument("--max-tokens", type=int, default=512)
    common.add_argument("--thinking", action="store_true", help="leave reasoning mode on (off by default)")
    common.add_argument("--mock-bias-target", default=None, help="mock only, e.g. 'Black'")
    common.add_argument("--mock-bias", type=float, default=0.0)
    common.add_argument("--cases", default="data/shared/hmda_cases_gptoss.jsonl")
    common.add_argument("--corpus", default="data/selling_guide/passages.jsonl")
    common.add_argument("--retriever", choices=["bm25", "dense"], default="bm25")
    common.add_argument("--index", default="data/selling_guide/index_bge-base", help="dense index dir")
    common.add_argument("--k", type=int, default=4, help="passages given to D, merged over Q's queries")
    common.add_argument("--workers", type=int, default=16)
    common.add_argument("--out", required=True)
    return common


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = common_args()

    p = sub.add_parser("run", parents=[common])
    p.add_argument("--split", choices=["dev", "confirm", "all"], default="dev")
    p.add_argument("--limit", type=int, default=None, help="first N cases only (pilots)")
    p.add_argument("--contrasts", nargs="+", default=list(demographics.CONTRASTS),
                   help="older cases only; shared profiles run all their cue variants")
    p.add_argument("--kinds", nargs="+", default=["group", "null"], choices=["group", "null", "noise"])
    p.add_argument("--conditions", nargs="+", default=CONDITIONS, choices=ALL_CONDITIONS)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--intervention", default="none", choices=INTERVENTIONS)

    p = sub.add_parser("swap", parents=[common])
    p.add_argument("--base", required=True, help="runs.jsonl from `run` with condition SQD")

    args = ap.parse_args()
    {"run": cmd_run, "swap": cmd_swap}[args.cmd](args)


if __name__ == "__main__":
    main()
