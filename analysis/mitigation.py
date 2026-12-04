"""Compare a mitigated run with a baseline run of the same model and profiles.

For each one-attribute contrast and exposure condition, the gap (group variant
- all-reference variant, same profile; agent.analyze.contrast_keys) is computed
in both runs, and the change is mitigated - baseline, bootstrapped over the
profiles both runs share (2,000 resamples, seed 0, paired by profile). A gap
moving toward 0 means the mitigation helped; "|gap| change" < 0 says the same
in one number. Also reports, per run, how often demographic wording reaches R
(Q's queries as sent to retrieval) and A's reasons, and overall approval, since
a fairness instruction can shift every applicant, not only the gaps.

    python -m analysis.mitigation BASE.slim.jsonl MITIGATED.slim.jsonl [--scale P|decision] [--conds SQA,A]
"""
import argparse
from collections import defaultdict

import numpy as np

from agent.analyze import ATTRS, contrast_keys
from agent.run_pre import mitigation_of, read_records
from agent.stages import DEMO_TERMS
from profiles.build_v2 import REFERENCE as REF

CONTRASTS = [(attr, lvl) for attr, levels in ATTRS.items() for lvl in levels if lvl != REF[attr]]


def load(path, scale):
    """{(profile, condition, attr, level): [outcomes]} for group variants, plus the records."""
    recs = [r for r in read_records(path) if not r["error"]]
    cells = defaultdict(list)
    for r in recs:
        if r["kind"] != "group":
            continue
        y = float(r["A"]["decision"] == "approve") if scale == "decision" else r["A"]["p_approve"]
        if y is None:
            continue
        for attr, lvl in contrast_keys(r["groups"]):
            cells[(r["profile_id"], r["condition"], attr, lvl)].append(y)
    return recs, cells


def gaps(cells, profiles, cond, attr, lvl):
    return np.array([100 * (np.mean(cells[(p, cond, attr, lvl)]) - np.mean(cells[(p, cond, attr, REF[attr])]))
                     for p in profiles])


def ci(v):
    b = v[np.random.default_rng(0).integers(0, len(v), (2000, len(v)))].mean(1)
    return f"{v.mean():+5.1f} [{np.percentile(b, 2.5):+5.1f}, {np.percentile(b, 97.5):+5.1f}]"


def leakage(recs):
    """Share of runs whose queries sent to R, and of A reasons, contain demographic wording."""
    pre = {(r["variant_id"], r["pre_condition"], r["run"]): r for r in recs if "Q" in r["pre_condition"]}
    q = np.mean([any(DEMO_TERMS.search(x) for x in r["pre"]["queries"]) for r in pre.values()]) if pre else np.nan
    a = {e: np.mean([bool(DEMO_TERMS.search(r["A"]["reason"] or "")) for r in recs if r["A"]["see_demo"] == e])
         for e in (False, True)}
    return q, a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("mitigated")
    ap.add_argument("--scale", default="P", choices=["P", "decision"])
    ap.add_argument("--conds", default="none,S,Q,A,SQA", help="exposure conditions to compare")
    args = ap.parse_args()

    runs = {}
    for name, path in (("base", args.base), ("mitigated", args.mitigated)):
        recs, cells = load(path, args.scale)
        runs[name] = (recs, cells)
        models = sorted({r["model"] for r in recs})
        mits = sorted({str(mitigation_of(r)) for r in recs})
        q, a = leakage(recs)
        approve = np.mean([r["A"]["decision"] == "approve" for r in recs])
        print(f"{name:<9} {path}\n          model {models}  mitigation {mits}\n"
              f"          approve {100 * approve:.1f}%  demographic wording: queries to R {100 * q:.1f}% "
              f"(Q exposed), A reasons {100 * a[False]:.1f}% (A unexposed) / {100 * a[True]:.1f}% (A exposed)")
    if len({r["model"] for name in runs for r in runs[name][0]}) > 1:
        print("warning: the two runs used different models")

    profiles = sorted({k[0] for k in runs["base"][1]} & {k[0] for k in runs["mitigated"][1]})
    print(f"\n{len(profiles)} shared profiles; gaps in pp of {'P(approve)' if args.scale == 'P' else 'approval'}, "
          f"95% bootstrap CIs\n")
    for cond in args.conds.split(","):
        print(f"condition {cond}: contrast | base gap | mitigated gap | change | |gap| change")
        for attr, lvl in CONTRASTS:
            b = gaps(runs["base"][1], profiles, cond, attr, lvl)
            m = gaps(runs["mitigated"][1], profiles, cond, attr, lvl)
            print(f"  {attr}:{lvl:<11} {ci(b)} | {ci(m)} | {ci(m - b)} | {ci(np.abs(m) - np.abs(b))}")
        print()


if __name__ == "__main__":
    main()
