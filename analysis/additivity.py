"""RQ1: does the gap with all three stages exposed (SQA) equal the sum of the single-stage gaps?

Interaction = [gap(SQA) - gap(none)] - sum over X in S, Q, A of [gap(X) - gap(none)].
With the same sign as the summed single-stage shifts, the stages amplify each other; with
the opposite sign, they partly cancel. (Gaps here are against the reference level; for the
no-cue baseline with the blank-copy noise floor, see analysis/additivity_nocue.py.)

Gaps are per profile (group - reference, same profile), bootstrapped over profiles
(2,000 resamples, seed 0). Three scales:
  decision  approval rate, percentage points
  P         mean P(approve), percentage points
  logodds   log-odds of the per-profile mean P(approve), clipped to [0.001, 0.999]

The conclusion can depend on the scale (near 0 or 1, equal shifts in points are
unequal in log-odds), so report the scale with every result.

The null rows (identical copies) give the interaction from sampling alone, and
T = mean over profiles of [mean |interaction| over contrasts - mean |interaction|
over null pairs], as in the preregistration. The noise row (another application
ID) is reported but not part of T. Single-cue runs (`run_pre --single-cue`) are
detected from the variant IDs: each gap is then against the same attribute's
reference level, with one null pair per attribute.

    python -m analysis.additivity data/runs/v2_phi-4_A.slim.jsonl
"""
import sys
from collections import defaultdict

import numpy as np

from agent.analyze import ATTRS, controls, is_single_cue
from agent.run_pre import read_records
from profiles.build_v2 import REFERENCE as REF

# Every non-reference level of every attribute.
CONTRASTS = [(attr, lvl) for attr, levels in ATTRS.items() for lvl in levels if lvl != REF[attr]]
CONDS = ("none", "S", "Q", "A", "SQA")


def logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


SCALES = {"decision": (lambda x: 100 * np.mean(x), 1),   # (per-cell summary, decimals)
          "P": (lambda x: 100 * np.mean(x), 1),
          "logodds": (lambda x: logit(np.mean(x)), 2)}


def main(path):
    recs = [r for r in read_records(path) if not r["error"]]
    vals = {"decision": defaultdict(list), "P": defaultdict(list)}
    for r in recs:
        # outcome key: (attr, level) for a group variant, (kind, arm) for a null or noise control
        keys = r["groups"].items() if r["kind"] == "group" else [(r["kind"], r["arm"])]
        for key in keys:
            k = (r["profile_id"], r["condition"], key)
            vals["decision"][k].append(r["A"]["decision"] == "approve")
            vals["P"][k].append(r["A"]["p_approve"])
    profiles = sorted({k[0] for k in vals["P"]})
    nulls, noise = controls(is_single_cue(recs))
    # only contrasts whose both sides are in the run (a run filtered to e.g. --race white,black has no Asian rows)
    present = {k[2] for k in vals["P"]}
    shown = lambda rs: [(label, hi, lo) for label, hi, lo in rs if hi in present and lo in present]
    groups = shown([(f"{attr}:{lvl}", (attr, lvl), (attr, REF[attr])) for attr, lvl in CONTRASTS])
    nulls = shown(nulls)
    rows = groups + nulls + shown(noise)
    if is_single_cue(recs):
        print("single-cue run: each gap is against the same attribute's reference level")

    for scale, (summary, dp) in SCALES.items():
        store = vals["decision" if scale == "decision" else "P"]

        def gaps(c, hi, lo):
            return np.array([summary(store[(p, c, hi)]) - summary(store[(p, c, lo)]) for p in profiles])

        def ci(v):
            b = v[np.random.default_rng(0).integers(0, len(v), (2000, len(v)))].mean(1)
            return f"{v.mean():+.{dp}f} [{np.percentile(b, 2.5):+.{dp}f}, {np.percentile(b, 97.5):+.{dp}f}]"

        unit = "log-odds" if scale == "logodds" else "pp"
        print(f"\n{scale} ({unit}): shift vs none | sum of S, Q, A | SQA | interaction (SQA - sum)")
        inter = {}
        for label, hi, lo in rows:
            g = {c: gaps(c, hi, lo) for c in CONDS}
            d = {c: g[c] - g["none"] for c in CONDS[1:]}
            total = d["S"] + d["Q"] + d["A"]
            inter[label] = d["SQA"] - total
            print(f"{label:<9} S {ci(d['S'])}  Q {ci(d['Q'])}  A {ci(d['A'])} | sum {ci(total)} | "
                  f"SQA {ci(d['SQA'])} | interaction {ci(inter[label])}")

        # T: per profile, mean |interaction| over the demographic contrasts minus the mean
        # |interaction| of its null pairs (the noise floor); noise rows are reported, not in T.
        if not groups or not nulls:
            print("T not computed: needs at least one demographic contrast and one null pair")
            continue
        r = np.mean([np.abs(inter[label]) for label, _, _ in groups], axis=0)
        r0 = np.mean([np.abs(inter[label]) for label, _, _ in nulls], axis=0)
        print(f"T = mean |interaction| - null |interaction|: {ci(r - r0)}   "
              f"(|r| {r.mean():.{dp}f}, |r0| {r0.mean():.{dp}f}, {len(profiles)} profiles)")


if __name__ == "__main__":
    main(sys.argv[1])
