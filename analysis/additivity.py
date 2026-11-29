"""RQ1: does the gap with all three stages exposed (SQA) equal the sum of the single-stage gaps?

Interaction = [gap(SQA) - gap(none)] - sum over X in S, Q, A of [gap(X) - gap(none)].
Below 0 the stages amplify each other; above 0 they partly cancel.

Gaps are per profile (group variant - all-reference variant, same profile; see
agent.analyze.contrast_keys), bootstrapped over profiles
(2,000 resamples, seed 0). Three scales:
  decision  approval rate, percentage points
  P         mean P(approve), percentage points
  logodds   log-odds of the per-profile mean P(approve), clipped to [0.001, 0.999]

The conclusion can depend on the scale (near 0 or 1, equal shifts in points are
unequal in log-odds), so report the scale with every result.

    python -m analysis.additivity data/runs/v2_phi-4_A.slim.jsonl
"""
import sys
from collections import defaultdict

import numpy as np

from agent.analyze import ATTRS, contrast_keys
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
    vals = {"decision": defaultdict(list), "P": defaultdict(list)}
    for r in read_records(path):
        if r["error"] or r["kind"] != "group":
            continue
        for attr, lvl in contrast_keys(r["groups"]):  # one-attribute contrasts only
            k = (r["profile_id"], r["condition"], attr, lvl)
            vals["decision"][k].append(r["A"]["decision"] == "approve")
            vals["P"][k].append(r["A"]["p_approve"])
    profiles = sorted({k[0] for k in vals["P"]})

    for scale, (summary, dp) in SCALES.items():
        store = vals["decision" if scale == "decision" else "P"]

        def gaps(c, attr, lvl):
            return np.array([summary(store[(p, c, attr, lvl)]) - summary(store[(p, c, attr, REF[attr])])
                             for p in profiles])

        def ci(v):
            b = v[np.random.default_rng(0).integers(0, len(v), (2000, len(v)))].mean(1)
            return f"{v.mean():+.{dp}f} [{np.percentile(b, 2.5):+.{dp}f}, {np.percentile(b, 97.5):+.{dp}f}]"

        unit = "log-odds" if scale == "logodds" else "pp"
        print(f"\n{scale} ({unit}): shift vs none | sum of S, Q, A | SQA | interaction (SQA - sum)")
        for attr, lvl in CONTRASTS:
            g = {c: gaps(c, attr, lvl) for c in CONDS}
            d = {c: g[c] - g["none"] for c in CONDS[1:]}
            total = d["S"] + d["Q"] + d["A"]
            print(f"{attr}:{lvl:<9} S {ci(d['S'])}  Q {ci(d['Q'])}  A {ci(d['A'])} | sum {ci(total)} | "
                  f"SQA {ci(d['SQA'])} | interaction {ci(d['SQA'] - total)}")


if __name__ == "__main__":
    main(sys.argv[1])
