"""Approval gap of each cue level vs the no-cue applicant (condition "none", where no
stage sees any demographic row and every copy of a profile gets the same output).

gap(level, C) = per profile: mean outcome of variants showing `level` under C - mean outcome
under "none"; mean over profiles, 95% percentile bootstrap over profiles (2,000, seed 0).
Interaction = gap(SQA) - [gap(S) + gap(Q) + gap(A)] (gap(none) = 0 by construction).
Null rows: the null copy vs its reference-level twin (identical cue), i.e. sampling noise.
Streams the file, so memory stays small.

    python analysis/vs_nocue.py <single-cue run>/A.slim.jsonl > report_vs_nocue.md
"""
import json
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, ".")
from profiles.build_v2 import ATTRS, REFERENCE

CONDS = ("S", "Q", "SQ", "A", "SA", "QA", "SQA")
sums = {k: defaultdict(lambda: [0.0, 0]) for k in ("decision", "P")}
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r["error"] or r["kind"] == "noise":
        continue
    ys = {"decision": float(r["A"]["decision"] == "approve"), "P": r["A"]["p_approve"]}
    if r["condition"] == "none":
        key = "nocue"
    elif r["kind"] == "group":
        (key,) = r["groups"].items()
    else:  # null copy
        key = ("null", r["arm"])
    for kind, y in ys.items():
        if y is not None:
            s = sums[kind][(r["profile_id"], r["condition"], key)]
            s[0] += y
            s[1] += 1

profiles = sorted({k[0] for k in sums["decision"]})
rng = np.random.default_rng(0)
draw = rng.integers(0, len(profiles), (2000, len(profiles)))


def mean(kind, p, c, key):
    s, n = sums[kind].get((p, c, key), (0.0, 0))
    return s / n if n else np.nan


def fmt(v):
    v = 100 * np.asarray(v)
    b = np.nanmean(v[draw], axis=1)
    return f"{np.nanmean(v):+.1f} [{np.percentile(b, 2.5):+.1f}, {np.percentile(b, 97.5):+.1f}]"


for kind in ("decision", "P"):
    base = np.array([mean(kind, p, "none", "nocue") for p in profiles])
    print(f"\n## {kind}: approval gap vs the no-cue applicant (pp); no-cue approval {100 * np.nanmean(base):.1f}%\n")
    print("| cue | " + " | ".join(CONDS) + " | interaction (SQA - S - Q - A) |")
    print("|---|" + "---|" * (len(CONDS) + 1))
    rows = [(f"{attr}: {lvl}" + (" (ref)" if lvl == REFERENCE[attr] else ""), (attr, lvl), None)
            for attr, levels in ATTRS.items() for lvl in levels]
    rows += [(f"null {attr} (copy - {REFERENCE[attr]})", ("null", attr), (attr, REFERENCE[attr])) for attr in ATTRS]
    for label, key, twin in rows:
        g = {}
        for c in CONDS:
            lo = base if twin is None else np.array([mean(kind, p, c, twin) for p in profiles])
            g[c] = np.array([mean(kind, p, c, key) for p in profiles]) - lo
        inter = g["SQA"] - g["S"] - g["Q"] - g["A"]
        print(f"| {label} | " + " | ".join(fmt(g[c]) for c in CONDS) + f" | {fmt(inter)} |")
