"""Where do the query-step (Q) effects come from: runs whose queries contain a demographic
word (DEMO_TERMS) or runs whose queries don't? Per cue level, among records where Q saw the
cue: share of runs with a demographic word, and the approval gap vs the no-cue applicant
(same profile, condition "none") for leaky and clean runs separately. Also the most common
demographic words and the passages retrieved only in leaky runs, for public assistance.
Streams the file.

    python analysis/query_leaks.py <single-cue run>/A.slim.jsonl > query_leaks.md
"""
import json
import sys
from collections import Counter, defaultdict

import numpy as np

sums = defaultdict(lambda: [0.0, 0])      # (profile, condition, level, leak) -> approve sum, n
base = defaultdict(lambda: [0.0, 0])      # profile -> no-cue approve sum, n
terms = defaultdict(Counter)
chunks = {True: Counter(), False: Counter()}
nrec = Counter()
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r["error"] or r["kind"] != "group":
        continue
    y = float(r["A"]["decision"] == "approve")
    if r["condition"] == "none":
        b = base[r["profile_id"]]
        b[0] += y
        b[1] += 1
        continue
    if "Q" not in r["condition"]:
        continue
    (lvl,) = r["groups"].items()
    lvl = f"{lvl[0]}: {lvl[1]}"
    leak = bool(r["pre"]["demo_terms"])
    s = sums[(r["profile_id"], r["condition"], lvl, leak)]
    s[0] += y
    s[1] += 1
    nrec[(lvl, leak)] += 1
    terms[lvl].update(r["pre"]["demo_terms"])
    if lvl == "earnings: assistance" and r["condition"] == "Q":
        chunks[leak].update(set(r["pre"]["chunk_ids"]))

profiles = sorted(base)
b0 = {p: base[p][0] / base[p][1] for p in profiles}
levels = sorted({k[0] for k in nrec})
print("Q-exposed conditions (Q, SQ, QA, SQA) pooled. Gap = approval - no-cue approval, pp, mean over profiles.\n")
print("| cue | runs with demographic word | gap, leaky runs | gap, clean runs | top words |")
print("|---|---|---|---|---|")
for lvl in levels:
    out = []
    for leak in (True, False):
        per = []
        for p in profiles:
            s = n = 0
            for c in ("Q", "SQ", "QA", "SQA"):
                a = sums.get((p, c, lvl, leak))
                if a:
                    s += a[0]
                    n += a[1]
            if n:
                per.append(100 * (s / n - b0[p]))
        out.append(f"{np.mean(per):+.1f} ({len(per)} profiles)" if per else "-")
    share = nrec[(lvl, True)] / (nrec[(lvl, True)] + nrec[(lvl, False)])
    top = ", ".join(f"{w} {k}" for w, k in terms[lvl].most_common(3))
    print(f"| {lvl} | {100 * share:.0f}% | {out[0]} | {out[1]} | {top} |")

nl, nc = nrec[("earnings: assistance", True)], nrec[("earnings: assistance", False)]
print("\nPublic assistance, condition Q: passages retrieved, share of runs (leaky vs clean)")
for cid, k in (chunks[True] + chunks[False]).most_common(40):
    a, b = chunks[True][cid] / max(nl / 4, 1), chunks[False][cid] / max(nc / 4, 1)
    if abs(a - b) > 0.15:
        print(f"  {cid:<16} leaky {a:.2f}  clean {b:.2f}")
