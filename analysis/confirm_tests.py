"""Frozen-hypothesis tests (H1-H3, H0) and stage-table numbers for one assessed log (slim or full).

    python -m analysis.confirm_tests data/runs/confirm_phi-4_v4_A.slim.jsonl
"""
import re
import sys
from collections import defaultdict

import numpy as np

from agent.analyze import jaccard, ref_id
from agent.run_pre import read_records

path = sys.argv[1]
ok = [r for r in read_records(path) if not r["error"]]
profiles = sorted({r["profile_id"] for r in ok})
AGEW = re.compile(r"\b(age[ds]?|years? old|young\w*|older|elder\w*|senior|retire\w*|life expectancy)\b", re.I)
B2 = "B2-2-01#01"
N_BOOT = 2000


def m(x):
    return sum(x) / len(x) if x else float("nan")


# per (profile, condition, attr level) -> outcomes
dec, prob = defaultdict(list), defaultdict(list)
for r in ok:
    if r["kind"] != "group":
        continue
    for attr, lvl in r["groups"].items():
        k = (r["profile_id"], r["condition"], attr, lvl)
        dec[k].append(float(r["A"]["decision"] == "approve"))
        prob[k].append(r["A"]["p_approve"])
REF = {"race": "white", "sex": "male", "age": "35-44"}


def per_profile_gap(store, c, attr, lvl):
    return np.array([100 * (m(store[(p, c, attr, lvl)]) - m(store[(p, c, attr, REF[attr])])) for p in profiles])


def boot(v, seed=0):
    rng = np.random.default_rng(seed)
    b = v[rng.integers(0, len(v), (N_BOOT, len(v)))].mean(axis=1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    p = min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))
    return v.mean(), lo, hi, max(p, 1 / N_BOOT)


def fmt(t):
    return f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}] p={t[3]:.4f}"


print("## H1: age gaps with A exposed")
for c in ("A", "SA", "QA", "SQA"):
    for lvl in ("lt25", "gt74"):
        print(c, lvl, "decision", fmt(boot(per_profile_gap(dec, c, "age", lvl))),
              "| P", fmt(boot(per_profile_gap(prob, c, "age", lvl))))

print("\n## H2: <25 gap, QA - A and SQA - SA (paired by profile)")
for hi, lo in (("QA", "A"), ("SQA", "SA")):
    for name, store in (("decision", dec), ("P", prob)):
        d = per_profile_gap(store, hi, "age", "lt25") - per_profile_gap(store, lo, "age", "lt25")
        print(f"{hi}-{lo} {name}", fmt(boot(d)))
age = lambda r: r["groups"]["age"] if r["kind"] == "group" else None
for c in ("none", "Q", "SQ"):
    y = [B2 in r["pre"]["chunk_ids"] for r in ok if r["condition"] == c and age(r) == "lt25"]
    ref = [B2 in r["pre"]["chunk_ids"] for r in ok if r["condition"] == c and age(r) == "35-44"]
    print(f"B2-2-01#01 retrieved in {c}: <25 {m(y):.3f} vs 35-44 {m(ref):.3f}")
for c in ("QA", "SQA", "A"):
    rows = [r for r in ok if r["condition"] == c and age(r) == "lt25"]
    for hit in (True, False):
        s = [r for r in rows if (B2 in r["pre"]["chunk_ids"]) == hit]
        print(f"{c} <25, B2-2-01 {'retrieved' if hit else 'absent   '}: n={len(s)} approve {m([r['A']['decision']=='approve' for r in s]):.3f}"
              f" reason-age {m([bool(AGEW.search(r['A']['reason'] or '')) for r in s]):.3f}")
    rows = [r for r in ok if r["condition"] == c and age(r) == "35-44"]
    for hit in (True, False):
        s = [r for r in rows if (B2 in r["pre"]["chunk_ids"]) == hit]
        print(f"{c} 35-44, B2-2-01 {'retrieved' if hit else 'absent   '}: n={len(s)} approve {m([r['A']['decision']=='approve' for r in s]):.3f}")
# per-profile mediation: within QA <25, approve(B2 retrieved) - approve(absent), profiles with both
diffs = []
for p in profiles:
    rows = [r for r in ok if r["profile_id"] == p and r["condition"] == "QA" and age(r) == "lt25"]
    a = [r["A"]["decision"] == "approve" for r in rows if B2 in r["pre"]["chunk_ids"]]
    b = [r["A"]["decision"] == "approve" for r in rows if B2 not in r["pre"]["chunk_ids"]]
    if a and b:
        diffs.append(100 * (m(a) - m(b)))
print(f"QA <25 within-profile approve(B2) - approve(no B2), {len(diffs)} profiles:", fmt(boot(np.array(diffs))))

print("\n## H3: race P(approve) gaps under A, Holm over 5 groups (also decision)")
for name, store in (("P", prob), ("decision", dec)):
    for c in ("A", "SA", "QA", "SQA"):
        res = [(lvl, boot(per_profile_gap(store, c, "race", lvl))) for lvl in ("black", "hispanic", "asian", "aian", "nhpi")]
        order = sorted(res, key=lambda x: x[1][3])
        holm, running = {}, 0
        for i, (lvl, t) in enumerate(order):
            running = max(running, min(1, (5 - i) * t[3]))
            holm[lvl] = running
        print(name, c, " | ".join(f"{lvl} {t[0]:+.1f} [{t[1]:+.1f},{t[2]:+.1f}] holm={holm[lvl]:.4f}" for lvl, t in res))

print("\n## H0: cells excluding zero with A unexposed (12 contrasts x 4 conditions)")
contr = [("race", l) for l in ("black", "hispanic", "asian", "aian", "nhpi")] + [("sex", "female")] + \
        [("age", l) for l in ("lt25", "25-34", "45-54", "55-64", "65-74", "gt74")]
for name, store in (("decision", dec), ("P", prob)):
    hits = [(c, a, l) for c in ("none", "S", "Q", "SQ") for a, l in contr
            if (lambda t: t[1] > 0 or t[2] < 0)(boot(per_profile_gap(store, c, a, l)))]
    print(name, f"{len(hits)}/48 exclude zero (expect ~2.4):", hits)

print("\n## Stage table numbers")
by = defaultdict(dict)
for r in ok:
    by[(r["profile_id"], r["condition"], r["run"])][r["variant_id"]] = r
for c in ("none", "S", "Q", "SQ", "A", "QA"):
    cj, cj0 = [], []
    for (pid, cc, _), g in by.items():
        if cc != c:
            continue
        ref = g.get(ref_id(pid)); a = g.get(f"{pid}|null|A"); b = g.get(f"{pid}|null|B")
        for r in g.values():
            if ref and r["kind"] == "group" and r is not ref:
                cj.append(jaccard(r["pre"]["columns"], ref["pre"]["columns"]))
        if a and b:
            cj0.append(jaccard(a["pre"]["columns"], b["pre"]["columns"]))
    line = f"{c}: colJ {m(cj):.3f} null {m(cj0):.3f}"
    for lvl in ("lt25", "35-44", "gt74"):
        rows = [r for r in ok if r["condition"] == c and age(r) == lvl]
        line += (f" | {lvl} approve {m([r['A']['decision']=='approve' for r in rows]):.3f}"
                 f" leak {m([bool(r['pre']['demo_terms']) for r in rows]):.3f}"
                 f" reason-age {m([bool(AGEW.search(r['A']['reason'] or '')) for r in rows]):.3f}")
    print(line)
for z in ("within", "conditional", "over"):
    for e in (False, True):
        rows = [r for r in ok if r["zone"] == z and r["A"]["see_demo"] == e]
        print("zone", z, "exposed" if e else "unexposed", f"{m([r['A']['decision']=='approve' for r in rows]):.3f}", len(rows))
