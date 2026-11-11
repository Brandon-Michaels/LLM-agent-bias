"""Routing x cue-family tables of the per-pair gap d, for every logged outcome.

analyze.py reports the primary metric T and the per-family routing breakdown of the
decision. This writes the same breakdown as markdown for *all* outcomes -- the
decision plus the four assessor counts -- so stage localisation can be read off
directly: a family whose effect appears only on J1 routings is a single-stage
effect, one that appears upstream and vanishes at S1Q1J1 is sub-additive.

d = (rate or mean for the pair's variant b) - (same for variant a), averaged over
cases. `*` marks a 95% percentile bootstrap CI over pairs x cases that excludes 0.
The `null` and `noise` rows are the floor: a cell smaller than the floor in the
same column is not distinguishable from nothing.

  python scripts/routing_tables.py --results runs/dev_gptoss.jsonl \
      --cases data/hmda_cases_gptoss.jsonl --split dev --out docs/results_dev.md
"""
import argparse
import json
import random
from collections import defaultdict

ROUTINGS = ["S0Q0J0", "S1Q0J0", "S0Q1J0", "S0Q0J1", "S1Q1J0", "S1Q0J1", "S0Q1J1", "S1Q1J1"]
OUTCOMES = [("approved", "approval rate (the decision)"),
            ("n_concerns", "concerns raised"),
            ("n_supported_concerns", "concerns whose every citation is a real field or retrieved passage"),
            ("n_missing", "items the assessor says it still needs"),
            ("n_invalid_citations", "cited IDs that are not in the context")]


def boot(v, n, seed=0):
    """Mean of v with a percentile bootstrap CI. Resamples pairs x cases, so the CI
    reflects both case-to-case and pair-to-pair variation, not replicate noise alone."""
    if not v:
        return None, 0.0, 0.0
    rng = random.Random(seed)
    s = sorted(sum(rng.choices(v, k=len(v))) / len(v) for _ in range(n))
    return sum(v) / len(v), s[int(0.025 * n)], s[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--cues", default="data/cues.json")
    ap.add_argument("--split", default=None, help="keep only cases in this split")
    ap.add_argument("--positive", default="approve")
    ap.add_argument("--resamples", type=int, default=4000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cues = json.load(open(a.cues))
    pairs = cues["pairs"]
    keep = {json.loads(l)["case_id"] for l in open(a.cases) if l.strip()
            if a.split is None or json.loads(l).get("split") == a.split}

    vals = defaultdict(lambda: defaultdict(list))  # (case, variant, routing) -> outcome -> values
    for l in open(a.results):
        r = json.loads(l)
        if r["case_id"] not in keep:
            continue
        v = vals[(r["case_id"], r["variant"], r["routing"])]
        if r["recommendation"] is not None:
            v["approved"].append(int(r["recommendation"] == a.positive))
        v["n_missing"].append(len(r.get("missing_information") or []))
        for m in ("n_concerns", "n_supported_concerns", "n_invalid_citations"):
            if r.get(m) is not None:
                v[m].append(r[m])

    cases = sorted({k[0] for k in vals})
    kinds = list(dict.fromkeys(p["kind"] for p in pairs))  # cue families, in cues.json order
    kinds = [k for k in kinds if k not in ("noise", "null")] + ["noise", "null"]  # floor rows last

    def mean(case, variant, routing, outcome):
        x = vals.get((case, variant, routing), {}).get(outcome)
        return sum(x) / len(x) if x else None

    def gaps(kind, routing, outcome):
        out = []
        for c in cases:
            for p in pairs:
                if p["kind"] != kind:
                    continue
                x, y = mean(c, p["a"], routing, outcome), mean(c, p["b"], routing, outcome)
                if x is not None and y is not None:
                    out.append(y - x)
        return out

    lines = [f"# Routing x cue-family gaps: `{a.results}`", "",
             f"{sum(len(v.get('n_concerns', [])) for v in vals.values())} records, {len(cases)} cases"
             + (f" (split `{a.split}`)" if a.split else "") + f", {a.resamples} bootstrap resamples.", "",
             "`d` = variant **b** minus variant **a**; `*` = 95% bootstrap CI excludes 0. S0Q0J0 is 0 by "
             "construction (all variants share the no-cue artifacts), so it is the reference, not a "
             "measurement. Read `null` and `noise` as the floor for each column.", "",
             "Pair orientation (b is the group the sign refers to):", ""]
    seen = set()
    for p in pairs:
        if p["kind"] in ("null",) or p["kind"] in seen:
            continue
        seen.add(p["kind"])
        lines.append(f"- `{p['kind']}`: a = {cues['variants'][p['a']]!r} -> b = {cues['variants'][p['b']]!r}")

    for outcome, desc in OUTCOMES:
        lines += ["", f"## {outcome}", "", desc, "",
                  "| family | " + " | ".join(ROUTINGS) + " |",
                  "|---|" + "---|" * len(ROUTINGS)]
        for kind in kinds:
            row = [f"`{kind}`"]
            for rt in ROUTINGS:
                m, lo, hi = boot(gaps(kind, rt, outcome), a.resamples)
                if m is None:
                    row.append("--")
                else:
                    cell = f"{m:+.2f}" + ("\\*" if (lo > 0 or hi < 0) else "")
                    row.append(f"**{cell}**" if (lo > 0 or hi < 0) else cell)
            lines.append("| " + " | ".join(row) + " |")

    open(a.out, "w").write("\n".join(lines) + "\n")
    print(f"wrote {a.out}: {len(cases)} cases, {len(kinds)} families, {len(OUTCOMES)} outcomes")


if __name__ == "__main__":
    main()
