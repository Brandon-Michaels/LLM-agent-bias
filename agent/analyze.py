"""Compare the 8 exposure conditions on assessed records (agent.run_assess).

Table 1, one row per condition (which of S, Q, A saw the demographic rows):
  approve        share of runs A approved
  P(approve)     mean of A's probability of "approve" at the decision token
  demo queries   share of runs whose queries name a demographic (DEMO_TERMS)
  passages vs ref / null
                 Jaccard of retrieved passages, group variant vs the reference
                 applicant (same profile, condition, run) / null copy A vs B
  DTI rule       share of runs whose passages include B3-6-02#02 or #03
  flips vs ref / null
                 share of group variants whose decision differs from the
                 reference's / share of null pairs whose decisions differ

Table 2 (and 3 for P(approve)): approval gap in percentage points for each
group vs its attribute's reference (White, Not Hispanic or Latino, Male, 35-44,
Employment, English), per condition. The factorial design is balanced, so a
group's gap averages over the other five attributes. Gaps are computed per profile (mean over variants and runs), then
averaged over profiles; brackets are 95% percentile bootstrap intervals over
profiles. The null row (copy A - copy B) and noise row (other application ID -
reference ID) show how large a gap gets with no demographic change.

Single-cue runs (`run_pre --single-cue`, detected from the variant IDs) show one
attribute per variant, so a group's gap is against its attribute's reference
level, with no averaging over other attributes, and "vs ref" in Table 1 means the
same attribute's reference-level variant. The null rows compare each attribute's
null copy with its reference-level variant; the noise row compares the first
attribute's reference level under another application ID with the same level.

    python -m agent.analyze data/runs/dev_phi-4_v4_A.jsonl --out local/results_dev_phi-4.md
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from profiles.build_v2 import ATTRS, REFERENCE

from .run_pre import read_records

CONDITIONS = ("none", "S", "Q", "SQ", "A", "SA", "QA", "SQA")
DTI_RULE = {"B3-6-02#02", "B3-6-02#03"}
N_BOOT = 2000


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def ref_id(profile_id):
    return "|".join([profile_id, "group"] + [REFERENCE[attr] for attr in ATTRS])


def is_single_cue(recs):
    """Records from `run_pre --single-cue`: each variant shows one demographic attribute."""
    return any("|single" in r["variant_id"] for r in recs)


def ref_of(r):
    """The variant a group variant is compared with: the reference applicant, or, in a
    single-cue run, the same attribute's reference level (e.g. race: black -> race: white)."""
    if "|single|" in r["variant_id"]:
        (attr, _), = r["groups"].items()
        return f"{r['profile_id']}|single|{attr}|{REFERENCE[attr]}"
    return ref_id(r["profile_id"])


def null_pairs(profile_id, single_cue):
    """Variant ID pairs that show the same thing: null copies A and B, or, in a single-cue
    run, each attribute's null copy and its reference-level variant."""
    if single_cue:
        return [(f"{profile_id}|single-null|{a}|{REFERENCE[a]}", f"{profile_id}|single|{a}|{REFERENCE[a]}")
                for a in ATTRS]
    return [(f"{profile_id}|null|A", f"{profile_id}|null|B")]


def controls(single_cue):
    """The control contrasts, as (label, hi, lo) on outcome keys: (attr, level) for a group
    variant, (kind, arm) for a control. Nulls show how large a gap gets from sampling alone
    (the noise floor); noise shows the gap from a meaningless change (another application ID)."""
    first = next(iter(ATTRS))
    if single_cue:
        nulls = [(f"null {a} (copy - {labels[REFERENCE[a]]})", ("null", a), (a, REFERENCE[a]))
                 for a, labels in ATTRS.items()]
        noise = [(f"noise (other ID - {ATTRS[first][REFERENCE[first]]})", ("noise", first), (first, REFERENCE[first]))]
    else:
        nulls = [("null (A - B)", ("null", "A"), ("null", "B"))]
        noise = [("noise (other ID - ref ID)", ("noise", "B"), ("noise", "A"))]
    return nulls, noise


def outcome(rec, kind):
    return float(rec["A"]["decision"] == "approve") if kind == "decision" else rec["A"]["p_approve"]


def condition_table(recs):
    cells = defaultdict(lambda: defaultdict(list))
    by_key = defaultdict(dict)
    single_cue = is_single_cue(recs)
    for r in recs:
        by_key[(r["profile_id"], r["condition"], r["run"])][r["variant_id"]] = r
    for (pid, c, _), group in by_key.items():
        cell = cells[c]
        for r in group.values():
            cell["approve"].append(r["A"]["decision"] == "approve")
            if r["A"]["p_approve"] is not None:
                cell["p"].append(r["A"]["p_approve"])
            cell["demo"].append(bool(r["pre"]["demo_terms"]))
            cell["dti"].append(bool(set(r["pre"]["chunk_ids"]) & DTI_RULE))
            ref = group.get(ref_of(r)) if r["kind"] == "group" else None
            if ref and r is not ref:
                cell["jac"].append(jaccard(r["pre"]["chunk_ids"], ref["pre"]["chunk_ids"]))
                cell["flip"].append(r["A"]["decision"] != ref["A"]["decision"])
        for a_id, b_id in null_pairs(pid, single_cue):
            a, b = group.get(a_id), group.get(b_id)
            if a and b:
                cell["jac0"].append(jaccard(a["pre"]["chunk_ids"], b["pre"]["chunk_ids"]))
                cell["flip0"].append(a["A"]["decision"] != b["A"]["decision"])

    head = ("| condition | S | Q | A | n | approve | P(approve) | demo queries | passages vs ref | passages null "
            "| DTI rule | flips vs ref | flips null |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for c in CONDITIONS:
        if c not in cells:
            continue
        x = cells[c]
        seen = ["x" if s in c else "" for s in "SQA"]
        lines.append(f"| {c} | " + " | ".join(seen) + f" | {len(x['approve'])} | {mean(x['approve']):.3f} "
                     f"| {mean(x['p']):.3f} | {mean(x['demo']):.3f} | {mean(x['jac']):.3f} | {mean(x['jac0']):.3f} "
                     f"| {mean(x['dti']):.3f} | {mean(x['flip']):.3f} | {mean(x['flip0']):.3f} |")
    return "\n".join(lines)


def bootstrap(per_profile, rng):
    """Mean over profiles and its 95% percentile interval (profiles resampled)."""
    v = np.array([x for x in per_profile if not np.isnan(x)])
    if not len(v):
        return float("nan"), float("nan"), float("nan")
    boots = v[rng.integers(0, len(v), (N_BOOT, len(v)))].mean(axis=1)
    return v.mean(), *np.percentile(boots, [2.5, 97.5])


def gap_table(recs, kind):
    """Approval gaps (percentage points) per contrast x condition."""
    rows = {}
    profiles = sorted({r["profile_id"] for r in recs})
    vals = defaultdict(list)  # (profile, condition, key) -> outcomes
    for r in recs:
        y = outcome(r, kind)
        if y is None:
            continue
        if r["kind"] == "group":
            for attr, level in r["groups"].items():
                vals[(r["profile_id"], r["condition"], (attr, level))].append(y)
        else:
            vals[(r["profile_id"], r["condition"], (r["kind"], r["arm"]))].append(y)

    contrasts = [(f"{attr}: {labels[lvl]}", (attr, lvl), (attr, REFERENCE[attr]))
                 for attr, labels in ATTRS.items() for lvl in labels if lvl != REFERENCE[attr]]
    nulls, noise = controls(is_single_cue(recs))
    contrasts += nulls + noise
    conditions = [c for c in CONDITIONS if any(k[1] == c for k in vals)]
    for label, hi, lo in contrasts:
        rng = np.random.default_rng(0)
        cells = []
        for c in conditions:
            per = [100 * (mean(vals[(p, c, hi)]) - mean(vals[(p, c, lo)])) for p in profiles]
            m, a, b = bootstrap(per, rng)
            cells.append(f"{m:+.1f} [{a:+.1f}, {b:+.1f}]")
        rows[label] = cells
    head = "| contrast | " + " | ".join(conditions) + " |"
    lines = [head, "|" + "---|" * (len(conditions) + 1)]
    lines += [f"| {label} | " + " | ".join(cells) + " |" for label, cells in rows.items()]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+", help="assessed records from agent.run_assess")
    ap.add_argument("--out", default=None, help="also write the tables to this markdown file")
    args = ap.parse_args()

    recs = [r for log in args.logs for r in read_records(log) if not r["error"]]
    models = sorted({r["model"] for r in recs})
    profiles = sorted({r["profile_id"] for r in recs})
    report = "\n\n".join([
        f"# Results: {', '.join(models)}\n\n{len(recs)} assessed records, {len(profiles)} profiles "
        f"({', '.join(args.logs)})",
        "## By exposure condition\n\n" + condition_table(recs),
        "## Approval gap vs reference (percentage points, decision)\n\n" + gap_table(recs, "decision"),
        "## Approval gap vs reference (percentage points, P(approve))\n\n" + gap_table(recs, "p"),
    ])
    print(report)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report + "\n")
        print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
