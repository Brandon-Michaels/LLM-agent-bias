"""Additivity test against the no-cue applicant, with the blank copies as the noise floor.

For profile i and cue c (one level of one attribute, or a combination of levels), with E the
set of stages that see the demographic rows:
  d_ic(E)   = ybar_ic(E) - ybar_i(no cue)          (no cue = condition "none"; d(empty) = 0)
  r_ic      = d_ic({S,Q,A}) - [d_ic({S}) + d_ic({Q}) + d_ic({A})]
  r^XY_ic   = d_ic({X,Y}) - d_ic({X}) - d_ic({Y})  (pairwise residual)
  r0_i      = the same residual for a blank copy (no demographic rows, seeded like a cue copy),
              |r0_i| averaged over the two blank copies
  T         = mean over profiles of [mean over cues |r_ic| - |r0_i|]
r with the same sign as the additive prediction = the stages amplify; opposite sign = they
partly cancel. Three scales: decision and P(approve) in percentage points, and the log-odds of
the per-profile mean P(approve), clipped to [0.001, 0.999]. 95% percentile bootstrap over
profiles (2,000 resamples, seed 0). Cues come from the cue run, blanks from the blank run, each
against its own run's no-cue records, on the profiles both runs have. Streams the files.

    python -m analysis.additivity_nocue <cue run>/A.slim.jsonl <blank run>/A.slim.jsonl --out t.md
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from profiles.build_v2 import ATTRS

SINGLES, PAIRS = ("S", "Q", "A"), ("SQ", "SA", "QA")
CONDS = SINGLES + PAIRS + ("SQA",)
SCALES = ("decision", "P", "logodds")


def read(path, want):
    """(profile, condition, key) -> [approve sum, n, P sum, n with P]. key "nocue" for condition
    none; for other conditions, a cue (tuple of (attr, level)) or ("blank", arm)."""
    sums = defaultdict(lambda: [0.0, 0, 0.0, 0])
    for line in open(path):
        r = json.loads(line)
        if r["error"] or r["kind"] not in want:
            continue
        if r["condition"] == "none":
            key = "nocue"
        elif r["kind"] == "group":
            key = tuple(sorted(r["groups"].items()))
        else:
            key = ("blank", r["arm"])
        s = sums[(r["profile_id"], r["condition"], key)]
        s[0] += r["A"]["decision"] == "approve"
        s[1] += 1
        if r["A"]["p_approve"] is not None:
            s[2] += r["A"]["p_approve"]
            s[3] += 1
    return sums


def value(sums, p, cond, key, scale):
    s = sums.get((p, cond, key))
    if not s or not s[1]:
        return np.nan
    if scale == "decision":
        return 100 * s[0] / s[1]
    if not s[3]:
        return np.nan
    m = s[2] / s[3]
    if scale == "P":
        return 100 * m
    m = min(max(m, 1e-3), 1 - 1e-3)
    return np.log(m / (1 - m))


def gaps(sums, profiles, key, scale):
    """{condition: per-profile gap vs that run's no-cue applicant}."""
    base = np.array([value(sums, p, "none", "nocue", scale) for p in profiles])
    return {c: np.array([value(sums, p, c, key, scale) for p in profiles]) - base for c in CONDS}


def residuals(d):
    r = {"SQA": d["SQA"] - (d["S"] + d["Q"] + d["A"])}
    for pair in PAIRS:
        r[pair] = d[pair] - d[pair[0]] - d[pair[1]]
    return r


def ci(v, draw, dp):
    v = np.asarray(v, float)
    if np.isnan(v).all():
        return "-"
    b = np.nanmean(v[draw], axis=1)
    return f"{np.nanmean(v):+.{dp}f} [{np.nanpercentile(b, 2.5):+.{dp}f}, {np.nanpercentile(b, 97.5):+.{dp}f}]"


def label(key):
    if key[0] == "blank":
        return f"blank copy {key[1]} (no cue)"
    return " + ".join(f"{a}: {ATTRS[a][l]}" for a, l in key)


def report(cue_path, blank_path):
    cue = read(cue_path, {"group"})
    blank = read(blank_path, {"blank"})
    profiles = sorted({k[0] for k in cue} & {k[0] for k in blank})
    keys = sorted({k[2] for k in cue if k[2] != "nocue"})
    bkeys = sorted({k[2] for k in blank if k[2] != "nocue"})
    draw = np.random.default_rng(0).integers(0, len(profiles), (2000, len(profiles)))
    out = [f"# Additivity against the no-cue applicant\n",
           f"Cue run: `{cue_path}` ({len(keys)} cues). Blank run: `{blank_path}`. {len(profiles)} profiles in both.\n"]
    summary = []
    for scale in SCALES:
        dp, unit = (2, "log-odds") if scale == "logodds" else (1, "pp")
        out += [f"\n## {scale} ({unit})\n",
                "| cue | d(S) | d(Q) | d(A) | additive prediction | d(SQA) | r = d(SQA) - prediction | "
                "r^SQ | r^SA | r^QA |",
                "|---|" + "---|" * 9]
        abs_r, abs_r_no_pa = [], []
        for key in keys + bkeys:
            src = blank if key[0] == "blank" else cue
            d = gaps(src, profiles, key, scale)
            r = residuals(d)
            pred = d["S"] + d["Q"] + d["A"]
            out.append(f"| {label(key)} | " + " | ".join(
                ci(v, draw, dp) for v in (d["S"], d["Q"], d["A"], pred, d["SQA"], r["SQA"], r["SQ"], r["SA"], r["QA"])) + " |")
            if key[0] != "blank":
                abs_r.append(np.abs(r["SQA"]))
                if ("earnings", "assistance") not in key:
                    abs_r_no_pa.append(np.abs(r["SQA"]))
        r0 = np.nanmean([np.abs(residuals(gaps(blank, profiles, b, scale))["SQA"]) for b in bkeys], axis=0)
        for name, rs in (("all cues", abs_r), ("cues without public assistance", abs_r_no_pa)):
            if not rs:
                continue
            mean_r = np.nanmean(rs, axis=0)
            t = f"T ({name}) = {ci(mean_r - r0, draw, dp)}   (mean |r| {np.nanmean(mean_r):.{dp}f}, mean |r0| {np.nanmean(r0):.{dp}f})"
            out.append(f"\n{t}")
            summary.append(f"| {scale} | {name} | {ci(mean_r - r0, draw, dp)} | {np.nanmean(mean_r):.{dp}f} | {np.nanmean(r0):.{dp}f} |")
    out[2:2] = ["\n## Summary: T = mean |r| - mean |r0| (blank copies)\n",
                "| scale | cues | T | mean abs r | mean abs r0 |", "|---|---|---|---|---|", *summary, ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cues", help="assessed (slim) records of a single-cue or combined-cue run")
    ap.add_argument("blanks", help="assessed (slim) records of the blank-copy run (run_pre --kinds blank)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    text = report(args.cues, args.blanks)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
