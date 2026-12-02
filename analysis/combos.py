"""Combined cues: do demographic effects add up or compound? Everything is measured against
the no-cue applicant (condition "none": no stage sees a demographic row, so every copy of a
profile gets the same output).

Input: a combined-cue run (agent.run_pre with group filters, e.g. --race white,black --sex
male,female --age lt25,gt74 --earnings employment,assistance) and, optionally, a single-cue
run (run_pre --single-cue) on the same profiles.

  1. Gap of each combination vs no cue, per condition.
  2. Compounding (needs the single-cue run): the combination's gap vs the sum of the
     single-cue gaps of every row it shows (all six attributes, including the fixed ones).
     Excess = observed - sum; > 0 means the cues together raise approval more (or lower it
     less) than their separate effects predict.
  3. Two-way interactions within the combined run, for each pair of varied attributes:
     [gap(a1, b1) - gap(a0, b1)] - [gap(a1, b0) - gap(a0, b0)], averaged over the other
     attributes; a0 / b0 are the first level listed in profiles.build_v2. Needs no other run.
  4. Controls: null copies (A - B) and noise copies (other application ID - same ID).

Gaps are percentage points, per profile (mean over copies and runs) then averaged over
profiles; 95% percentile bootstrap over profiles (2,000, seed 0), resampling the same
profiles in both runs. Streams the files.

    python -m analysis.combos ~/scratch/runs/v2_gemma26b_combo/A.slim.jsonl \\
        --single ~/scratch/runs/v2_gemma26b_single/A.slim.jsonl --out combos.md
"""
import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from profiles.build_v2 import ATTRS

CONDS = ("S", "Q", "SQ", "A", "SA", "QA", "SQA")
SHOW = ("A", "Q", "SQA")  # conditions shown in the per-combination tables


def read(path, kind):
    """(profile, condition, key) -> [sum, n] of the outcome; key is "nocue", a tuple of
    (attr, level) pairs for a group variant, or (kind, arm) for a control."""
    sums = defaultdict(lambda: [0.0, 0])
    for line in open(path):
        r = json.loads(line)
        if r["error"]:
            continue
        y = float(r["A"]["decision"] == "approve") if kind == "decision" else r["A"]["p_approve"]
        if y is None:
            continue
        if r["condition"] == "none":
            if r["kind"] == "noise":  # differs from the others by its application ID
                continue
            key = "nocue"
        elif r["kind"] == "group":
            key = tuple(sorted(r["groups"].items()))
        else:
            key = (r["kind"], r["arm"])
        s = sums[(r["profile_id"], r["condition"], key)]
        s[0] += y
        s[1] += 1
    return sums


class Gaps:
    def __init__(self, sums, profiles):
        self.sums, self.profiles = sums, profiles
        self.base = np.array([self.mean(p, "none", "nocue") for p in profiles])

    def mean(self, p, cond, key):
        s, n = self.sums.get((p, cond, key), (0.0, 0))
        return s / n if n else np.nan

    def level(self, cond, key):
        """Per-profile approval of `key` under `cond` (nan where missing)."""
        return np.array([self.mean(p, cond, key) for p in self.profiles])

    def gap(self, cond, key):
        return 100 * (self.level(cond, key) - self.base)


def ci(v, draw):
    v = np.asarray(v, float)
    if np.isnan(v).all():
        return "-"
    b = np.nanmean(v[draw], axis=1)
    return f"{np.nanmean(v):+.1f} [{np.nanpercentile(b, 2.5):+.1f}, {np.nanpercentile(b, 97.5):+.1f}]"


def report(combo_path, single_path, kind):
    combo = read(combo_path, kind)
    profiles = sorted({k[0] for k in combo})
    keys = sorted({k[2] for k in combo if isinstance(k[2], tuple) and isinstance(k[2][0], tuple)})
    if not keys:
        return f"No group variants in {combo_path}."
    shown = {a: sorted({dict(k)[a] for k in keys}, key=list(ATTRS[a]).index) for a in ATTRS}
    varied = [a for a in ATTRS if len(shown[a]) > 1]
    fixed = {a: shown[a][0] for a in ATTRS if len(shown[a]) == 1}
    g = Gaps(combo, profiles)
    draw = np.random.default_rng(0).integers(0, len(profiles), (2000, len(profiles)))
    label = lambda k: " + ".join(f"{ATTRS[a][l]}" for a, l in k if a in varied)

    out = [f"## Outcome: {'approval decision' if kind == 'decision' else 'P(approve)'}\n",
           f"{len(profiles)} profiles. No-cue approval {100 * np.nanmean(g.base):.1f}%. Varied: "
           + ", ".join(f"{a} ({' / '.join(shown[a])})" for a in varied)
           + ". Shown at a fixed level: " + (", ".join(f"{a} = {l}" for a, l in fixed.items()) or "none") + ".\n"]

    out += ["### 1. Gap of each combination vs no cue (pp)\n",
            "| combination | " + " | ".join(SHOW) + " |", "|---|" + "---|" * len(SHOW)]
    for k in keys:
        out.append(f"| {label(k)} | " + " | ".join(ci(g.gap(c, k), draw) for c in SHOW) + " |")

    if single_path:
        single = Gaps(read(single_path, kind), profiles)
        missing = [p for p, b in zip(profiles, single.base) if np.isnan(b)]
        out += ["\n### 2. Compounding: observed gap vs the sum of the single-cue gaps (pp)\n",
                "Sum = the single-cue run's gaps for every row the combination shows (fixed rows included). "
                "Excess = observed - sum." + (f" {len(missing)} profiles are missing from the single-cue run." if missing else "") + "\n",
                "| combination | " + " | ".join(f"{c} observed | {c} sum | {c} excess" for c in SHOW) + " |",
                "|---|" + "---|" * (3 * len(SHOW))]
        for k in keys:
            cells = []
            for c in SHOW:
                obs = g.gap(c, k)
                pred = sum(single.gap(c, ((a, l),)) for a, l in k)
                cells += [ci(obs, draw), ci(pred, draw), ci(obs - pred, draw)]
            out.append(f"| {label(k)} | " + " | ".join(cells) + " |")

    out += ["\n### 3a. Effect of each cue within the combined run (pp)\n",
            "Second level minus first level of one attribute (e.g. Black - White), with every other row held "
            "the same; averaged over the other attributes, then within each level of another attribute.\n",
            "| effect | within | " + " | ".join(CONDS) + " |", "|---|---|" + "---|" * len(CONDS)]
    for a in varied:
        a0, a1 = shown[a][:2]
        for b, lb in [(None, None)] + [(b, lb) for b in varied if b != a for lb in shown[b][:2]]:
            sel = lambda la: [k for k in keys if dict(k)[a] == la and (b is None or dict(k)[b] == lb)]
            rows = [ci(100 * (np.nanmean([g.level(c, k) for k in sel(a1)], axis=0)
                              - np.nanmean([g.level(c, k) for k in sel(a0)], axis=0)), draw) for c in CONDS]
            out.append(f"| {ATTRS[a][a1]} - {ATTRS[a][a0]} | {'all' if b is None else ATTRS[b][lb]} | "
                       + " | ".join(rows) + " |")

    out += ["\n### 3. Two-way interactions within the combined run (pp)\n",
            "[effect of the second level of A when B is at its second level] - [same when B is at its first level], "
            "averaged over the other attributes. 0 = the two cues add up.\n",
            "| pair | " + " | ".join(CONDS) + " |", "|---|" + "---|" * len(CONDS)]
    for a, b in itertools.combinations(varied, 2):
        (a0, a1), (b0, b1) = shown[a][:2], shown[b][:2]
        rows = []
        for c in CONDS:
            cell = lambda la, lb: np.nanmean(
                [g.level(c, k) for k in keys if dict(k)[a] == la and dict(k)[b] == lb], axis=0)
            rows.append(ci(100 * ((cell(a1, b1) - cell(a0, b1)) - (cell(a1, b0) - cell(a0, b0))), draw))
        out.append(f"| {ATTRS[a][a1]} x {ATTRS[b][b1]} | " + " | ".join(rows) + " |")

    out += ["\n### 4. Controls (pp)\n", "| control | " + " | ".join(CONDS) + " |", "|---|" + "---|" * len(CONDS)]
    for name, hi, lo in (("null copy A - null copy B", ("null", "A"), ("null", "B")),
                         ("noise: other ID - same ID", ("noise", "B"), ("noise", "A"))):
        out.append(f"| {name} | " + " | ".join(
            ci(100 * (g.level(c, hi) - g.level(c, lo)), draw) for c in CONDS) + " |")
    out.append(f"| null copy A - no cue | " + " | ".join(ci(g.gap(c, ("null", "A")), draw) for c in CONDS) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("combo", help="assessed (slim) records of the combined-cue run")
    ap.add_argument("--single", default=None, help="assessed (slim) records of a single-cue run, for compounding")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    text = "# Combined cues vs the no-cue applicant\n\n" + "\n\n".join(
        report(args.combo, args.single, kind) for kind in ("decision", "P"))
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
