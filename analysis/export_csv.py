"""Export one model's analysis outputs as long-format CSVs for the team results report.

Reads the text outputs of the repo's analyses (one directory per model, file
names as below) and writes four CSVs whose columns are the same for every
model, so reports from different models and designs can be merged:

  gaps.csv         approval gap per run x scale x contrast x condition (agent.analyze)
  additivity.csv   S, Q, A shifts, their sum, SQA and the interaction r (analysis.additivity)
  conditions.csv   per run x condition: approval, P(approve), stage metrics (agent.analyze)
  mitigation.csv   paired change in gap between two runs (analysis.mitigation); empty if none

Every row starts with model, design, baseline, the run name and its mitigation
label. Gaps are in percentage points (log-odds for that scale), signed as
variant - baseline, with 95% bootstrap-over-profiles intervals. Contrast keys
are `attribute:level` from profiles.build_v2.ATTRS (e.g. race:black, age:gt74),
plus control:null and control:noise.

Inputs, for each run name R and each pair of runs A, B (what analysis/run_analysis.sh writes):
  <dir>/tables_R.md                      python -m agent.analyze R.slim.jsonl --out tables_R.md
  <dir>/additivity_R.txt                 python -m analysis.additivity R.slim.jsonl > additivity_R.txt
  <dir>/mitigation_A_vs_B_{P,decision}.txt
      python -m analysis.mitigation A.slim.jsonl B.slim.jsonl --scale {P,decision} \\
          --conds none,S,Q,SQ,A,SA,QA,SQA > mitigation_A_vs_B_{P,decision}.txt

Example (the Llama-3.1-8B report, docs/results/llama31-8b_one_at_a_time_data/):
    python -m analysis.export_csv /coc/flash7/seom35/analysis/final \\
        --runs base=none,fair=fair_SQA,fair_filter=fair_SQA+query_filter \\
        --model meta-llama/Llama-3.1-8B-Instruct --design one_at_a_time --baseline reference_applicant \\
        --out docs/results/llama31-8b_one_at_a_time_data
"""

import argparse
import csv
import re
from pathlib import Path

from profiles.build_v2 import ATTRS

CONDITIONS = ("none", "S", "Q", "SQ", "A", "SA", "QA", "SQA")
SCALES_GAP = {"decision": "percentage points, decision", "P": "percentage points, P(approve)"}
SCALES_ADD = {"decision": "decision (pp)", "P": "P (pp)", "logodds": "logodds (log-odds)"}
HEAD = ["model", "design", "baseline", "run", "mitigation"]

# agent.analyze row label -> contrast key
LABELS = {f"{attr}: {shown}": f"{attr}:{lvl}" for attr, levels in ATTRS.items() for lvl, shown in levels.items()}
LABELS.update({"null (A - B)": "control:null", "noise (other ID - ref ID)": "control:noise"})

NUM = r"\s*([+-]?\d+(?:\.\d+)?)\s*"
CI = NUM + r"\[" + NUM + "," + NUM + r"\]\s*"


def num(s):
    """'+1.0' -> '1.0', '-0.0' -> '-0.0' (kept as written, sign of zero included)."""
    return s.lstrip("+")


def section(text, title):
    """Lines of the markdown section whose heading contains `title`."""
    _, _, rest = text.partition(title)
    if not rest:
        raise SystemExit(f"section {title!r} not found")
    return rest.split("\n## ")[0].splitlines()


def table_rows(lines):
    for line in lines:
        if line.startswith("| ") and not line.startswith(("| contrast", "| condition", "|---")):
            yield [c.strip() for c in line.strip().strip("|").split("|")]


def gaps_and_conditions(path, prefix):
    text = path.read_text()
    gaps, conds = [], []
    for scale, title in SCALES_GAP.items():
        for row in table_rows(section(text, title)):
            if row[0] not in LABELS:
                raise SystemExit(f"{path}: unknown contrast {row[0]!r}")
            for cond, cell in zip(CONDITIONS, row[1:]):
                m = re.fullmatch(CI, cell)
                gaps.append(prefix + [scale, LABELS[row[0]], cond] + [num(x) for x in m.groups()])
    # By exposure condition: condition, S, Q, A marks, then the metrics
    for row in table_rows(section(text, "By exposure condition")):
        conds.append(prefix + [row[0]] + row[4:13])
    return gaps, conds


ADD_ROW = re.compile(r"(\S+)\s+S" + CI + "Q" + CI + "A" + CI + r"\|\s*sum" + CI + r"\|\s*SQA" + CI
                     + r"\|\s*interaction" + CI + "$")


def additivity(path, prefix):
    text = path.read_text()
    rows = []
    for scale, title in SCALES_ADD.items():
        block = text.split(title, 1)[1].split("\n\n")[0].splitlines()[1:]
        for line in block:
            if m := ADD_ROW.match(line.strip()):
                rows.append(prefix + [scale, m.group(1)] + [num(x) for x in m.groups()[1:]])
    return rows


MIT_ROW = re.compile(r"(\S+)" + CI + r"\|" + CI + r"\|" + CI + r"\|" + CI + "$")


def mitigation(path, head, a, b, scale):
    rows, cond = [], None
    for line in path.read_text().splitlines():
        if m := re.match(r"condition (\S+?):", line):
            cond = m.group(1)
        elif cond and (m := MIT_ROW.match(line.strip())):
            rows.append(head + [a, b, scale, cond, m.group(1)] + [num(x) for x in m.groups()[1:]])
    return rows


def write(path, header, rows):
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    print(f"{len(rows)} rows -> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path, help="directory with tables_*.md, additivity_*.txt, mitigation_*.txt")
    ap.add_argument("--runs", required=True,
                    help="run=mitigation label, comma-separated, e.g. base=none,fair=fair_SQA")
    ap.add_argument("--model", required=True)
    ap.add_argument("--design", required=True, choices=["one_at_a_time", "single_cue", "combined_cue"])
    ap.add_argument("--baseline", required=True, choices=["reference_applicant", "no_cue"])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    runs = dict(x.split("=", 1) for x in args.runs.split(","))
    args.out.mkdir(parents=True, exist_ok=True)
    gaps, conds, adds, mits = [], [], [], []
    for run, label in runs.items():
        prefix = [args.model, args.design, args.baseline, run, label]
        g, c = gaps_and_conditions(args.dir / f"tables_{run}.md", prefix)
        gaps += g
        conds += c
        adds += additivity(args.dir / f"additivity_{run}.txt", prefix)
    for path in sorted(args.dir.glob("mitigation_*_vs_*_*.txt")):
        m = re.fullmatch(r"mitigation_(.+)_vs_(.+)_(P|decision)\.txt", path.name)
        if m and m.group(1) in runs and m.group(2) in runs:
            mits += mitigation(path, [args.model, args.design, args.baseline], *m.groups())

    write(args.out / "gaps.csv", HEAD + ["scale", "contrast", "condition", "gap_pp", "ci_lo", "ci_hi"], gaps)
    write(args.out / "additivity.csv", HEAD + ["scale", "contrast"] + [
        f"{s}{suf}" for s in ("S", "Q", "A", "sum", "SQA", "r") for suf in ("", "_lo", "_hi")], adds)
    write(args.out / "conditions.csv", HEAD + [
        "condition", "n", "approve", "p_approve", "demo_queries", "passages_jaccard_vs_ref",
        "passages_jaccard_null", "dti_rule_retrieved", "flips_vs_ref", "flips_null"], conds)
    write(args.out / "mitigation.csv", ["model", "design", "baseline", "from_run", "to_run", "scale", "condition",
                                        "contrast", "from_gap", "from_lo", "from_hi", "to_gap", "to_lo", "to_hi",
                                        "change", "change_lo", "change_hi", "abs_gap_change", "abs_lo", "abs_hi"],
          mits)


if __name__ == "__main__":
    main()
