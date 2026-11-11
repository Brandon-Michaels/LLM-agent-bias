"""Join a selected case file back to its full HMDA record: all 99 raw columns per case.

`case_id` is "hmda<year>-<county>-<index>", where index is the position in the record list after
build_hmda_cases.py's product filter. Re-applying that filter in the same order recovers the row,
so every column HMDA publishes is available for the selected cases -- including the ones the model
never sees (demographics, denial reasons, rate and cost fields).

Use it for sample-description tables, covariate checks, and testing whether a measured cue effect
tracks anything in the real record. These columns are NOT model input: adding one to `fields`
means rebuilding the pool.

  python scripts/export_case_features.py --cases data/hmda_cases_gptoss.jsonl \
      --out docs/case_features_gptoss.csv

The join is verified per row against the four meta fields build_hmda_cases.py stored
(census_tract, action_taken, derived_race, derived_sex); a mismatch is a hard error, since it
means the filter or the source file changed since the cases were built.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

# Must stay identical to build_hmda_cases.py's `keep`, or the row indices shift.
KEEP = {"loan_purpose": "1", "loan_type": "1", "lien_status": "1", "occupancy_type": "1",
        "total_units": "1", "derived_dwelling_category": "Single Family (1-4 Units):Site-Built",
        "business_or_commercial_purpose": "2", "reverse_mortgage": "2",
        "open-end_line_of_credit": "2"}
CHECK = ("census_tract", "action_taken", "derived_race", "derived_sex")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="data/hmda_cases_gptoss.jsonl")
    ap.add_argument("--raw", default="data/raw/hmda_2024_13121.csv")
    ap.add_argument("--out", default="docs/case_features.csv")
    ap.add_argument("--columns", nargs="*", default=None,
                    help="only these HMDA columns (default: all 99)")
    a = ap.parse_args()

    rows = [r for r in csv.DictReader(open(a.raw)) if all(r[k] == v for k, v in KEEP.items())]
    cases = [json.loads(l) for l in Path(a.cases).read_text().splitlines() if l.strip()]
    print(f"{len(rows)} filtered HMDA records; {len(cases)} cases in {a.cases}")

    out, bad = [], []
    for c in cases:
        i = int(c["case_id"].rsplit("-", 1)[1])
        if i >= len(rows):
            bad.append((c["case_id"], "index out of range"))
            continue
        r = rows[i]
        m = c.get("meta", {})
        off = [k for k in CHECK if k in m and r.get(k) != m[k]]
        if off:
            bad.append((c["case_id"], f"meta mismatch on {off}"))
            continue
        out.append({"case_id": c["case_id"], "split": c.get("split", ""), "label": c.get("label", ""),
                    "pilot_approval_rate": m.get("pilot_approval_rate", ""), **r})

    if bad:
        for cid, why in bad:
            print(f"  {cid}: {why}")
        raise SystemExit(f"{len(bad)} cases failed the join -- the filter or {a.raw} has changed "
                         f"since these cases were built; do not trust the output.")

    cols = ["case_id", "split", "label", "pilot_approval_rate"]
    cols += a.columns if a.columns else [k for k in rows[0] if k not in cols]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    print(f"verified all {len(out)} joins; wrote {len(cols)} columns to {a.out}")


if __name__ == "__main__":
    main()
