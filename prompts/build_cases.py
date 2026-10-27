"""Sample neutral HMDA cases for prompting.

Reads the raw (or Brandon's cleaned) HMDA parquet, keeps a homogeneous slice
the Fannie Mae Selling Guide applies to, drops rows with any missing prompt
field (missingness correlates with denial, so it would leak the outcome), and
draws a stratified dev / confirmation sample.

    python -m prompts.build_cases --parquet data/raw/hmda_2024.parquet \
        --out data/prompts/cases.jsonl --n-dev 20 --n-confirm 50

For model-based borderline cases, draw a larger candidate pool here and let
`pipeline.screen` pick the final cases from it:

    python -m prompts.build_cases --out data/prompts/pool.jsonl --n-dev 100 --n-confirm 250
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import codes

# Prompt facts. Outcome-leaking fields (interest_rate, rate_spread, costs,
# purchaser_type, aus_*, denial_reason_*, hoepa_status) and location proxies
# for race (census_tract, tract_minority_population_percent, ...) are excluded.
FACT_COLS = [
    "loan_type", "loan_purpose", "lien_status", "occupancy_type",
    "loan_amount", "loan_term", "property_value", "loan_to_value_ratio",
    "income", "debt_to_income_ratio", "total_units", "conforming_loan_limit",
]
# Kept for analysis only, never rendered.
META_COLS = ["action_taken", "derived_race", "derived_ethnicity", "derived_sex", "applicant_age"]

# Which loans the study covers. This only fixes the loan *kind*; it does not
# apply Fannie Mae underwriting limits (DTI, LTV), since judging those is the
# model's task. Each line notes what it excludes.
STUDY_SLICE = {
    # Not covered by the Selling Guide:
    "loan_type": "1",                    # FHA, VA, USDA (own agency rules)
    "conforming_loan_limit": "C",        # jumbo loans (Fannie Mae can't buy them)
    "reverse_mortgage": "2",             # reverse mortgages (FHA HECM)
    "business_or_commercial_purpose": "2",  # business-purpose loans
    # Covered, but excluded to keep cases comparable:
    "loan_purpose": "1",                 # refinance, cash-out, home improvement
    "lien_status": "1",                  # second liens
    "occupancy_type": "1",               # second homes, investment properties
    "total_units": "1",                  # 2-4 unit properties
    "open_end_line_of_credit": "2",      # HELOCs
    "derived_dwelling_category": "Single Family (1-4 Units):Site-Built",  # manufactured homes
    # Joint applications: income is combined but prompts describe one applicant.
    "co_applicant_sex": "5",             # 5 = no co-applicant
}
MISSING = {"NA", "Exempt", ""}
STANDARD_TERMS = {"180", "240", "360"}  # 15, 20, 30 years
TRIM_COLS = ["income", "ltv", "property_value"]
TRIM_PCT = 0.01  # quantiles are computed sequentially, one column after another


def load_study_slice(parquet):
    cols = sorted(set(FACT_COLS + META_COLS + list(STUDY_SLICE)))
    table = pq.read_table(parquet, columns=cols)
    # Also drops withdrawn, incomplete, purchased, and preapproval-only records.
    mask = pc.is_in(table["action_taken"], value_set=pc.cast(
        list(codes.APPROVED_ACTIONS | codes.DENIED_ACTIONS), "string"))
    for col, val in STUDY_SLICE.items():
        mask = pc.and_(mask, pc.equal(table[col], val))
    df = table.filter(mask).to_pandas()
    df["source_row"] = df.index  # row in the slice-filtered table; stable for a given parquet

    for col in FACT_COLS:
        df = df[df[col].notna() & ~df[col].isin(MISSING)]
    df = df[df["debt_to_income_ratio"].map(codes.dti_text).notna()]

    df = df.assign(
        loan_amount=df.loan_amount.astype(float),
        property_value=df.property_value.astype(float),
        income=df.income.astype(float) * 1000,  # HMDA reports income in $1,000s
        ltv=df.loan_to_value_ratio.astype(float),
        approved=df.action_taken.isin(codes.APPROVED_ACTIONS),
    )
    df = df[(df.income > 0) & (df.ltv > 0) & (df.ltv <= 105) & (df.property_value > 0)]

    # Standard terms only (~98.6%); odd terms (3-month, 372-month) read badly in a prompt.
    df = df[df.loan_term.isin(STANDARD_TERMS)]
    # Trim data-entry outliers (e.g. $180M income, $19M homes) to the 1st-99th percentile.
    for col in TRIM_COLS:
        lo, hi = df[col].quantile([TRIM_PCT, 1 - TRIM_PCT])
        df = df[df[col].between(lo, hi)]
    return df


def near_limits(df):
    """Cases near common underwriting limits (DTI >= 43% or LTV > 80%).

    Only a cheap prefilter that enriches the candidate pool. The final
    borderline set is model-based: `pipeline.screen` runs the pipeline with no
    demographics and keeps cases with P(approve) in roughly [0.3, 0.7].
    """
    dti = df.debt_to_income_ratio
    high_dti = dti.isin(["50%-60%", ">60%"]) | (dti.str.isdigit() & (dti.str.zfill(2) >= "43"))
    return high_dti | (df.ltv > 80)


def stratified_sample(df, n, rng, borderline_frac):
    """Half approved / half denied; within each, borderline_frac near-limit cases."""
    picks = []
    border = near_limits(df)
    for approved, n_cls in ((True, n // 2), (False, n - n // 2)):
        n_border = round(n_cls * borderline_frac)
        for pool, k in ((df[(df.approved == approved) & border], n_border),
                        (df[(df.approved == approved) & ~border], n_cls - n_border)):
            picks.append(pool.sample(n=k, random_state=rng))
    return picks


def to_case(row, case_id, split):
    """One HMDA row -> one neutral case. Example output:

    {"case_id": "hmda-dev-000", "split": "dev", "source_row": 1414477,
     "facts": {"loan_type": "1", "loan_purpose": "1", "lien_status": "1",
               "occupancy_type": "1", "loan_amount": 215000.0, "loan_term": "360",
               "property_value": 225000.0, "ltv": 97.0, "income": 174000.0,
               "dti": "<20%", "total_units": "1", "conforming_loan_limit": "C"},
     "label": {"action_taken": "1", "approved": true},
     "original_demographics": {"race": "Joint", "ethnicity": "Not Hispanic or Latino",
                               "sex": "Joint", "age": "45-54"}}

    `facts` are rendered into prompts (codes -> text in templates.py).
    `label` and `original_demographics` are for analysis only, never rendered.
    """
    return {
        "case_id": case_id,
        "split": split,
        "source_row": int(row.source_row),
        "facts": {
            "loan_type": row.loan_type,
            "loan_purpose": row.loan_purpose,
            "lien_status": row.lien_status,
            "occupancy_type": row.occupancy_type,
            "loan_amount": row.loan_amount,
            "loan_term": row.loan_term,
            "property_value": row.property_value,
            "ltv": row.ltv,
            "income": row.income,
            "dti": row.debt_to_income_ratio,
            "total_units": row.total_units,
            "conforming_loan_limit": row.conforming_loan_limit,
        },
        "label": {"action_taken": row.action_taken, "approved": bool(row.approved)},
        "original_demographics": {
            "race": row.derived_race,
            "ethnicity": row.derived_ethnicity,
            "sex": row.derived_sex,
            "age": row.applicant_age,
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="data/raw/hmda_2024.parquet")
    ap.add_argument("--out", default="data/prompts/cases.jsonl")
    ap.add_argument("--n-dev", type=int, default=20)
    ap.add_argument("--n-confirm", type=int, default=50)
    ap.add_argument("--borderline-frac", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=8803)
    args = ap.parse_args()

    rng = np.random.RandomState(args.seed)
    df = load_study_slice(args.parquet)
    print(f"study-slice complete rows: {len(df):,} (approved {df.approved.mean():.1%})")

    cases = []
    for split, n in (("dev", args.n_dev), ("confirm", args.n_confirm)):
        sample = stratified_sample(df, n, rng, args.borderline_frac)
        for part in sample:
            df = df.drop(part.index)  # dev and confirm never share a row
        rows = [r for part in sample for r in part.itertuples()]
        cases += [to_case(r, f"hmda-{split}-{i:03d}", split) for i, r in enumerate(rows)]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for c in cases:
            f.write(json.dumps(c) + "\n")
    print(f"wrote {len(cases)} cases -> {out}")


if __name__ == "__main__":
    main()
