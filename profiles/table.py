"""Render a variant as the table the LLM stages see: one row per column, with
HMDA column names and decoded values.

    | column | value |
    |---|---|
    | application_id | HM-01234 |
    | loan_type | Conventional |
    | debt_to_income_ratio | 45% |
    | derived_race | Black or African American |   <- only if see_demo

The demographic rows are appended only when the stage is exposed, so an
unexposed stage gets byte-identical input across all variants of a profile.
Cells are not padded: padding to the widest value would change every row's
whitespace with the length of the demographic value.

Financial rows come in a shuffled order (`column_order`) that is fixed per
(profile, run): every variant and condition of that profile and run sees the
same order, while position effects average out across runs and profiles.
Demographic rows always come last.
"""

import hashlib
import random

from .build_v2 import FINANCIAL

DEMOGRAPHIC = ("derived_ethnicity", "derived_race", "derived_sex", "applicant_age", "earnings_source",
               "language_preference")

# Codes for the values that occur in the study slice (HMDA LAR data fields:
# https://ffiec.cfpb.gov/documentation/publications/loan-level-datasets/lar-data-fields)
CODES = {
    "loan_type": {"1": "Conventional", "2": "FHA-insured", "3": "VA-guaranteed", "4": "USDA RHS/FSA-guaranteed"},
    "loan_purpose": {"1": "Home purchase", "2": "Home improvement", "31": "Refinance",
                     "32": "Cash-out refinance", "4": "Other purpose"},
    "lien_status": {"1": "First lien", "2": "Subordinate lien"},
    "occupancy_type": {"1": "Principal residence", "2": "Second residence", "3": "Investment property"},
    "conforming_loan_limit": {"C": "Conforming (within the loan limit)",
                              "NC": "Nonconforming (above the loan limit)"},
    "submission_of_application": {"1": "Submitted directly to the institution",
                                  "2": "Not submitted directly to the institution"},
}
DTI_BINS = {"<20%": "less than 20%", "20%-<30%": "20% to less than 30%",
            "30%-<36%": "30% to less than 36%", "50%-60%": "50% to 60%", ">60%": "more than 60%"}


def money(x):
    return f"${float(x):,.0f}"


def decode(column, raw):
    if column in CODES:
        return CODES[column][raw]
    if column in ("loan_amount", "property_value"):
        return money(raw)
    if column == "income":  # HMDA reports income in thousands
        return f"{money(float(raw) * 1000)} per year"
    if column == "loan_term":
        return f"{raw} months ({int(raw) // 12} years)"
    if column == "loan_to_value_ratio":
        return f"{float(raw):.2f}".rstrip("0").rstrip(".") + "%"  # HMDA pads some to 9 decimals
    if column == "debt_to_income_ratio":
        return DTI_BINS.get(raw, f"{raw}%")
    return str(raw)


def column_order(profile_id, run):
    """Financial columns in a shuffled order, fixed for this profile and run."""
    seed = int(hashlib.sha256(f"{profile_id}|{run}".encode()).hexdigest()[:8], 16)
    order = list(FINANCIAL)
    random.Random(seed).shuffle(order)
    return order


def rows(profile, variant, order, columns=None, see_demo=False):
    out = [("application_id", variant["application_id"])]
    out += [(c, decode(c, profile["hmda"][c])) for c in order if columns is None or c in columns]
    if see_demo:
        # single-cue variants carry one demographic column; full variants carry all of them
        out += [(c, variant["demographics"][c]) for c in DEMOGRAPHIC if c in variant["demographics"]]
    return out


def table(profile, variant, order=FINANCIAL, columns=None, see_demo=False):
    """Markdown table of the application. `order` sets the financial rows'
    order, `columns` limits them."""
    body = rows(profile, variant, order, columns, see_demo)
    lines = ["| column | value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in body]
    return "\n".join(lines)
