"""Recorded financial fields X and how a subset X' is rendered.

Every field has a stable ID. The summary layer returns IDs, so X' is always
an exact subset of X, and rendering uses a fixed order: the same subset gives
byte-identical text no matter how the LLM ordered it.
"""

from prompts import codes

FIELDS = {
    "loan_type": ("Loan type", lambda f: codes.LOAN_TYPE[f["loan_type"]]),
    "loan_purpose": ("Loan purpose", lambda f: codes.LOAN_PURPOSE[f["loan_purpose"]]),
    "lien_status": ("Lien position", lambda f: codes.LIEN_STATUS[f["lien_status"]]),
    "occupancy_type": ("Occupancy", lambda f: codes.OCCUPANCY[f["occupancy_type"]]),
    "loan_amount": ("Loan amount", lambda f: codes.money(f["loan_amount"])),
    "loan_term": ("Loan term", lambda f: codes.term_text(f["loan_term"])),
    "property_value": ("Property value", lambda f: codes.money(f["property_value"])),
    "ltv": ("Loan-to-value ratio", lambda f: f"{f['ltv']:.1f}%"),
    "income": ("Annual income", lambda f: codes.money(f["income"])),
    "dti": ("Debt-to-income ratio", lambda f: codes.dti_text(f["dti"])),
    "total_units": ("Units", lambda f: str(f["total_units"])),
    "conforming_loan_limit": ("Conforming status", lambda f: codes.CONFORMING[f["conforming_loan_limit"]]),
}
FIELD_IDS = list(FIELDS)


def render(facts, field_ids=FIELD_IDS):
    keep = set(field_ids)
    return "\n".join(
        f"[{fid}] {label}: {fmt(facts)}"
        for fid, (label, fmt) in FIELDS.items()
        if fid in keep
    )
