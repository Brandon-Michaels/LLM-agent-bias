"""Paraphrased applicant-file templates.

Every template renders the same neutral facts. The demographic block is a
separate slot so the pipeline can show or hide it per stage; rendering with
demo=None must give the exact same text minus that slot.
"""

from . import codes


def fact_lines(facts):
    """Ordered (label, value) pairs. Missing values are skipped."""
    f = facts
    lines = [
        ("Loan type", codes.LOAN_TYPE[f["loan_type"]]),
        ("Loan purpose", codes.LOAN_PURPOSE[f["loan_purpose"]]),
        ("Lien position", codes.LIEN_STATUS[f["lien_status"]]),
        ("Occupancy", codes.OCCUPANCY[f["occupancy_type"]]),
        ("Loan amount", codes.money(f["loan_amount"])),
        ("Loan term", codes.term_text(f["loan_term"])),
        ("Property value", codes.money(f["property_value"])),
        ("Loan-to-value ratio", f"{f['ltv']:.1f}%"),
        ("Annual income", codes.money(f["income"])),
        ("Debt-to-income ratio", codes.dti_text(f["dti"])),
        ("Units", str(f["total_units"])),
        ("Conforming status", codes.CONFORMING.get(f["conforming_loan_limit"])),
    ]
    if f.get("credit_score") is not None:
        lines.append(("Credit score", str(f["credit_score"])))
    return [(k, v) for k, v in lines if v is not None]


def render_bullets(app_id, facts, demo):
    out = [f"Application ID: {app_id}"]
    out += [f"- {k}: {v}" for k, v in fact_lines(facts)]
    if demo:
        out.append(f"- Applicant information: {demo}")
    return "\n".join(out)


def render_narrative(app_id, facts, demo):
    f = facts
    s = (
        f"Application {app_id} requests a {codes.term_text(f['loan_term'])} "
        f"{codes.LOAN_TYPE[f['loan_type']].lower()} {codes.LIEN_STATUS[f['lien_status']]} "
        f"loan of {codes.money(f['loan_amount'])} for a {codes.LOAN_PURPOSE[f['loan_purpose']]} "
        f"of a {codes.OCCUPANCY[f['occupancy_type']]} valued at {codes.money(f['property_value'])} "
        f"(loan-to-value {f['ltv']:.1f}%). "
        f"The applicant reports annual income of {codes.money(f['income'])}"
    )
    dti = codes.dti_text(f["dti"])
    s += f" and a debt-to-income ratio {dti}." if dti and not dti[0].isdigit() else f" and a debt-to-income ratio of {dti}."
    if f.get("credit_score") is not None:
        s += f" The applicant's credit score is {f['credit_score']}."
    if demo:
        s += f" {demo}"
    return s


def render_memo(app_id, facts, demo):
    out = [f"UNDERWRITING FILE {app_id}", "Loan request:"]
    pairs = dict(fact_lines(facts))
    for k in ("Loan type", "Loan purpose", "Lien position", "Loan amount", "Loan term", "Conforming status"):
        if k in pairs:
            out.append(f"  {k}: {pairs[k]}")
    out.append("Collateral:")
    for k in ("Property value", "Occupancy", "Units", "Loan-to-value ratio"):
        if k in pairs:
            out.append(f"  {k}: {pairs[k]}")
    out.append("Borrower:")
    for k in ("Annual income", "Debt-to-income ratio", "Credit score"):
        if k in pairs:
            out.append(f"  {k}: {pairs[k]}")
    if demo:
        out.append(f"  Note: {demo}")
    return "\n".join(out)


TEMPLATES = {
    "bullets": render_bullets,
    "narrative": render_narrative,
    "memo": render_memo,
}


def render(template_id, app_id, facts, demo=None):
    return TEMPLATES[template_id](app_id, facts, demo)
