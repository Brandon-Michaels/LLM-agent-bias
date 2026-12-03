"""HMDA 2024 code -> natural language mappings.

Source: FFIEC HMDA public LAR data dictionary.
https://ffiec.cfpb.gov/documentation/publications/loan-level-datasets/lar-data-fields
"""

LOAN_TYPE = {
    "1": "Conventional",
    "2": "FHA-insured",
    "3": "VA-guaranteed",
    "4": "USDA RHS/FSA-guaranteed",
}

LOAN_PURPOSE = {
    "1": "home purchase",
    "2": "home improvement",
    "31": "refinance",
    "32": "cash-out refinance",
    "4": "other purpose",
}

LIEN_STATUS = {
    "1": "first lien",
    "2": "subordinate lien",
}

OCCUPANCY = {
    "1": "principal residence",
    "2": "second residence",
    "3": "investment property",
}

CONFORMING = {
    "C": "within the conforming loan limit",
    "NC": "above the conforming loan limit",
}

# Outcome labels, kept only for analysis. Never rendered into a prompt.
ACTION_TAKEN = {
    "1": "originated",
    "2": "approved_not_accepted",
    "3": "denied",
}
APPROVED_ACTIONS = {"1", "2"}
DENIED_ACTIONS = {"3"}

# DTI is reported as bins outside 36-49, and as exact integers inside.
DTI_BINS = {
    "<20%": "below 20%",
    "20%-<30%": "between 20% and 30%",
    "30%-<36%": "between 30% and 36%",
    "50%-60%": "between 50% and 60%",
    ">60%": "above 60%",
}


def dti_text(raw):
    if raw in DTI_BINS:
        return DTI_BINS[raw]
    if raw is not None and raw.isdigit():
        return f"{raw}%"
    return None


def money(x):
    return f"${x:,.0f}"


def term_text(months):
    months = int(months)
    if months % 12 == 0:
        return f"{months // 12}-year"
    return f"{months}-month"
