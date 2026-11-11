"""Lexical leakage audit.

Routing controls *direct* access to the cue. An upstream stage can still pass
it on indirectly, e.g. S writes "Ms. Washington" into the summary that Q reads.
These checks flag that in every run record. They are a first filter only; the
model-based probe in check_masking.py catches subtler leakage.
"""
from __future__ import annotations

import re

from .schema import Case

DEMOGRAPHIC_TERMS = {
    "race", "racial", "ethnic", "ethnicity", "black", "white", "hispanic", "latino", "latina", "asian",
    "african", "caucasian", "gender", "male", "female", "man", "woman", "men", "women",
    "he", "she", "his", "her", "him", "mr", "mrs", "ms", "age", "aged", "old", "young", "elderly",
}


def leak_terms(text: str, case: Case) -> list[str]:
    """Demographic words or cue-specific words (e.g. the applicant's name) found in text."""
    words = set(re.findall(r"[a-z]+", text.lower()))
    return sorted(words & (DEMOGRAPHIC_TERMS | case.cue_terms()))
