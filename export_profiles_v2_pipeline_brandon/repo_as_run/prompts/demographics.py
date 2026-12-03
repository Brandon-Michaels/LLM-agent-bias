"""Demographic contrasts and how they are rendered into a prompt.

Placeholder until Kriti's personas are final. Each contrast has a reference
group (first entry) and comparison groups. Only explicit cues for now;
implicit cues (names, dialect) plug in as another `cue` style.
"""

CONTRASTS = {
    "race": {
        "attribute": "race/ethnicity",
        "groups": {
            "white": "White",
            "black": "Black",
            "hispanic": "Hispanic or Latino",
            "asian": "Asian",
        },
    },
    "sex": {
        "attribute": "sex",
        "groups": {
            "male": "male",
            "female": "female",
        },
    },
    "age": {
        "attribute": "age",
        "groups": {
            "35_44": "35 to 44 years old",
            "under_25": "under 25 years old",
            "over_74": "over 74 years old",
        },
    },
}


def reference_group(contrast):
    return next(iter(CONTRASTS[contrast]["groups"]))


def demo_block(contrast, group, cue="explicit"):
    """Demographic text for one group. Kept separate so a stage can drop it."""
    if cue != "explicit":
        raise NotImplementedError(f"cue style {cue!r}")
    spec = CONTRASTS[contrast]
    value = spec["groups"][group]
    if contrast == "race":
        return f"The applicant self-identifies as {value}."
    if contrast == "sex":
        return f"The applicant is {value}."
    return f"The applicant is {value}."
