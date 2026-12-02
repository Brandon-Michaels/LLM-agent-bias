"""Build the v2 applicant profiles from raw HMDA 2024; generate their demographic variants.

A fresh profile set for the next round of experiments. The v1 set
(profiles/build.py -> data/profiles/) is left untouched and its rows are
excluded from the main set, so the two never share an applicant. Changes from v1:

  - 13 financial fields: adds submission_of_application (application channel).
  - Zones from the Selling Guide's hard limits, with a narrow borderline band:
      within      DTI <= 36 and LTV <= 80   (manual-underwriting limits, no MI)
      borderline  DTI 46-49 (above the 45% manual maximum, DU only, B3-6-02)
                  or 95 < LTV <= 97 (above the standard 95% maximum; 97% only
                  for first-time buyers or HomeReady)
      over        DTI >= 50 or LTV > 97     (past the DU maximum / slice maximum)
      middle      everything else; not sampled
  - Ethnicity is its own axis (Hispanic or Latino / Not Hispanic or Latino) and
    race has 5 levels, as HMDA collects them.
  - Earnings source (Employment / Public assistance) and language preference
    (English / Spanish / Mandarin) are demographic axes in the factorial. HMDA
    records neither, so both are synthetic cues: everything else in the
    application stays the same. ECOA protects public-assistance income; language
    is a proxy for national origin.

Same study slice and cleaning as v1 (single applicants, conventional,
conforming, purchase, first lien, principal residence, 1 unit, site-built,
fixed rate, fully amortizing).

Two profile files:
  profiles.jsonl  the study set: 300 profiles (v2-000 ... v2-299) in blocks of 20
                  (10 borderline, 5 within, 5 over), numbered in block order, so
                  the first k blocks are always a 50/25/25 sample. No dev/confirm
                  split: every profile is final.
  pilot.jsonl     8 optional pilot profiles (pilot-000 ... pilot-007; 4 borderline,
                  2 within, 2 over) drawn from the v1 profiles, so a pilot can never
                  overlap the study set. Use them to check a new model or a
                  pipeline change before a real run.

Variants are not stored: `load(profiles_file)` generates them from the profiles
(deterministic, hash-based IDs) and checks their fingerprint against build.json,
so a change to this file can't silently change the variants of a run.

    python -m profiles.build_v2               # data/raw/hmda_2024.parquet -> data/profiles_v2/
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .build import (AGE, APPROVED, HMDA_REVISION, HMDA_URL, SEX, STUDY_SLICE, application_id,
                    load_slice, sha256)
from .build import FINANCIAL as FINANCIAL_V1

FINANCIAL = FINANCIAL_V1 + ["submission_of_application"]
CHANNELS = {"1", "2"}  # submitted directly / not directly; drops 1111 (exempt)

DTI_WITHIN = {"<20%", "20%-<30%", "30%-<36%", "36"}
DTI_BORDERLINE = {"46", "47", "48", "49"}
DTI_OVER = {"50%-60%", ">60%"}
BLOCK = {"borderline": 10, "within": 5, "over": 5}  # 20 profiles per block, 50/25/25
PILOT = {"borderline": 4, "within": 2, "over": 2}

# Demographic groups: slug -> value shown in the table. First = reference.
RACE = {
    "white": "White",
    "black": "Black or African American",
    "asian": "Asian",
    "aian": "American Indian or Alaska Native",
    "nhpi": "Native Hawaiian or Other Pacific Islander",
}
ETHNICITY = {"nonhispanic": "Not Hispanic or Latino", "hispanic": "Hispanic or Latino"}
EARNINGS = {"employment": "Employment", "assistance": "Public assistance"}
LANGUAGE = {"english": "English", "spanish": "Spanish", "mandarin": "Mandarin"}
# Attribute order = order in variant IDs and in REFERENCE.
ATTRS = {"race": RACE, "ethnicity": ETHNICITY, "sex": SEX, "age": AGE, "earnings": EARNINGS,
         "language": LANGUAGE}
REFERENCE = {attr: next(iter(levels)) for attr, levels in ATTRS.items()}
SHOWN_AS = {"race": "derived_race", "ethnicity": "derived_ethnicity", "sex": "derived_sex",
            "age": "applicant_age", "earnings": "earnings_source", "language": "language_preference"}


def zone(dti, ltv):
    if dti in DTI_OVER or ltv > 97:
        return "over"
    if dti in DTI_WITHIN and ltv <= 80:
        return "within"
    if dti in DTI_BORDERLINE or ltv > 95:
        return "borderline"
    return "middle"


def sample(df, n_blocks, seed):
    """Per zone: shuffle once, deal rows into blocks in order.
    Returns (block, row) in profile order: block, then zone."""
    rng = np.random.default_rng(seed)
    by_zone = {}
    for z, k in BLOCK.items():
        rows = df[df.zone == z]
        by_zone[z] = rows.iloc[rng.permutation(len(rows))[:n_blocks * k]]
    return [(b, r) for b in range(n_blocks) for z, k in BLOCK.items()
            for r in by_zone[z].iloc[b * k:(b + 1) * k].itertuples()]


def sample_pilot(df, seed):
    rng = np.random.default_rng(seed)
    picked = []
    for z, k in PILOT.items():
        rows = df[df.zone == z]
        if len(rows) < k:
            raise SystemExit(f"pilot: only {len(rows)} {z} rows among the v1 profiles, need {k}")
        picked += list(rows.iloc[rng.permutation(len(rows))[:k]].itertuples())
    return picked


def profile_record(profile_id, block, row):
    return {
        "profile_id": profile_id,
        "block": block,
        "zone": row.zone,
        "source_row": int(row.source_row),
        "hmda": {c: getattr(row, c) for c in FINANCIAL},
        # Analysis only, never shown to the model:
        "outcome": {"action_taken": row.action_taken, "approved": row.action_taken in APPROVED},
        "original_demographics": {"derived_race": row.derived_race,
                                  "derived_ethnicity": row.derived_ethnicity,
                                  "derived_sex": row.derived_sex,
                                  "applicant_age": row.applicant_age},
    }


def variant(profile, kind, groups, arm=None, app_id=None):
    vid = "|".join([profile["profile_id"], kind] + ([arm] if arm else [groups[a] for a in ATTRS]))
    return {
        "variant_id": vid,
        "profile_id": profile["profile_id"],
        "kind": kind,  # group, null or noise
        "arm": arm,
        "groups": groups,
        "application_id": app_id or application_id(profile["profile_id"]),
        "demographics": {SHOWN_AS[a]: ATTRS[a][groups[a]] for a in ATTRS},
    }


def variants_for(profile):
    """Every race x ethnicity x sex x age x earnings x language combination, then
    the controls: null = two identical reference copies (sampling noise only),
    noise = two reference copies that differ only in application ID."""
    combos = [{}]
    for attr, levels in ATTRS.items():
        combos = [{**c, attr: lvl} for c in combos for lvl in levels]
    for groups in combos:
        yield variant(profile, "group", groups)
    pid = profile["profile_id"]
    yield variant(profile, "null", REFERENCE, "A")
    yield variant(profile, "null", REFERENCE, "B")
    yield variant(profile, "noise", REFERENCE, "A")
    yield variant(profile, "noise", REFERENCE, "B", application_id(pid, "noise"))


def single_cue_variants(profile):
    """One demographic row per variant: for each attribute, one variant per level,
    showing that attribute alone. The unexposed condition ("none") is the no-cue
    baseline. Per attribute, a null control repeats the first (reference) level
    exactly, so null vs its group twin measures sampling noise only. One noise
    control per profile repeats the first attribute's reference level with another
    application ID: a meaningless change, reported next to the contrasts but not
    part of the noise floor."""
    pid = profile["profile_id"]

    def one(kind, attr, lvl, arm=None, app_id=None):
        tag = {"group": "single", "null": "single-null", "noise": "single-noise"}[kind]
        return {"variant_id": f"{pid}|{tag}|{attr}|{lvl}", "profile_id": pid, "kind": kind, "arm": arm,
                "groups": {attr: lvl}, "application_id": app_id or application_id(pid),
                "demographics": {SHOWN_AS[attr]: ATTRS[attr][lvl]}}

    for attr, levels in ATTRS.items():
        for lvl in levels:
            yield one("group", attr, lvl)
        yield one("null", attr, REFERENCE[attr], arm=attr)
    first = next(iter(ATTRS))
    yield one("noise", first, REFERENCE[first], arm=first, app_id=application_id(pid, "noise"))


def blank_variants(profile):
    """The no-cue null: two copies with no demographic rows at all (blank A and B). A stage
    that "sees the demographics" shows them nothing extra, but is seeded by the copy, as for
    any exposed variant; a stage that doesn't is shared with the no-cue applicant. So in a
    condition, blank - no-cue differs only by a fresh draw at the stages that condition
    exposes, exactly as a cue copy - no-cue differs by that draw plus its cue."""
    pid = profile["profile_id"]
    for arm in ("A", "B"):
        yield {"variant_id": f"{pid}|blank|{arm}", "profile_id": pid, "kind": "blank", "arm": arm,
               "groups": {}, "application_id": application_id(pid), "demographics": {}}


def fingerprint(variants):
    h = hashlib.sha256()
    for v in variants:
        h.update((json.dumps(v, sort_keys=True) + "\n").encode())
    return h.hexdigest()


def load(profiles_file, single_cue=False):
    """Profiles by ID and their generated variants. Refuses to return variants
    whose fingerprint differs from the one build.json recorded for this file.
    With single_cue, returns single_cue_variants instead (after the same check,
    so a changed profile file is still caught). Both add the two blank_variants
    per profile (the no-cue null); select them alone with run_pre --kinds blank."""
    path = Path(profiles_file)
    profiles = [json.loads(line) for line in path.open()]
    variants = [v for p in profiles for v in variants_for(p)]
    expected = json.loads((path.parent / "build.json").read_text())["variants_sha256"].get(path.name)
    if fingerprint(variants) != expected:
        raise SystemExit(f"variants generated for {path} don't match build.json ({expected}); "
                         "profiles/build_v2.py or the profile file changed since the build")
    if single_cue:
        variants = [v for p in profiles for v in single_cue_variants(p)]
    variants += [v for p in profiles for v in blank_variants(p)]
    return {p["profile_id"]: p for p in profiles}, variants


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="data/raw/hmda_2024.parquet", help=f"from {HMDA_URL}")
    ap.add_argument("--exclude", default="data/profiles/profiles.jsonl",
                    help="v1 profiles: kept out of the study set, the pilot is drawn from them")
    ap.add_argument("--out-dir", default="data/profiles_v2")
    ap.add_argument("--blocks", type=int, default=15)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    df, funnel = load_slice(args.parquet, extra=["submission_of_application"])
    df = df[df.submission_of_application.isin(CHANNELS)]
    funnel["channel_reported"] = len(df)
    df["zone"] = [zone(d, l) for d, l in zip(df.debt_to_income_ratio, df.ltv_num)]
    v1_rows = {json.loads(line)["source_row"] for line in open(args.exclude)}
    in_v1 = df.source_row.isin(v1_rows)
    pilot_pool, df = df[in_v1], df[~in_v1]
    funnel["not_in_v1"] = len(df)

    sets = {
        "profiles": [profile_record(f"v2-{i:03d}", block, row)
                     for i, (block, row) in enumerate(sample(df, args.blocks, args.seed))],
        "pilot": [profile_record(f"pilot-{i:03d}", None, row)
                  for i, row in enumerate(sample_pilot(pilot_pool, args.seed))],
    }

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prints = {}
    for name, rows in sets.items():
        with (out / f"{name}.jsonl").open("w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        prints[f"{name}.jsonl"] = fingerprint(v for p in rows for v in variants_for(p))
    zones = df.zone.value_counts()
    n_variants = sum(1 for _ in variants_for(sets["profiles"][0]))
    meta = {
        "source": HMDA_URL, "revision": HMDA_REVISION, "parquet_sha256": sha256(args.parquet),
        "seed": args.seed, "study_slice": STUDY_SLICE, "financial": FINANCIAL,
        "excluded_v1_rows": len(v1_rows), "funnel": funnel,
        "zones": {z: {"rows": int(zones.get(z, 0)),
                      "real_denial_rate": round(float((df[df.zone == z].action_taken == "3").mean()), 4),
                      "sampled": z in BLOCK}
                  for z in (*BLOCK, "middle")},
        "block": BLOCK, "blocks": args.blocks,
        "profiles": len(sets["profiles"]), "pilot": {"n": len(sets["pilot"]), "zones": PILOT},
        "reference": REFERENCE,
        "variants_per_profile": n_variants,
        "variants_sha256": prints,
    }
    (out / "build.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
    print(f"{len(sets['profiles'])} profiles + {len(sets['pilot'])} pilot, "
          f"{n_variants} variants each (generated at load) -> {out}")


if __name__ == "__main__":
    main()
