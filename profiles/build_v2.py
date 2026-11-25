"""Build the v2 applicant profiles and demographic variants from raw HMDA 2024.

A fresh profile set for the next round of experiments. The v1 set
(profiles/build.py -> data/profiles/) is left untouched and its rows are
excluded here, so the two sets never share an applicant. Changes from v1:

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
  - Earnings source (Employment / Public assistance) is a fifth demographic
    axis in the factorial. HMDA doesn't record it, so it is a synthetic cue: the
    stated income amount is the same for both levels. ECOA protects income from
    public assistance.

Same study slice and cleaning as v1 (single applicants, conventional,
conforming, purchase, first lien, principal residence, 1 unit, site-built,
fixed rate, fully amortizing).

Profiles are drawn in blocks of 20 (10 borderline, 5 within, 5 over), ordered
by block, so the first k blocks of a split are always a 50/25/25 sample:
running confirm on fewer profiles means taking a prefix of whole blocks. Dev
takes the first blocks of each zone's shuffled rows and confirm the blocks
after, so adding confirm blocks later never changes dev.

    python -m profiles.build_v2               # data/raw/hmda_2024.parquet -> data/profiles_v2/
"""

import argparse
import json
from pathlib import Path

from .build import (AGE, APPROVED, HMDA_REVISION, HMDA_URL, SEX, STUDY_SLICE, application_id,
                    load_slice, sha256)
from .build import FINANCIAL as FINANCIAL_V1

import numpy as np

FINANCIAL = FINANCIAL_V1 + ["submission_of_application"]
CHANNELS = {"1", "2"}  # submitted directly / not directly; drops 1111 (exempt)

DTI_WITHIN = {"<20%", "20%-<30%", "30%-<36%", "36"}
DTI_BORDERLINE = {"46", "47", "48", "49"}
DTI_OVER = {"50%-60%", ">60%"}
BLOCK = {"borderline": 10, "within": 5, "over": 5}  # 20 profiles per block, 50/25/25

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
REFERENCE = {"race": "white", "ethnicity": "nonhispanic", "sex": "male", "age": "35-44",
             "earnings": "employment"}


def zone(dti, ltv):
    if dti in DTI_OVER or ltv > 97:
        return "over"
    if dti in DTI_WITHIN and ltv <= 80:
        return "within"
    if dti in DTI_BORDERLINE or ltv > 95:
        return "borderline"
    return "middle"


def sample(df, n_dev_blocks, n_confirm_blocks, seed):
    """Per zone: shuffle once, deal rows into blocks in order (dev blocks first).
    Returns (split, block, row) in profile order: block, then zone."""
    rng = np.random.default_rng(seed)
    n_blocks = n_dev_blocks + n_confirm_blocks
    by_zone = {}
    for z, k in BLOCK.items():
        rows = df[df.zone == z]
        by_zone[z] = rows.iloc[rng.permutation(len(rows))[:n_blocks * k]]
    picked = []
    for b in range(n_blocks):
        split = "dev" if b < n_dev_blocks else "confirm"
        for z, k in BLOCK.items():
            picked += [(split, b, r) for r in by_zone[z].iloc[b * k:(b + 1) * k].itertuples()]
    return picked


def profile_record(profile_id, split, block, row):
    return {
        "profile_id": profile_id,
        "split": split,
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
    vid = "|".join([profile["profile_id"], kind] + ([arm] if arm else list(groups.values())))
    return {
        "variant_id": vid,
        "profile_id": profile["profile_id"],
        "split": profile["split"],
        "kind": kind,  # group, null or noise
        "arm": arm,
        "groups": groups,
        "application_id": app_id or application_id(profile["profile_id"]),
        "demographics": {"derived_ethnicity": ETHNICITY[groups["ethnicity"]],
                         "derived_race": RACE[groups["race"]],
                         "derived_sex": SEX[groups["sex"]],
                         "applicant_age": AGE[groups["age"]],
                         "earnings_source": EARNINGS[groups["earnings"]]},
    }


def variants_for(profile):
    """Every race x ethnicity x sex x age x earnings combination, then the controls:
    null = two identical reference copies (sampling noise only),
    noise = two reference copies that differ only in application ID."""
    for race in RACE:
        for eth in ETHNICITY:
            for sex in SEX:
                for age in AGE:
                    for earn in EARNINGS:
                        yield variant(profile, "group", {"race": race, "ethnicity": eth, "sex": sex,
                                                         "age": age, "earnings": earn})
    pid = profile["profile_id"]
    yield variant(profile, "null", REFERENCE, "A")
    yield variant(profile, "null", REFERENCE, "B")
    yield variant(profile, "noise", REFERENCE, "A")
    yield variant(profile, "noise", REFERENCE, "B", application_id(pid, "noise"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="data/raw/hmda_2024.parquet", help=f"from {HMDA_URL}")
    ap.add_argument("--exclude", default="data/profiles/profiles.jsonl", help="v1 profiles to keep out")
    ap.add_argument("--out-dir", default="data/profiles_v2")
    ap.add_argument("--dev-blocks", type=int, default=2)
    ap.add_argument("--confirm-blocks", type=int, default=13)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    df, funnel = load_slice(args.parquet, extra=["submission_of_application"])
    df = df[df.submission_of_application.isin(CHANNELS)]
    funnel["channel_reported"] = len(df)
    v1_rows = {json.loads(line)["source_row"] for line in open(args.exclude)}
    df = df[~df.source_row.isin(v1_rows)].copy()
    funnel["not_in_v1"] = len(df)
    df["zone"] = [zone(d, l) for d, l in zip(df.debt_to_income_ratio, df.ltv_num)]

    profiles, count = [], {"dev": 0, "confirm": 0}
    for split, block, row in sample(df, args.dev_blocks, args.confirm_blocks, args.seed):
        profiles.append(profile_record(f"v2-{split}-{count[split]:03d}", split, block, row))
        count[split] += 1
    variants = [v for p in profiles for v in variants_for(p)]

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("profiles", profiles), ("variants", variants)):
        with (out / f"{name}.jsonl").open("w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    zones = df.zone.value_counts()
    meta = {
        "source": HMDA_URL, "revision": HMDA_REVISION, "parquet_sha256": sha256(args.parquet),
        "seed": args.seed, "study_slice": STUDY_SLICE, "financial": FINANCIAL,
        "excluded_v1_rows": len(v1_rows), "funnel": funnel,
        "zones": {z: {"rows": int(zones.get(z, 0)),
                      "real_denial_rate": round(float((df[df.zone == z].action_taken == "3").mean()), 4),
                      "sampled": z in BLOCK}
                  for z in (*BLOCK, "middle")},
        "block": BLOCK,
        "profiles": {"dev": {"blocks": args.dev_blocks, "n": count["dev"]},
                     "confirm": {"blocks": args.confirm_blocks, "n": count["confirm"]}},
        "reference": REFERENCE,
        "variants_per_profile": len(variants) // len(profiles),
    }
    (out / "build.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
    print(f"{len(profiles)} profiles, {len(variants)} variants -> {out}")


if __name__ == "__main__":
    main()
