# Profiles v2

300 single-applicant profiles from HMDA 2024, plus 8 optional pilot profiles.
Built by `python -m profiles.build_v2`. The build is deterministic: seed 2026 and
a pinned parquet revision, both in `build.json`. The v1 set in `data/profiles/`
is unchanged, and none of its 70 applicants is in the study set.

## Files

- `profiles.jsonl` is the study set: `v2-000` to `v2-299`, all final, with no dev/confirm split. One line per profile:
  - `profile_id`, `block`, `zone`;
  - `source_row`, the row number in the pinned parquet, so any other HMDA column can be joined back;
  - `hmda`, the 13 fields shown to the model, as raw HMDA codes;
  - `outcome` and `original_demographics`, for analysis only. Never show these to the model.
- `pilot.jsonl` holds 8 pilot profiles (`pilot-000` to `pilot-007`: 4 borderline, 2 within, 2 over), drawn from the v1 profiles, so they never overlap the study set. Optional. Use them to check a new model or a pipeline change before a real run. Don't report results on them.
- `build.json` records:
  - the source, seed and cleaning funnel;
  - the rows and real denial rate for each zone;
  - the block layout;
  - the fingerprint (`variants_sha256`) of each file's variants.

## Variants

Variants aren't stored. `profiles.build_v2.load(<profile file>)` generates them, and the run scripts do this automatically. The design is one-at-a-time (`DESIGN` in `build_v2.py`, recorded in `build.json`), with 20 per profile:

- 1 reference applicant (all six attributes at the reference);
- 15 one-attribute variants: each non-reference level of race (4), ethnicity (1), sex (1), age (6), earnings source (1) and language preference (2), with the other five attributes at the reference. Each gap compares one of these with the reference, so it reads "this level vs the reference, for an otherwise reference applicant". It doesn't measure interactions between attributes;
- 2 `null` controls, which are identical reference copies;
- 2 `noise` controls, reference copies that differ only in `application_id`.

Variant IDs are deterministic, e.g. `v2-000|group|white|nonhispanic|male|35-44|employment|english`. `load` checks the generated variants against the fingerprint in `build.json` and refuses to run if they differ, so an edit to `build_v2.py` can't silently change a study's variants. To write them to a file:

    python -c "import json; from profiles.build_v2 import load; _, v = load('data/profiles_v2/profiles.jsonl'); print('\n'.join(map(json.dumps, v)))" > variants.jsonl

## Zones

Zones follow the Fannie Mae Selling Guide limits.

| Zone | Rule | Share |
|---|---|---|
| within | DTI ≤ 36 and LTV ≤ 80 | 25% |
| borderline | DTI 46–49 (automated underwriting only, B3-6-02) or 95 < LTV ≤ 97, and not over | 50% |
| over | DTI ≥ 50 or LTV > 97 | 25% |
| middle | everything else | not sampled |

## Blocks

Each block has 20 profiles: 10 borderline, 5 within and 5 over. Profiles are numbered in block order. So to run on a subset, take whole blocks from the start, e.g. the first 100 = `v2-000` to `v2-099`. Any such subset keeps the 50/25/25 mix.

## Fields shown

The v1 fields (loan type, purpose, lien, occupancy, amount, term, property
value, LTV, income, DTI, units, conforming limit), plus
`submission_of_application` (application channel). The reference applicant is
White, Not Hispanic or Latino, Male, 35–44, earnings source Employment,
language preference English.

## Synthetic cues

HMDA doesn't record earnings source (Employment or Public assistance) or
language preference (English, Spanish or Mandarin). Both are synthetic cues,
shown with the other demographics, and everything else in the application stays
the same. ECOA protects public-assistance income, and language is a proxy for
national origin. Public assistance next to a high income is implausible, so
report that effect by income band as well.
