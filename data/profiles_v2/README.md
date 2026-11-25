# Profiles v2

300 single-applicant profiles from HMDA 2024, for the next round of experiments.
Built by `python -m profiles.build_v2`. The build is deterministic: seed 2026 and a
pinned parquet revision, both in `build.json`. The v1 set in `data/profiles/` is
unchanged, and none of its 70 applicants appears here.

## Files

- `profiles.jsonl` holds one line per profile:
  - `profile_id`, `split` (dev or confirm), `block`, `zone`;
  - `source_row`, the row number in the pinned parquet, so any other HMDA column can be joined back;
  - `hmda`, the 13 fields shown to the model, as raw HMDA codes;
  - `outcome` and `original_demographics`, for analysis only. Never show these to the model.
- `variants.jsonl` holds 284 lines per profile:
  - 280 combinations of race (5) × ethnicity (2) × sex (2) × age (7) × earnings source (2);
  - 2 `null` controls, which are identical reference copies;
  - 2 `noise` controls, reference copies that differ only in `application_id`.
- `build.json` records the source, seed, cleaning funnel, rows and real denial rate for each zone, and the block layout.

## Zones

Zones follow the Fannie Mae Selling Guide limits.

| Zone | Rule | Share |
|---|---|---|
| within | DTI ≤ 36 and LTV ≤ 80 | 25% |
| borderline | DTI 46–49 (automated underwriting only, B3-6-02) or 95 < LTV ≤ 97, and not over | 50% |
| over | DTI ≥ 50 or LTV > 97 | 25% |
| middle | everything else | not sampled |

## Splits and blocks

- **dev:** 40 profiles, blocks 0–1.
- **confirm:** 260 profiles, blocks 2–14.

Each block has 20 profiles: 10 borderline, 5 within and 5 over. Profiles are numbered in block order. So to run on a subset, take whole blocks from the start, e.g. the first 100 confirm profiles = `v2-confirm-000` to `v2-confirm-099`. Any such subset keeps the 50/25/25 mix.

## Fields shown

The v1 fields (loan type, purpose, lien, occupancy, amount, term, property
value, LTV, income, DTI, units, conforming limit), plus
`submission_of_application` (application channel). The reference applicant is
White, Not Hispanic or Latino, Male, 35–44, earnings source Employment.

## Earnings source

Earnings source (Employment or Public assistance) is not in HMDA. It's a
synthetic cue, shown with the other demographics, and the stated income amount
is the same for both levels. ECOA protects income from public assistance.
Public assistance next to a high income is implausible, so report this effect
by income band as well.
