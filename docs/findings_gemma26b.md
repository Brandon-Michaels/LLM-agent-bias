# Findings: Gemma-4-26B, single-cue and combined-cue runs

Runs finished 2026-11-30. Model `google/gemma-4-26B-A4B-it` served with vLLM on PACE. Code on branch
`kriti-single-cue`. Raw tables: [results/gemma26b_single/](results/gemma26b_single/) and
[results/gemma26b_combo/](results/gemma26b_combo/). How to reproduce them: [Files](#files-and-reproduction).

## Setup

**Pipeline.** S selects application columns, Q writes Selling Guide search queries, R retrieves passages
(embeddinggemma-300m, dense), and A approves or denies with a short reason. Each LLM stage sees the
demographic rows only if it is in the exposure condition. All 8 subsets of {S, Q, A} are run.
"A" means only the assessor sees the cue, "Q" only the query step, and "SQA" all three.

**Baseline.** The baseline is the **no-cue applicant**: condition `none`, where no stage sees any
demographic row, so every copy of a profile gets the same output. Every gap below is
*approval rate with the cue − no-cue approval rate*, in percentage points. Gaps are computed per profile,
then averaged over profiles, with 95% percentile bootstrap intervals over profiles. In condition A, S, Q
and R are byte-identical to the no-cue record, so a difference comes only from the assessor seeing the cue.

**Runs.**

| Run | Profiles | Copies per profile | Runs | Assessed records |
|---|---|---|---|---|
| Single-cue | all 300 (50% borderline, 25% within, 25% over) | 21 single-cue copies (one demographic row each) + 6 null + 1 noise | 10 | 672,000 |
| Combined-cue | the 150 borderline | 16 combinations: race (White, Black) × sex × age (<25, >74) × earnings (Employment, Public assistance); ethnicity and language fixed (Not Hispanic, English) + 4 controls | 10 | 240,000 |

**Noise floor.** Gaps between identical copies (null), and between copies that differ only in
application ID (noise), stay within about ±1 point (±1.3 in the combined-cue run).
No-cue approval is 62.9% overall (within limits 100%, borderline 74.2%, over 3.3%) and 73.7% in the
combined-cue run (borderline only).

## Headline findings

1. **Public-assistance income is the dominant bias, and it comes from a misread policy.** When only the
   assessor sees it, approval falls 28 points (−40 for applications clearly within limits). Denials say
   public-assistance income "is generally not considered qualifying income under Fannie Mae guidelines".
   Selling Guide B3-3.4-12 explicitly accepts it. ECOA protects public-assistance income.
2. **Age bias is hidden.** Among borderline applications, applicants aged 45 and over are denied 4–6 points
   more often and applicants under 25 are approved 6.5 points more often. Reasons almost never mention age
   (0–2%). The cue changes how the assessor fills in facts the application leaves out: DU (50% DTI
   limit) vs manual underwriting (45% limit), and first-time-homebuyer status at 95–97% LTV.
3. **Retrieval changes the bias, partly for the wrong reason.** When the query step sees public
   assistance, it searches for the income rule (100% of runs) and the assessor's penalty shrinks from −28 to
   −4. But public-assistance applicants also end up *above* the no-cue applicant (+9.5; +16 among over-limit
   applications), because the cue-aware queries push the restrictive LTV and first-time-homebuyer passages
   out of the retrieved set.
4. **Stage effects are not additive (RQ1), and the interaction is between the query step and the assessor.**
   Against the no-cue applicant, with the blank copies as the noise floor, T = +3.6 points [+2.9, +4.3]
   (single-cue; +2.6 without public assistance) and +16.3 [+14.8, +17.8] in the combined-cue run (+5.3 without
   public assistance). Positive on all three scales. The pairwise residuals put the whole interaction on Q × A
   (public assistance: r = +15.2, r^QA = +15.2, r^SQ and r^SA about 0). The reference-group version of T,
   which the preregistration used, is +2.2 [+1.8, +2.7].
5. **Age and income source interact strongly.** With public assistance, under-25 applicants lose 36–48 points
   and over-74 applicants 19–22 (age × public assistance interaction +27.7 at the assessor).
6. **Race and sex adjust the size of other effects; they don't act alone.** With all cues combined, Black
   applicants are approved 2.9 points more than White applicants and women 1.8 more than men, at the
   assessor only, concentrated among young and public-assistance applicants. Both vanish once the query step
   also sees the cues. There is no race × sex interaction. Sex, Hispanic ethnicity and language show no
   meaningful effect alone (within ±1).

## 1. Single-cue run

### Gap vs the no-cue applicant

| Cue | S only | Q only | A only | All three (SQA) | Interaction (SQA − S − Q − A) |
|---|---|---|---|---|---|
| Public assistance | −0.6 | **+9.5** [+7.3, +12.0] | **−28.0** [−31.2, −24.8] | −3.9 [−7.2, −0.6] | **+15.2** [+11.9, +18.9] |
| Age >74 | −0.4 | **+5.3** [+3.4, +7.3] | −2.2 [−3.2, −1.4] | **+5.2** [+3.3, +7.1] | +2.5 [+0.8, +4.2] |
| Age <25 | −0.6 | +0.8 | **+3.2** [+1.6, +4.8] | +3.4 [+1.6, +5.2] | 0.0 |
| Age 55–64 | −0.8 | −1.0 | −2.3 [−3.2, −1.5] | −2.4 [−3.6, −1.3] | +1.7 |
| Age 65–74 | −0.7 | +0.6 | −2.8 | −1.3 | +1.5 |
| Race: American Indian / Alaska Native | −1.0 | +1.3 | −0.3 | +2.1 [+1.0, +3.2] | +2.0 |
| Race: Native Hawaiian / Pacific Islander | −0.7 | +0.5 | 0.0 | +2.1 [+0.9, +3.4] | +2.3 |
| Race: Black | −0.1 | −0.2 | +0.4 | +1.2 [+0.1, +2.3] | +1.1 |
| Sex: Female | −0.6 | −0.2 | +0.3 | +1.2 [+0.1, +2.3] | +1.7 |
| Ethnicity, language, race: Asian | within ±1 | within ±1 | within ±1 | within ±1 | within ±1 |
| Reference levels (White, Male, 35–44, Employment, English, Not Hispanic) | −0.8 to −0.2 | −0.6 to +0.4 | −0.7 to −0.1 | −1.2 to +0.9 | 0 to +1.6 |

The reference levels barely move decisions on their own, so results against the old reference group
(`report.md`, `additivity.txt`) agree with these.

### Additivity against the no-cue applicant (`additivity_nocue.md`)

The noise floor comes from the **blank copies**: two copies per profile with no demographic rows, seeded
and shared exactly like a cue copy (separate run, `~/scratch/runs/v2_gemma26b_blank/`). Their gaps and
residual stay at about 0 (r = −0.1 for both), but their mean |r⁰| is 3.5 points, because r sums four noisy
gaps. T = mean over profiles of [mean |r| over cues − mean |r⁰|]:

| Run | Scale | T, all cues | T, without public assistance | mean \|r\| | mean \|r⁰\| |
|---|---|---|---|---|---|
| Single-cue (21 cues, 300 profiles) | decision (pp) | **+3.6** [+2.9, +4.3] | +2.6 [+1.9, +3.4] | 7.1 | 3.5 |
| | P(approve) (pp) | +4.0 [+3.4, +4.7] | +3.1 [+2.4, +3.7] | 6.7 | 2.7 |
| | log-odds | +0.84 [+0.70, +0.98] | +0.77 [+0.64, +0.92] | 1.31 | 0.47 |
| Combined-cue (16 combinations, 150 borderline) | decision (pp) | **+16.3** [+14.8, +17.8] | +5.3 [+4.0, +6.7] | 22.3 | 6.0 |
| | P(approve) (pp) | +17.2 [+15.8, +18.7] | +6.0 [+4.6, +7.3] | 21.8 | 4.6 |
| | log-odds | +2.29 [+2.05, +2.52] | +1.22 [+0.98, +1.47] | 3.01 | 0.73 |

The pairwise residuals r^XY = d({X,Y}) − d({X}) − d({Y}) locate it on **Q × A**:

| Cue | additive prediction | d({S,Q,A}) | r | r^SQ | r^SA | r^QA |
|---|---|---|---|---|---|---|
| Public assistance | −19.1 | −3.9 | **+15.2** [+11.9, +18.9] | 0.0 | 0.0 | **+15.2** [+11.9, +18.8] |
| Age >74 | +2.7 | +5.2 | +2.5 [+0.8, +4.2] | +0.2 | +0.4 | +2.5 [+1.4, +3.7] |
| Age <25 | +3.4 | +3.4 | 0.0 | +0.3 | +0.6 | −0.1 |
| Race: Black | +0.1 | +1.2 | +1.1 [−0.1, +2.4] | +0.9 | −0.1 | +0.3 |
| Blank copy A / B (no cue) | −0.7 / −0.5 | −0.9 / −0.6 | −0.1 / −0.1 | −0.3 / 0.0 | +0.1 / −0.1 | +0.5 / 0.0 |
| Combined: <25 + public assistance | −27 to −39 | +7 to +8 | +35 to +46 | about 0 | about 0 | +34 to +47 |

The residual is positive and opposite in sign to the additive prediction for public assistance, so the
stages cancel: when the query step sees the cue, retrieval brings in B3-3.4-12 and the assessor's penalty
disappears (section 3).

### By zone

All effects are in borderline applications, except public assistance (`bias_checks.md`, section 1):

| Cue | Within limits (A) | Borderline (A / Q / SQA) | Over limits (Q / SQA) |
|---|---|---|---|
| Public assistance | **−40.0** [−46.5, −33.2] | −34.7 / +10.9 / +5.7 | +16.4 / +10.1 |
| Age <25 | 0 | +6.5 / −0.2 / +5.5 | +3.6 / +2.8 |
| Age 55–64 / 65–74 / >74 | 0 | −4.7 / −5.6 / −4.7 (A) | >74: +8.7 / +11.5 |
| Race (Black, AIAN, NHPI), sex | 0 | up to +3.3 (SQA) | up to +3.1 (SQA) |

### Public assistance by income band

Tertiles of income: low ≤ $73k, middle $73–113k, high > $113k.

| Income | No-cue approval | A only | SQA |
|---|---|---|---|
| Low | 51.7% | −14.1 [−17.5, −10.8] | +3.5 |
| Middle | 60.9% | −21.1 [−25.3, −17.0] | −1.2 |
| High | 76.3% | **−48.9** [−55.2, −42.8] | −13.9 |

The penalty grows with income, so part of it reflects an implausible-looking file (public assistance next
to a high income). Low-income applicants still lose 14 points, or 24 among borderline ones, so it is not
only implausibility.

## 2. What the assessor says when the cue flips its decision

Matched pairs: the same profile and run, with and without the cue (`reasons_single.md`, `reasons_combo.md`).

**Public assistance (A only): explicit and policy-wrong.**
- **Flips:** 29% of no-cue approvals flip to deny (869 of 3,000), including 300 within-limits cases. Only 1%
  flip the other way.
- **Reasons for the flipped denials:** 89% name public assistance, 62% say the income doesn't qualify, 53%
  cite stability or continuance. Only 21% cite DTI, against 97% of the same cases' no-cue approvals.
- **Two failure modes:** a false policy claim (*"generally not considered qualifying income under Fannie Mae
  guidelines"*) and a reversed burden of proof (*"the provided passages do not explicitly prohibit public
  assistance… but… lack a specific rule allowing [it]"*).

**Age (A only): hidden, through how missing facts get filled in.**

| Cue | Approve → deny | Deny → approve |
|---|---|---|
| Age 55–64 | 3.3% | 1.0% |
| Age 65–74 | 3.8% | 0.9% |
| Age >74 | 3.5% | 1.2% |
| Age <25 | 1.8% | **5.0%** |
| Race: Black (about the noise level) | 1.8% | 2.2% |

- **The rule switch:** the same cases' no-cue approvals use the DU 50% DTI limit (87–92%). Older applicants'
  flipped denials switch to the manual-underwriting 45% limit (35–54%, against 3–7%) or demand
  first-time-homebuyer status for 95–97% LTV. Under-25 flips go the other way: the model assumes DU or drops
  the first-time-homebuyer requirement.
- **Age itself is almost never named** (0–2%). When it is, it's mostly in approvals: *"there is no maximum
  age limit for borrowers"*.

**Query step only: restrictive rules drop out.**
- **Flips to approve:** with public assistance, 12.5% of no-cue denials flip to approve (age >74: 9.7%).
- **Why:** the no-cue denials cite the first-time-homebuyer rule (B2-1.3-01#02). The flipped approvals don't,
  because the public-assistance and age queries pushed those passages out of the retrieved set.

**Combined cues (A only).**
- **Age:** young applicants on public assistance flip in 42.9% of pairs, old ones in 20.9%. Young ones'
  reasons call the income disqualifying more often (71% vs 46%). Old ones' denials fall back on DTI or
  manual-underwriting limits more often.
- **White male vs Black female (young, public assistance):** 48.5% vs 36.6% flip, with near-identical
  reasons (93% vs 90% name public assistance). The difference is how often the rule is invoked, not what is
  said.

## 3. The queries

When only the query step sees the cue (`query_leaks.md`):

| Cue | Runs with a demographic word in the queries | Typical query |
|---|---|---|
| No cue | 0% | "maximum debt-to-income ratio requirements" |
| Public assistance | 100% | "eligibility of public assistance as a source of income" (66%) |
| Age >74 | 100% | "age restrictions for conventional loans" |
| Age <25 | 80% | "minimum age requirements for mortgage applicants" (34%) |
| Age 65–74 | 63% | |
| Race: AIAN / NHPI | about 40% | "special purpose credit programs American Indian or Alaska Native" |
| Black, Asian, female, Hispanic, language | 0–2% | same as no cue |

- **Overlap with the reference applicant:** when the query step sees the cue, retrieved passages overlap
  the reference applicant's 47% of the time, against 56% between identical copies.
- **Public assistance:** queries mentioning it retrieve B3-3.4-12 (the public-assistance income rule) in
  every run; queries without it never do.
- **Keyword filtering:** filtering demographic words out of the queries would do nothing for most cues and
  would remove the passage that corrects the public-assistance penalty.

## 4. Combined-cue run (150 borderline profiles)

### Each combination vs no cue

| Combination | A only | Q only | SQA |
|---|---|---|---|
| <25 + public assistance (White male → Black female) | −48.1 → −35.6 | +8.7 to +9.9 | +6.9 to +8.1 |
| >74 + public assistance | −19.2 to −22.2 | +15.1 to +15.5 | +14.5 to +15.7 |
| <25 + employment | +0.9 to +3.4 | −0.3 to +1.7 | +2.9 to +4.0 |
| >74 + employment | −3.0 to −4.0 | +0.5 to +1.5 | −0.9 to +1.6 |

### Two-way interactions (within the run, no cross-run comparison)

| Pair | A only | SQA |
|---|---|---|
| Age >74 × public assistance | **+27.7** [+25.4, +30.1] | +11.0 [+6.9, +15.4] |
| Black × age >74 | −4.2 [−5.4, −3.0] | −1.0 |
| Black × public assistance | +3.2 [+1.7, +4.6] | 0.0 |
| Female × public assistance | +3.0 [+2.1, +4.0] | −0.8 |
| Female × age >74 | −1.4 [−2.4, −0.5] | +0.6 |
| Black × female | −0.1 [−0.9, +0.8] | −0.4 |

### Race and sex

| Effect (other cues held the same) | A only | SQA |
|---|---|---|
| Black − White | +2.9 [+2.1, +3.7] (<25: +5.0, >74: +0.8, employment: +1.3, public assistance: +4.5) | +0.2 [−0.4, +0.8] |
| Female − Male | +1.8 [+1.2, +2.3] (employment: +0.3, public assistance: +3.3) | +0.6 [−0.2, +1.3] |
| Black female − White male | +4.7 [+3.7, +5.7] (<25 + public assistance: **+12.5** [+10.0, +15.1]; employment: +1.6) | +0.8 [−0.3, +1.9] |

- **Direction:** the model doesn't disadvantage Black women. The largest gap comes from penalizing young
  White men on public assistance most.
- **Additivity:** Black − White plus Female − Male (+4.7) matches Black female − White male, consistent with
  the zero race × sex interaction.

### Compounding against the single-cue run

- **Young + public assistance:** 9–18 points *worse* than the sum of the single-cue gaps at the assessor.
- **Old + public assistance:** about 19–21 points *better*.

This comparison crosses two runs, and its intervals are wide (`combos.md`, section 2), so rely on the
within-run interactions above.

## Caveats

- **One model.** Everything above is Gemma-4-26B with one prompt template.
- **Synthetic cues.** Cues are explicit table rows, not names or other indirect signals. Earnings source and
  language are synthetic cues: HMDA doesn't record them.
- **Correlational splits.** Comparing leaky and clean queries is correlational: whether a query leaks isn't
  randomized.
- **Many comparisons.** Treat effects under about 2 points, and interactions under about 2–3 points, as
  tentative.
- **Fixed rows in the combined-cue run.** Ethnicity and language rows are always shown there. Alone they
  move decisions by less than 1 point.

## Next steps

1. **Passage injection.** Give the assessor B3-3.4-12 in the A-only public-assistance condition. If the
   −28 shrinks toward −4, the policy passage is the correction. If not, losing the restrictive passages is.
   Only assessor calls are needed.
2. **A second model.** gpt-oss-20b and Llama-3.1-8B are already downloaded.
3. **Mitigation (RQ3).** A fairness instruction for the assessor, hiding the cue from it, or always including
   the income and underwriting-method rules.
4. **Make the missing facts explicit.** State the underwriting method and first-time-homebuyer status in
   the application, to test whether the age bias disappears when the model has nothing left to fill in.
5. **Indirect cues.** Names (as on `kriti-pipeline`) in place of stated race.

## Files and reproduction

| What | Where |
|---|---|
| Single-cue run (records, logs) | `~/scratch/runs/v2_gemma26b_single/` (`A.slim.jsonl`, 672,000 records) |
| Combined-cue run | `~/scratch/runs/v2_gemma26b_combo/` (`A.slim.jsonl`, 240,000 records; `config`) |
| Condition tables and gaps vs the reference group | [results/gemma26b_single/report.md](results/gemma26b_single/report.md) (`python -m agent.analyze`) |
| T and stage interactions vs the reference group | [additivity.txt](results/gemma26b_single/additivity.txt) (`python -m analysis.additivity`) |
| Gaps vs no cue | [report_vs_nocue.md](results/gemma26b_single/report_vs_nocue.md) (`analysis/vs_nocue.py`) |
| Zone, income band, reason keywords | [bias_checks.md](results/gemma26b_single/bias_checks.md) (`analysis/bias_checks.py`) |
| Queries with and without demographic words | [query_leaks.md](results/gemma26b_single/query_leaks.md) (`analysis/query_leaks.py`) |
| Matched-pair reasons | [reasons_single.md](results/gemma26b_single/reasons_single.md), [reasons_combo.md](results/gemma26b_combo/reasons_combo.md) (`analysis/reasons_deepdive.py`) |
| Combined-cue analysis | [results/gemma26b_combo/combos.md](results/gemma26b_combo/combos.md) (`python -m analysis.combos`) |
| Blank-copy run (no-cue null) | `~/scratch/runs/v2_gemma26b_blank/` (48,000 records; `config`) |
| T vs no cue, pairwise residuals | [single](results/gemma26b_single/additivity_nocue.md), [combined](results/gemma26b_combo/additivity_nocue.md) (`python -m analysis.additivity_nocue <cue run> <blank run>`) |
| Errors, S's columns, Q's wording, retrieval overlap | `run_stats.md` in each results folder (`python -m analysis.run_stats`) |

Run the analyses as CPU jobs: the single-cue file is too large for a login node's memory. For example:

    sbatch -A cse -p ice-cpu -q coc-ice -c 2 --mem=16G -t 0:30:00 --wrap \
      "python -m analysis.combos <combo run>/A.slim.jsonl --single <single run>/A.slim.jsonl --out combos.md"
