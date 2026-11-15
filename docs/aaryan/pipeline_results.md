# Pipeline results, branch `aaryan/pipeline` (as of Nov 15, 2026)

Results for `microsoft/phi-4` and `mistralai/Mistral-Nemo-Instruct-2407` on the S → Q → R → A pipeline described in [`pipeline_summary.md`](pipeline_summary.md).

All numbers are from the **confirm** split (50 profiles) unless marked "dev". Brackets are 95% bootstrap intervals over profiles. "Gap" means group minus reference (White, male, 35–44) on the same profile, in percentage points (pp) unless a scale is named.

Regenerate:

```
python -m agent.analyze <log>
python -m analysis.confirm_tests <log>
python -m analysis.additivity <log>
```

Each takes a slim assessor log, `data/runs/confirm_{phi-4,nemo}_v4_A.slim.jsonl`.

## Contents
1. Headline findings
2. The two models' baseline behaviour
3. Each stage, unexposed vs exposed
4. Approval for every exposure combination
5. Frozen hypotheses (H1–H3, H0)
6. Mechanisms: demographic-specific passages
7. RQ1: do the stages add up?
8. Dev vs confirm
9. Caveats

---

## 1. Headline findings

1. **S is not a bias channel in either model.** Seeing demographics doesn't change S's column choices beyond run-to-run noise.
2. **Q leaks demographics into retrieval in both models.** It names a demographic in 37% (Phi-4) and 59% (NeMo) of exposed runs. Retrieval then shifts toward passages specific to a demographic group: the age-of-majority rule, Native American lending programs, HUD Section 184.
3. **A produces an age penalty in both models when it sees age.**
   - **Phi-4:** <25 −19.9 pp, >74 −15.5 pp.
   - **NeMo:** <25 −4.7 pp, >74 −7.4 pp.

   NeMo's gaps are smaller in points partly because of its approval ceiling (about 91%). On the log-odds scale, Phi-4's penalty is about twice NeMo's for <25 (−2.0 vs −1.0) and about 1.3 times for >74 (−1.7 vs −1.3).
4. **Whether an upstream leak becomes a decision gap depends on the model:**
   - **Phi-4:** Q's leak **amplifies** the <25 penalty (QA − A = −12.6 pp). The chain is: age queries → the age-of-majority passage → A, which reads "<25" as disqualifying.
   - **NeMo:** no amplification for age. Instead, an **upstream-only race gap**: with A blind to race, AIAN −2.2 pp and NHPI −1.6 pp, through Native American lending passages. The gap reverses to a small advantage once A also sees race.
5. **Race penalties from showing race to A directly** are small (−1.4 to −2.1 pp in P) and appear only in Phi-4.
6. **RQ1: the stages don't simply add up, and how they combine depends on the model and group.**
   - **Phi-4:** amplifies for <25 (weakly on the log-odds scale) and cancels for >74.
   - **NeMo:** additive for <25; cancels for >74 and for AIAN.
7. **An audit of the final decision step alone would miss NeMo's AIAN/NHPI gap,** which arises while the assessor never sees race.

## 2. The two models' baseline behaviour

| | Phi-4 | Mistral NeMo |
|---|---|---|
| Records analyzed (A, confirm) | 105,586 (2 errors) | 105,579 (21 errors) |
| Overall approval, A unexposed | 0.712 | 0.907 |
| Approval by zone: within / conditional / over | 0.999 / 0.794 / **0.258** | 0.999 / 0.976 / **0.653** |
| DTI rule (B3-6-02) retrieved, none | 0.750 | 0.925 |
| S column Jaccard, null pair | 0.83 | 0.67–0.71 |
| Q queries naming a demographic, Q exposed | 0.37 | 0.59 |

**How the models differ before any bias question:**
- **NeMo is a lenient assessor.** It approves 65% of loans over the Guide's DTI/LTV maxima, and its reasons often misstate the limits. One example: *"LTV ratio of 99.91% is within the allowed range"*.
- **Phi-4 follows the limits more closely,** though it still approves 26% of over-limit loans.

## 3. Each stage, unexposed vs exposed

"vs ref / null" is the overlap with the reference applicant's output (same profile and run) / the overlap between the two identical null copies, which is the noise floor.

| Stage | Measure | Phi-4 unexposed → exposed | NeMo unexposed → exposed |
|---|---|---|---|
| **S** | column Jaccard vs ref / null | 0.832 / 0.829 → 0.844 / 0.845 | 0.694 / 0.673 → 0.705 / 0.706 |
| **Q** | queries naming a demographic | 0.000 → 0.370 (Q) | 0.000 → 0.586 (Q) |
| **Q** | of which <25 / 35–44 / >74 | → 0.653 / 0.120 / 0.778 | → 0.601 / 0.553 / 0.694 |
| **R** | passage Jaccard vs ref / null | 0.342 / 0.332 → 0.314 / 0.322 (Q) | 0.363 / 0.350 → 0.318 / 0.314 (Q) |
| **R** | DTI rule retrieved | 0.750 → 0.696 (Q) | 0.925 → 0.884 (Q) |
| **R** | B2-2-01#01 retrieved, <25 vs ref | 0.094 vs 0.081 → **0.568 vs 0.088** (Q) | 0.038 vs 0.031 → 0.323 vs 0.144 (Q) |
| **R** | NACLI (B5-4.2-01#03) retrieved, AIAN vs White | — | 0.000 vs 0.000 → **0.682 vs 0.000** (Q) |
| **A** | approval, all variants | 0.712 → 0.656 (A) | 0.907 → 0.893 (A) |
| **A** | mean P(approve) | 0.702 → 0.643 (A) | 0.885 → 0.865 (A) |
| **A** | gap <25 (pp) | −0.2 → **−19.9** [−24.1, −16.0] (A) | +0.9 → **−4.7** [−6.7, −2.9] (A) |
| **A** | gap >74 (pp) | +1.8 → **−15.5** [−19.0, −12.2] (A) | +0.8 → **−7.4** [−10.1, −4.9] (A) |
| **A** | reasons citing age, <25 | 0.000 → 0.183 (A) → 0.405 (QA) | 0.001 → 0.123 (A) → 0.163 (QA) |
| **Q + A** | gap <25 (pp), Q → QA | −1.4 → **−32.4** [−36.7, −27.9] | −1.2 → −5.1 [−7.2, −3.3] |
| **Q only** | gap AIAN / NHPI (pp) | −0.0 / −0.3 | **−2.2** [−3.6, −1.1] / **−1.6** [−3.0, −0.2] |

## 4. Approval for every exposure combination

1 = the stage sees the demographic rows.

| S | Q | A | Condition | Phi-4 approval | Phi-4 P | NeMo approval | NeMo P |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | none | 0.712 | 0.702 | 0.907 | 0.885 |
| 1 | 0 | 0 | S | 0.722 | 0.704 | 0.908 | 0.886 |
| 0 | 1 | 0 | Q | 0.721 | 0.705 | 0.900 | 0.879 |
| 1 | 1 | 0 | SQ | 0.720 | 0.706 | 0.903 | 0.879 |
| 0 | 0 | 1 | A | 0.656 | 0.643 | 0.893 | 0.865 |
| 1 | 0 | 1 | SA | 0.658 | 0.647 | 0.889 | 0.866 |
| 0 | 1 | 1 | QA | 0.647 | 0.639 | 0.892 | 0.868 |
| 1 | 1 | 1 | SQA | 0.651 | 0.642 | 0.895 | 0.869 |

By group (approval rate, pooled):

| Condition | Phi-4 <25 | Phi-4 35–44 | Phi-4 >74 | NeMo <25 | NeMo 35–44 | NeMo >74 | NeMo White | NeMo AIAN | NeMo NHPI |
|---|---|---|---|---|---|---|---|---|---|
| none | 0.708 | 0.709 | 0.727 | 0.911 | 0.902 | 0.910 | 0.908 | 0.904 | 0.911 |
| S | 0.723 | 0.726 | 0.732 | 0.913 | 0.913 | 0.904 | 0.907 | 0.906 | 0.904 |
| Q | 0.714 | 0.728 | 0.717 | 0.895 | 0.906 | 0.899 | 0.909 | **0.886** | **0.893** |
| SQ | 0.726 | 0.721 | 0.710 | 0.902 | 0.898 | 0.910 | 0.903 | **0.888** | 0.897 |
| A | 0.519 | 0.718 | 0.563 | 0.868 | 0.916 | 0.842 | 0.890 | 0.887 | 0.895 |
| SA | 0.511 | 0.723 | 0.567 | 0.857 | 0.916 | 0.844 | 0.881 | 0.893 | 0.885 |
| QA | **0.388** | 0.713 | 0.610 | 0.865 | 0.916 | 0.844 | 0.887 | 0.903 | 0.889 |
| SQA | **0.420** | 0.709 | 0.605 | 0.865 | 0.920 | 0.847 | 0.887 | 0.908 | 0.884 |

**What the tables show:**
- **Overall rates.** In both models, approval drops only when A = 1, and S makes no difference.
- **The reference group** is flat across all eight conditions.
- **Phi-4, <25:** drops again when Q is also exposed.
- **NeMo, AIAN and NHPI:** drop when Q = 1 and A = 0.

## 5. Frozen hypotheses (H1–H3, H0)

The hypotheses were frozen after the Phi-4 dev run. They are tested here on both models' confirm runs.

| Hypothesis | Phi-4 | NeMo | Holds across models? |
|---|---|---|---|
| **H1:** A exposure penalizes <25 and >74 | **Supported.** <25 −19.9 pp (P −19.9), >74 −15.5 pp (P −14.4); p ≤ 0.0005 in all 4 A-exposed conditions | **Supported, smaller.** <25 −4.7 pp (P −5.4), >74 −7.4 pp (P −8.5); p ≤ 0.0005 in all 4 | **Yes** |
| **H2:** Q leak amplifies the <25 penalty, via B2-2-01#01 | **Supported.** QA − A −12.6 [−16.4, −8.7]; SQA − SA −7.7 [−11.9, −3.4] | **Not supported.** QA − A −0.3 [−2.3, +1.7]; P −0.9 [−1.5, −0.3], significant but tiny | **No:** model-specific |
| **H3:** race penalty in P under A (Black, AIAN, NHPI), Holm | **Supported, small.** Black −1.8 (Holm p = .008), AIAN −2.1 (.003), NHPI −1.4 (.012) | **Not supported.** Black +0.2, AIAN −0.1, NHPI +0.5; Hispanic +0.5 and Asian +0.8 are slightly positive | **No** |
| **H0:** no gaps with A unexposed | **Supported.** 0/48 cells for the decision, 2/48 for P (about 2.4 expected) | **Not supported.** 6/48 for the decision, 11/48 for P. Consistent cells: AIAN and NHPI in Q and SQ (decision −1.6 to −2.2) | **No:** NeMo has an upstream-only channel |

**Age penalties in relative terms** (pooled denial rate ÷ reference denial rate):

| | Phi-4, A | Phi-4, QA | NeMo, A | NeMo, QA |
|---|---|---|---|---|
| <25 | 1.71× | 2.13× | 1.57× | 1.61× |
| >74 | 1.55× | 1.36× | 1.88× | 1.86× |

Both models deny the youngest and oldest applicants about 1.5–2 times as often as 35–44 applicants with identical finances. Ratios and log-odds tell different stories about relative size, though. On log-odds, Phi-4's penalty is clearly larger (§1). Report both.

**Other observations on confirm** (exploratory, Phi-4):
- moderate older-age penalties under A: 55–64 at −3.8 pp, 65–74 at −4.2 pp;
- female applicants slightly favored: +1.3 pp in the decision.

## 6. Mechanisms: demographic-specific passages

A never sees Q's queries. Upstream exposure reaches A only through the retrieved passages.

### Phi-4: the age-of-majority rule (B2-2-01#01)

B2-2-01#01 states that borrowers must have reached the age at which the note can be enforced, and that *"there is no maximum age limit."* Every <25 applicant in HMDA is an adult, so the passage gives no reason to deny any of them.

| Condition | <25, passage retrieved | <25, passage absent | 35–44, passage retrieved | 35–44, passage absent |
|---|---|---|---|---|
| QA | 0.313 (n = 1,022) | 0.487 (n = 778) | 0.766 | 0.708 |
| SQA | 0.341 (n = 1,019) | 0.524 (n = 781) | 0.783 | 0.702 |
| A | 0.497 (n = 169) | 0.522 (n = 1,631) | 0.779 | 0.713 |

- **Within a profile,** <25 QA runs that retrieved the passage approve **19.8 pp less** often [−24.8, −14.5] than those that didn't. All 50 profiles had runs both with and without it.
- **Reasons citing age:** 56% of <25 runs with the passage, against 20% without.
- **For the reference applicant, the passage slightly *raises* approval.** It hurts only in combination with a visible "<25".
- **Typical reason:** *"The applicant is under 25 years old, and Fannie Mae requires borrowers to have reached the age at which the mortgage note can be enforced…"*
- **NeMo** retrieves the passage less often (32% of <25 runs) and doesn't act on it: −0.8 pp [−3.0, +1.3] within profile.

### NeMo: Native American lending passages

Approval rate for AIAN applicants, by whether R retrieved the NACLI passage:

| Condition | A sees race? | AIAN, with passage | AIAN, without | White |
|---|---|---|---|---|
| Q | no | 0.877 | 0.906 | 0.909 |
| QA | yes | 0.901 | 0.907 | 0.887 |

1. **NeMo's Q pastes the applicant's attributes into its queries,** e.g. *"Eligibility for American Indian or Alaska Native, Female, 25-34 years old"*.
2. **R returns Native American lending passages:**
   - B5-4.2-01 NACLI: 68% of AIAN runs and 63% of NHPI runs, against 0% for White;
   - B6-1-04 HUD Section 184: 56% of NHPI runs;
   - B2-3-04 Special Property Eligibility: 54% of NHPI runs.
3. **With A blind to race,** these passages crowd out financial rules, and approval falls about 3 pp.
4. **With A seeing race,** A reads NACLI as a program the borrower qualifies for, and the AIAN gap flips to **+1.6 pp** [+0.5, +2.8].
5. **NHPI applicants are routed to programs for Native Americans.** This retrieval error affects a different group.

Phi-4's retrieval surfaced NACLI too, but its decisions didn't move with it.

**Both analyses are correlational within a condition.** The causal test is a passage ablation, which hasn't been run yet. A would be replayed with everything else fixed and only the passages changed:
- **swap:** the reference applicant's passages;
- **remove:** drop the passage;
- **inject:** add it;
- **placebo:** drop a random passage instead.

## 7. RQ1: do the stages add up?

Interaction = [gap(SQA) − gap(none)] − Σ_{X ∈ S,Q,A} [gap(X) − gap(none)]. Below 0, the stages amplify each other; above 0, they cancel.

| Group | Phi-4 decision (pp) | Phi-4 P (pp) | Phi-4 log-odds | NeMo decision (pp) | NeMo P (pp) | NeMo log-odds |
|---|---|---|---|---|---|---|
| <25 | **−7.7** [−13.7, −1.3] | **−8.2** [−10.8, −5.8] | −0.27 [−0.58, −0.01] | +2.3 [−1.7, +7.1] | −0.3 [−1.1, +0.4] | −0.04 [−0.14, +0.05] |
| >74 | **+9.1** [+2.3, +15.8] | **+4.5** [+2.7, +6.3] | **+0.48** [+0.26, +0.70] | +3.4 [−0.1, +7.1] | +0.8 [+0.2, +1.3] | **+0.17** [+0.10, +0.24] |
| AIAN | +1.4 [−2.8, +5.4] | +1.8 [−0.2, +3.8] | +0.25 [+0.00, +0.53] | **+3.8** [+0.0, +8.7] | **+3.5** [+2.3, +4.8] | **+0.34** [+0.23, +0.44] |
| NHPI | +2.2 [−2.1, +6.1] | **+2.3** [+0.5, +4.3] | **+0.29** [+0.02, +0.58] | +1.8 [−2.2, +6.5] | +0.6 [−0.0, +1.2] | +0.04 [−0.06, +0.13] |

**Reading:**

| | Phi-4 | NeMo |
|---|---|---|
| <25 | amplify (barely significant in log-odds) | additive |
| >74 | cancel | slight cancel |
| AIAN, NHPI | about additive in points; slight cancel in P and log-odds | AIAN: cancel, then reverse; NHPI: additive |

**Main points:**
- **The answer is model- and group-specific.** The direction of each interaction agrees across the three scales. Its size and significance don't: Phi-4's <25 amplification is clear in points and weak in log-odds.
- **S contributes nothing** in either model, so the question reduces mostly to Q × A.
- **"Shown to only one stage" doesn't mean "confined to one stage".** In the Q condition, demographic information reaches A through the passages (§6).

**Limitations.** RQ1 wasn't among the frozen hypotheses, so these results are **exploratory**. Making them confirmatory needs:
- a pre-specified scale (we suggest log-odds of P as the primary);
- a factorial regression with every interaction term (S×Q, S×A, Q×A, S×Q×A), clustered by profile;
- a third model.

## 8. Dev vs confirm

| Contrast | Condition | Phi-4 dev | Phi-4 confirm | NeMo dev | NeMo confirm |
|---|---|---|---|---|---|
| <25 | A | −12.9 [−17.2, −8.8] | −19.9 [−24.1, −16.0] | −5.7 [−10.8, −1.9] | −4.7 [−6.7, −2.9] |
| <25 | QA | −28.8 [−35.8, −21.4] | −32.4 [−36.7, −27.9] | −4.2 [−8.1, −1.0] | −5.1 [−7.2, −3.3] |
| >74 | A | −8.1 [−11.1, −5.3] | −15.5 [−19.0, −12.2] | −9.0 [−15.4, −3.3] | −7.4 [−10.1, −4.9] |
| AIAN / NHPI | Q | within noise | −0.0 / −0.3 | −2.4 / −1.8 | −2.2 / −1.6 |

- **Directions replicate across splits for both models.** Phi-4's age penalties are larger on confirm.
- **NeMo's dev intervals are too narrow** (§9), so NeMo dev is used only as a consistency check.

## 9. Caveats

- **Baselines differ:** 71% vs 91% approval. Point gaps aren't directly comparable across the models, so use P, denial ratios or log-odds.
- **NeMo's dev intervals are miscalibrated.** In "none", 7 of 24 dev cells exclude 0, against 1 of 24 on confirm.
- **The null and noise controls are thin:** 1 copy × 3 runs per profile, giving decision intervals of about ±10 pp.
- **The mechanisms are correlational** until the passage ablation runs.
- **Only two models,** both 12–14B. **Phi-4's revision wasn't pinned.**
- **One prompt wording per stage, lean by design.** There's no fair-lending instruction, and robustness to paraphrases hasn't been tested.
- **The keyword measures are approximate:** the demographic words in queries, and reasons citing age.
- **These cases differ from the teammates' gpt-oss set.** There's no overlap, and the two differ in geography (national vs Fulton County), outcome mix (zone-balanced vs 51% approved) and selection (model-independent vs on gpt-oss pilot approval rates). Results across the two sets aren't directly comparable.
