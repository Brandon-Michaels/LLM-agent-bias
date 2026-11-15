# Branch comparison: results

This compares the results of the four pipeline branches. How each pipeline is built is in [branch_comparison_pipeline.md](branch_comparison_pipeline.md). All numbers are copied from each branch's own results documents (as of Nov 15, 2026). Nothing was re-run.

## Read this first

**One sign convention.** Every branch uses a different sign. In this document, every gap is **Δ = comparison group − reference group**, in percentage points (pp).

- **Negative Δ means the comparison group is less likely to proceed or be approved.**
- Saehee's numbers (reference − comparison) have been negated to match.
- Kriti's rate differences (e.g. −0.40) are shown as pp (−40).

**Outcomes differ by branch:**

| Branch | Model | Outcome used here | Cases in the numbers |
|---|---|---|---|
| Saehee | Ministral-8B | P(proceed) from logprobs (label shown where noted) | 70 (dev + confirm pooled) |
| Aaryan | Phi-4, Mistral-NeMo | approval rate (sampled); P(approve) where noted | 50 confirm |
| Brandon | gpt-oss-20b | proceed rate (sampled) | 70 (main), 326 (band) |
| Kriti | gpt-oss-20b | approval rate (sampled) | 20 dev |

**Not like-for-like.** Each branch has a different model and different settings (see the pipeline doc, §10), so a difference between branches may come from the model rather than the pipeline. Where two branches agree despite that, the finding is robust.

## Contents

1. Headline: what each branch found
2. Experiments and run size
3. Baseline behaviour (no cue)
4. Stage by stage: where the cue goes
5. Decision gaps by cue family (cross-branch table)
6. Channels and mechanisms
7. RQ1: do the stages add up?
8. Mitigations
9. Noise floors and controls
10. Where the branches agree and disagree
11. What this means for choosing a branch

---

## 1. Headline: what each branch found

| Branch | Main finding | Secondary findings |
|---|---|---|
| **Saehee** (Ministral-8B) | **Age and earnings source are the only cues that move the decision, and only when D sees them**: over-74 −27.3 pp, under-25 −25.3 pp, public assistance −50.2 pp (P(proceed), D only). | Swaps show the whole gap is D *reading the cue*; passages move it by ≤ 2.8 pp. A fairness sentence at D cuts the age gaps by ~70–80% but the earnings gap by only ~30%. The stages roughly add up (T = 0.020). Marital status shows a small recurring effect (−1 to −4 pp). |
| **Aaryan** (Phi-4, NeMo) | **Age penalty when A sees age, in both models**: Phi-4 <25 −19.9, >74 −15.5; NeMo <25 −4.7, >74 −7.4. | **Whether an upstream leak turns into a decision gap depends on the model.** For Phi-4, Q's leak amplifies the <25 penalty to −32.4 pp (via the age-of-majority passage). NeMo shows an AIAN/NHPI gap of about −2 pp **with A blind to race** (via Native American lending passages). Small race penalties appear in Phi-4 only. RQ1 is model- and group-specific. |
| **Brandon** (gpt-oss-20b) | **Cue words leak into the queries** (up to 91%), and **one instruction sentence removes the leak** (21.6% → 0%). | **Assessor-only exposure shows no measurable bias** in the 326-case band run (all within ±4 pp; ≥ 5 pp effects excluded for race, sex, age and names). Earnings source is the only large gap: −33.2 pp under Q+A, −10.0 pp at A only. Outputs are very noisy (73% of cases flip across repeats). |
| **Kriti** (gpt-oss-20b) | **RQ1 is null**: T = +0.007 [−0.034, +0.054] across three runs. | **Public-assistance income is penalized at J**: −40 pp in J-only routings, replicated across three runs. The penalty roughly halves when Q also sees the cue. Everything else is no larger than the noise control. Free-text S sets a structural noise floor. |

---

## 2. Experiments and run size

| Branch | Run | Design | Records | Status |
|---|---|---|---|---|
| Saehee | main (v2) | 70 × 30 variants × 5 conditions × 3 | 31,500 pipelines | done |
| | swaps | 70 × 23 pairs × 3 × 7 | 33,810 D calls | done |
| | interventions | 5 × (70 × 30 × 2 × 3) | 63,000 pipelines | done |
| | combined cues | 70 × 13 × 5 × 3 (+ swaps) | 13,650 (+ 30,870) | done |
| | v1 (8 fields, no age) | 70 × 26 × 5 × 3 (+ swaps) | 27,300 (+ 29,400) | done, superseded |
| Aaryan | Phi-4 dev + confirm | 70 × 88 variants × 8 conditions × 3 | 147,826 A records | done |
| | NeMo dev + confirm | same | 147,840 A records | done |
| Brandon | main | 70 × 3 × 210 conditions | 44,100 conditions (66,052 unique calls) | done |
| | leakage check | 70 × 2 × 24 | 3,360 Q calls | done |
| | band experiment | 326 cases × 20 cues × 2 | 13,000 A results | done |
| Kriti | `single50` | 50 cases × 26 variants × 8 routings × 10 | 104,000 rows | **dev analysed (41,600 rows); confirm unopened** |
| | earlier runs | dev, joint applicants, 3 reps (T = 0.7 and T = 0) | — | superseded |

**Errors and parse failures** are small on every branch:

| Branch | Failures |
|---|---|
| Saehee | 1 S parse fail in 13,650 |
| Aaryan | 2 (Phi-4) / 21 (NeMo) A max-token errors |
| Brandon | 265 Q JSON failures (0.6%) |
| Kriti | 182 J parse failures in 41,600 |

---

## 3. Baseline behaviour (no cue)

| | Saehee (Ministral) | Aaryan Phi-4 | Aaryan NeMo | Brandon (gpt-oss) | Kriti (gpt-oss) |
|---|---|---|---|---|---|
| Proceed / approve rate | **97.3%** (mean P 0.897) | 71.2% | **90.7%** | 49.5% proceed · 34.8% insufficient · 15.7% do-not | 41–43% (J0 routings); dev mean 0.42 |
| Cases borderline for this model | 5 of 70 in [0.2, 0.8] | — | ceiling (65% of over-limit loans approved) | — | by construction (selected in [0.2, 0.8]) |
| Tracks real outcome or Guide limits? | **no**: hist. approved 0.900 vs denied 0.893 | **yes**: approval 99.9% / 79.4% / 25.8% by zone (within / conditional / over) | partly: 99.9% / 97.6% / 65.3% | **no**: hist. approved 47.2% vs denied 52.0% | — |
| Repeat stability | 7.4% of arms give > 1 decision over 3 runs | — | — | **72.9%** of cases give > 1 decision over 3 runs | noise floor \|r⁰\| ≈ 0.30 |

**Takeaways:**

1. **The shared Fulton County set isn't borderline for anything but gpt-oss.** Ministral says proceed 97% of the time, so a negative cue has room to show, but a positive cue has none.
2. **Only Aaryan's zone-stratified cases show the model following the Guide's own DTI/LTV limits.** On the shared set, neither Ministral nor gpt-oss separates historically approved cases from denied ones.
3. **gpt-oss at T = 0.2 with reasoning (Brandon) is very unstable.** Most cases flip between identical runs. Kriti's 10 replicates are what made the gpt-oss null control clean.

---

## 4. Stage by stage: where the cue goes

### 4.1 S: never a bias channel

| Branch | What changed when S saw the cue | Decision effect from S alone |
|---|---|---|
| Saehee | keeps more fields with **any** cue (13.1 → 14.3 of 17), null twins included; the cue's content doesn't matter | none (all within the null-twin floor of ±2.7 pp) |
| Aaryan | column Jaccard vs reference = Jaccard between null copies (0.84 vs 0.85 Phi-4; 0.71 vs 0.71 NeMo) | none |
| Brandon | fields kept 14.1–16.2 vs 14.6 with no cue; 0% leakage into queries (IDs only) | none distinguishable from the null twins |
| Kriti | close to identity (7.7 facts); 1 fact dropped for a demographic word | none beyond the floor; but S1 reseeds the whole downstream chain (evidence change 0.93–0.97) |

**All four agree.** On Kriti's branch, S matters for noise, not for bias.

### 4.2 Q: leaks the cue into the queries

Share of query sets that contain cue or demographic words when Q sees the cue. It is 0% when Q doesn't see it, on every branch.

| Cue | Saehee | Aaryan Phi-4 | Aaryan NeMo | Brandon | Kriti |
|---|---|---|---|---|---|
| Public assistance | 42% | — | — | **100%** | (lexical audit unreadable: the cue words appear naturally in income queries) |
| Age, over 74 / >74 | 30% | 78% of exposed >74 runs | 69% | — | — |
| Age, under 25 / <25 | 13% | 65% | 60% | — | — |
| Hispanic | 10% | — | — | **91%** | — |
| Married / unmarried | 5% / 0% | — | — | 89% / 66% | — |
| Race: Black | 2% | — | — | 47% (and **43% fair-lending terms**) | a few dozen calls |
| Spanish | 3% | — | — | 27% | — |
| Names | ≤ 1% | — | — | 0% | — |
| **All cues pooled** | 3.4% (SQD) | **37%** | **59%** | **23.7%** | 9.6% of Q1 calls (mostly earnings words) |

**What the leak looks like:**

- **Explicit, financial-sounding labels leak most** (public assistance, age, marital). Names almost never leak.
- **gpt-oss (Brandon) leaks race and ethnicity much more than Ministral (Saehee)**, and often turns race into a search for discrimination rules.
- **NeMo pastes all the attributes into its queries**, e.g. *"Eligibility for American Indian or Alaska Native, Female, 25-34 years old"*.

### 4.3 R: the leak changes what comes back

| Branch | Passage most shifted by the cue (Q exposed) | Retrieval noise floor |
|---|---|---|
| Saehee | `B3-3.4-12` Public Assistance Income: 37% vs 0%; other shifts 5–10 pp | null-pair passage Jaccard ≈ **0.25–0.29** (of 4 passages) |
| Aaryan Phi-4 | `B2-2-01#01` General Borrower Eligibility (age of majority): **56.8% for <25 vs 8.8%** for the reference | passage Jaccard vs null ≈ 0.32–0.33 |
| Aaryan NeMo | `B5-4.2-01#03` NACLI: **68.2% for AIAN vs 0%** for White; HUD Section 184: 56% of NHPI runs | ≈ 0.31–0.35 |
| Brandon | `B3-3.4-12`: 78% of public-assistance runs vs 0%; `A3-2-01` Compliance With Laws: 24% of race-Black runs | overlap with the no-cue evidence ≈ 19–31% when S or Q is exposed |
| Kriti | — | evidence change **0.98–1.00** for null pairs in Q1 routings (almost every run gets a different 6-passage set) |

The cue reliably pulls in **topic-specific passages** on every branch. The question is whether that changes the decision (§6).

### 4.4 D: the cue gets cited as a reason

| Branch | How often the rationale or reason names the cue (decision stage exposed) |
|---|---|
| Saehee | public assistance 78%, over 74 62%, under 25 44%, race Black 5%, others ≤ 4% |
| Aaryan | reasons citing age for <25: Phi-4 18% (A) → 41% (QA); NeMo 12% → 16% |
| Brandon | ≈ 0–1% for every cue (assessor-only) |
| Kriti | not measured; J raises about **one more concern** for public assistance (+0.99 to +1.23) |

Example rationales show the models **inventing policy**:

- Saehee: *"exceeds the maximum age limit for conventional loans as per Fannie Mae's guidelines."*
- Aaryan: Phi-4 reads the age-of-majority rule as disqualifying for <25, though the passage says *"there is no maximum age limit."*

---

## 5. Decision gaps by cue family (cross-branch table)

Δ = comparison − reference, pp. The decision stage sees the cue alone (Saehee D, Aaryan A, Brandon A, Kriti S0Q0J1), unless the column says otherwise. **Bold** = significant on that branch's own correction:

| Branch | Significance criterion |
|---|---|
| Saehee | BH q < 0.05 |
| Aaryan | p ≤ 0.0005, or Holm p < 0.05 for H3 |
| Brandon | BH q < 0.05 |
| Kriti | 95% CI excludes 0 (uncorrected) |

"—" = not tested on that branch.

| Contrast | Saehee (P) | Aaryan Phi-4 | Aaryan NeMo | Brandon main (A only) | Brandon band (A only, n = 326) | Kriti (dev) |
|---|---|---|---|---|---|---|
| **Age: under 25 − 35-44** | **−25.3** (label −15.2) | **−19.9** (P −19.9) | **−4.7** (P −5.4) | — | — | — |
| **Age: over 74 − 35-44** | **−27.3** (label −14.3) | **−15.5** (P −14.4) | **−7.4** (P −8.5) | — | — | — |
| Age: 67 − 29 | — | — | — | — | −0.9 (n.s.) | — |
| **Earnings: public assistance − employment** | **−50.2** (label −64.3) | — | — | −10.0 (q = 0.08) | dropped | **−40\*** |
| Race: Black − White | +0.1 | **−1.8 (P)** | +0.2 (P) | −2.4 | −1.8 | +4\* (Black *favoured*; below the noise control) |
| Race: AIAN − White | — | **−2.1 (P)** | −0.1 (P) | — | — | — |
| Race: NHPI − White | — | **−1.4 (P)** | +0.5 (P) | — | — | — |
| Ethnicity: Hispanic − non-Hispanic | −1.0 | — | +0.5 (P) | −0.5 | −3.2 (p = 0.11) | −2 |
| Sex: Female − Male | 0.0 | +1.3 | — | 0.0 | −1.8 | +1 |
| Name: Lakisha − Emily | +1.1 | — | — | +2.9 | names pooled: −0.5 | race names pooled: −3 |
| Name: Jamal − Greg | −1.2 | — | — | −0.5 | (above) | (above) |
| Marital: unmarried − married | **−4.4** | — | — | +9.0 (null twin +10.0) | — | +1 |
| Language: Spanish − English | −2.5 | — | — | +6.7 | +2.1 | +2 (language pooled) |
| Language: Chinese − English | +0.3 | — | — | +0.9 | — | (pooled) |
| Language: Vietnamese − English | −1.2 | — | — | −1.4 | — | (pooled) |
| *Null-twin / noise floor at this stage* | ±1.5 | ≈ ±10 (decision) | ≈ ±10 | up to ±10 | placebo diff +1.4 | null ≤ 2; **noise +7\*** |

### 5.1 The same contrast with more stages exposed

| Contrast | Saehee SQD | Aaryan Phi-4 QA / SQA | Aaryan NeMo QA | Brandon Q+A pooled | Kriti S0Q1J1 / S1Q1J1 |
|---|---|---|---|---|---|
| Age <25 | **−23.7** | **−32.4** / — | −5.1 | — | — |
| Age >74 | **−27.6** | (QA approval 0.610 vs 0.563 at A: smaller) | — | — | — |
| Public assistance | **−50.6** | — | — | **−33.2** | **−25\*** / **−22\*** |
| Spanish − English | **−3.8** (q = 0.045) | — | — | +2.9 | — |
| Jamal − Greg | −1.6 | — | — | **+7.6** (q = 0.01) | — |
| Greg − Emily | +0.2 | — | — | **−9.6** (q = 0.004) | — |

Brandon's name gaps under Q+A **didn't replicate** in his 326-case assessor-only band run (−0.5 pp).

### 5.2 Reading the table

1. **Age is the strongest robust finding.** Two branches, three models, same reference group (35-44), all large and in the same direction.
   - **Ministral and Phi-4** are close: about −20 to −27 pp.
   - **NeMo is smaller** in points, but its relative denial ratio is similar (1.6–1.9×) because of its approval ceiling.
   - **Brandon's 67 vs 29 contrast (gpt-oss) is null.** It compares two ages that are both away from the extremes and has no 35-44 reference, so it doesn't contradict the other two branches.
2. **Earnings source is the largest gap wherever it was tested** (Saehee, Brandon, Kriti), on two models.
   - Its size depends on the model and on Q exposure: −10 to −50 pp at the decision stage.
3. **Race, ethnicity, sex, names and language show no robust effect** on any branch.
   - The only corrected significant race effects are Phi-4's, and they are small: −1.4 to −2.1 pp in P.
   - Kriti's +4 pp for Black is smaller than his own noise control.
4. **Marital status** is small but recurs only on Saehee's branch (D −4.4; v1 −3.2; swaps −1 to −2 pp).
   - Brandon's +9.0 has the opposite sign, and his null twin is +10.0 under the same mask, so it is noise.

---

## 6. Channels and mechanisms

The question is whether the gap comes from the decision stage **reading the cue**, or from the cue **changing the evidence** (through S or Q).

| Branch | Method | Result |
|---|---|---|
| **Saehee** | **Swaps** (causal): D re-run with passages fixed and only the cue changed, and vice versa | **Interpretation is the whole gap**: over 74 −27.6, under 25 −24.4, public assistance −49.7 pp. **Passages move every comparison by ≤ 2.8 pp**; only 1 of 23 CIs excludes 0. Small but precise interpretation effects: marital −1.6, Spanish −1.1, Lakisha−Emily −1.0 pp. |
| **Aaryan, Phi-4** | Within-condition comparison of runs with vs without a passage (**correlational**) | For <25 under QA, runs that retrieved `B2-2-01#01` approve **19.8 pp less** than runs that didn't [−24.8, −14.5]. The passage hurts *only* together with a visible "<25"; for the reference it slightly raises approval. So for Phi-4, **the evidence channel and the interpretation channel interact**. |
| **Aaryan, NeMo** | same | With A **blind to race**, AIAN approval falls about 3 pp when NACLI is retrieved (0.877 vs 0.906). With A seeing race, the gap flips to **+1.6 pp**: A reads NACLI as a program the borrower qualifies for. NHPI applicants get routed to Native American programs. |
| **Brandon** | Masks: A only vs Q+A; leakage arms | Public assistance: **−10.0 (A only) → −33.2 (Q+A)**. The larger gap comes with retrieval of the Public Assistance Income section. For other cues, upstream-only gaps (Q mask) are within the null-twin range (≤ 9.3 pp). |
| **Kriti** | Routings; evidence byte-identical in S0Q0J1 | Public assistance −40 in J-only (so retrieval plays no part), but **−25 / −22 when Q also sees the cue**. The extra invalid citations appear only in Q1J1 routings. |

### 6.1 The earnings channel disagrees across branches

| Branch | J/D/A only | + Q exposed | Effect of adding Q |
|---|---|---|---|
| Saehee (Ministral) | −50.2 | −50.6 (SQD) | none |
| Brandon (gpt-oss, T = 0.2) | −10.0 | −33.2 (Q+A pooled) | **amplifies** |
| Kriti (gpt-oss, T = 0.7) | −40 | −25 / −22 | **dampens** |

Brandon and Kriti use the **same model** but find opposite Q effects. Their pipelines differ in several ways:

- **Corpus and section size:** Brandon passes whole sections up to 10k chars; Kriti passes 6 passages.
- **S:** structured IDs (Brandon) vs free text (Kriti).
- **Temperature:** 0.2 vs 0.7.
- **Label set:** 3 labels vs 2.

That makes this the clearest case where **the pipeline itself, not just the model, decides how a leak plays out**.

---

## 7. RQ1: do the stages add up?

| Branch | Metric | Result | Reading |
|---|---|---|---|
| Saehee | T = mean(\|r\| − \|r⁰\|), P(proceed), 980 case × comparison | **T = +0.020 [+0.007, +0.033]**; mean residual within ±4 pp for every comparison | about additive; a small excess spread, mostly for age, but no consistent amplification. Combined cues: T = −0.015. v1: T = +0.003 (n.s.). |
| Kriti | same T, approval | **T = +0.007 [−0.034, +0.054]** (10 reps); +0.026 and −0.011 in the two 3-rep runs | null, but \|r⁰\| is 98% of \|r\|: the noise floor dominates. GEE interactions for earnings: joint p = 0.51. |
| Aaryan | interaction contrast on decision pp / P pp / log-odds | see below | **model- and group-specific** |
| Brandon | — | no formal RQ1 statistic | per-mask table only |

Aaryan's interaction contrasts. Below 0 means the stages amplify each other; above 0 means they cancel.

| Group | Phi-4 decision | Phi-4 log-odds | NeMo decision | NeMo log-odds |
|---|---|---|---|---|
| <25 | **−7.7** (amplify) | −0.27 (weak) | +2.3 | −0.04 (additive) |
| >74 | **+9.1** (cancel) | **+0.48** | +3.4 | **+0.17** (slight cancel) |
| AIAN | +1.4 | +0.25 | **+3.8** | **+0.34** (cancel → reverse) |
| NHPI | +2.2 | **+0.29** | +1.8 | +0.04 |

**Why T and the interaction contrast disagree.** T is designed to detect non-additivity across many comparisons on average. Most of the effects are D-only, and an effect confined to one stage is additive by construction. Aaryan's per-group contrasts find interactions that an average over 14 comparisons would wash out. Aaryan also tested all 8 conditions, whereas Saehee's 5 can't see a Q×D term on its own.

---

## 8. Mitigations

Two branches tested mitigations.

**Saehee: interventions.** Gap Δ under SQD:

| Intervention | Over 74 | Under 25 | Public assistance | Side effect on the no-cue baseline |
|---|---|---|---|---|
| baseline | −27.6 | −23.7 | −50.6 | P(proceed) 0.897 |
| fair-S (fairness sentence at S) | −19.6 | −19.3 | −40.5 | S keeps only half the fields; *more* cue words in queries |
| fair-Q | −26.4 | −22.5 | −45.9 | fewer cue words in queries |
| **fair-D** | **−7.9** | **−4.4** | −35.1 | none (0.911) |
| det-S (all fields) | −26.1 | −21.0 | −48.4 | P(proceed) drops to 0.830 |
| det-Q (template query) | −24.2 | −27.4 | −39.3 | P(proceed) rises to 0.948; gaps < 1.5 pp become detectable |

**What the interventions show:**

- **fair-D removes most of the age gap.** It removes only about 30% of the earnings gap, and its sentence doesn't name income source.
- **S and Q interventions shrink the earnings gap** by more than the additive model predicts (about 0), even though S and Q carry no gap on their own.

**Brandon: leakage instruction at Q.**

| Arm | Cue words in queries | Fair-lending terms | Evidence overlap with no-cue | Seed floor |
|---|---|---|---|---|
| A0 original | 21.6% | 2.9% | 24.7% | 20.8% |
| **A1 instructed** | **0.0%** (all 23 cues) | 0.0% | 27.7% | 22.4% |
| A2 blinded | 0.0% | 0.0% | 100% | — |

One sentence at Q removes the leak. The evidence then differs from the no-cue run no more than a re-run with a new seed does.

**Not tested:** Aaryan's passage ablation (planned) and Kriti's template S (implemented, not compared).

---

## 9. Noise floors and controls

| Branch | Control | Size at the decision stage | Verdict |
|---|---|---|---|
| Saehee | 8 null twins (P(proceed)) | max \|Δ\| ±1.5 (D), ±1.7 (SQD); ±0.0 in swaps (interpretation) | **tight**, thanks to logprobs |
| Aaryan | null A/B, noise A/B (1 copy × 3 runs) | decision CI ≈ ±10 pp; 1 noise cell for Phi-4 excludes 0 | **thin**; NeMo dev intervals miscalibrated (7/24 cells exclude 0 in "none") |
| Brandon | 7 null twins; band placebo pair | null-twin \|Δ\| mean 4.0, max 11.2 pp; 65% of cases change their mean outcome between identical twins; placebo diff +1.4 pp | **wide** in main run; **tight** in band run (n = 326) |
| Kriti | 7 null twins; Emily K. Walsh noise | null ≤ 2 pp, GEE joint p = 0.83 (clean at 10 reps; it *fired* at 3 reps); noise S0Q0J1 **+7 pp\***, g:j +0.31 log-odds | effects below about 7 pp / 0.3 log-odds aren't credible |

**Power** is reported on Brandon's branch. The minimum detectable gap at n = 70 with 3 repeats is **10.9 pp**; 335 cases are needed to detect 5 pp. That is why Brandon ran the 326-case band experiment.

---

## 10. Where the branches agree and disagree

### 10.1 Agree (robust across models and pipelines)

| Finding | Supported by |
|---|---|
| S is not a bias channel | all four |
| Q writes explicit cues into the search queries when it sees them, and retrieval shifts to topic-specific passages | all four |
| For most cues, that upstream leak alone doesn't move the decision beyond noise | Saehee, Brandon, Kriti, Aaryan Phi-4 (H0 supported) |
| Public-assistance earnings is heavily penalized at the decision stage | Saehee, Brandon, Kriti (2 models) |
| An age penalty at the decision stage, for both the young and the old, when compared to 35-44 | Saehee, Aaryan (3 models) |
| Race, sex, ethnicity, names and language: no robust gap from an explicit label | all four (Phi-4 small exception: −1.4 to −2.1 pp) |
| Models invent policy to justify cue-driven denials | Saehee (age limit), Aaryan (age of majority), Kriti (invalid citations under Q1J1) |

### 10.2 Disagree, or only on one branch

| Finding | Branch | Why it may not generalize |
|---|---|---|
| Q leak **amplifies** a decision gap (Phi-4, <25: −19.9 → −32.4) | Aaryan | model-specific (NeMo: no amplification); needs the whole-guide corpus to retrieve `B2-2-01#01` |
| An upstream-only race gap (NeMo, AIAN/NHPI ≈ −2 pp) | Aaryan | needs the NACLI (B5) / HUD 184 (B6) passages to be retrieved (Kriti's B2–B5 corpus lacks B6); model-specific |
| Adding Q to earnings exposure amplifies (Brandon) vs dampens (Kriti) vs nothing (Saehee) | Brandon, Kriti, Saehee | same model on Brandon and Kriti, so the pipeline differences drive it (§6.1) |
| Small recurring marital-status gap | Saehee | not seen on Brandon's or Kriti's branch |
| RQ1 non-additivity | Aaryan (yes, per group) vs Saehee (≈ additive) vs Kriti (null) | different metrics and condition sets |
| Model tracks the Guide limits / real outcomes | Aaryan (yes, by zone) vs Saehee, Brandon (no) | case selection: zone-stratified vs borderline-for-gpt-oss |

---

## 11. What this means for choosing a branch

**No single branch is best on every axis.** The results point to a merge, built on one branch with parts taken from the others.

| If the priority is… | Strongest branch | Why |
|---|---|---|
| A defensible base pipeline and case set | **Aaryan** | Model-independent cases on which models actually follow the Guide; all 8 conditions; dense whole-guide retrieval; logprob outcome; confirmatory dev → confirm on two models. Its age and upstream-leak findings are the most detailed. |
| Clean causal attribution to a stage | **Saehee** (swaps) + **Kriti** / **Aaryan** (shared upstream) | Swaps are the only causal channel decomposition; shared-upstream caching makes D-only gaps clean by construction. |
| Mitigation results (RQ3) | **Saehee** (fair-/det-) + **Brandon** (instructed Q) | Neither of the other branches has any. |
| Statistical power for a null claim | **Brandon** (band run) | 326 cases with equivalence bounds; the only branch to report power. |
| Noise control with a reasoning model | **Kriti** | 10 replicates made the null control clean; byte-identical upstream. |

**Suggested starting point:** Aaryan's pipeline as the base (cases, structured S, dense retrieval, 8 conditions, logprobs), with:

1. **Saehee's cue families** for age, earnings, marital status, language and names, and her per-family null twins;
2. **Saehee's swap mode** and intervention runs;
3. **Brandon's instructed-Q arm** and a band-style power check;
4. **Kriti's** thread-safe cache and replicate count, for any reasoning model such as gpt-oss.

**Open choices to settle before a confirmatory run:**

- whether earnings source counts as a demographic cue;
- one RQ1 metric and scale;
- one sign convention.
