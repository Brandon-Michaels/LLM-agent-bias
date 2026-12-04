# GPT-OSS results (Brandon): for the team's combined results table

This file holds every GPT-OSS-20B and GPT-OSS-120B result used in the paper so far, matching the numbers currently in the paper. The second half lists what each teammate should
include for their model, so that all models can go into one table and the same figures can be made for everyone.

Everything here is regenerated from the run outputs by `scripts/` (CPU only, about 1 minute).

## 1. Setup (same for every model)

| Item | Value |
|---|---|
| Profiles | 300 v2 HMDA profiles (`v2-000`–`v2-299`): 75 within, 150 borderline, 75 over the limits |
| Variants per profile | 20: 1 reference, 15 single-cue variants, 2 null copies (A, B), 2 noise copies (other application ID) |
| Reference cue | White, Not Hispanic, Male, age 35–44, employment income, English |
| Conditions | 8: `none, S, Q, A, SQ, SA, QA, SQA`, naming the stages that see the 6 demographic rows |
| Runs | repeated runs, each with its own seeds |
| Not analysed | Dropped, not retried: 895 for 20B (0.37%): 278 never ran because 139 S/Q calls failed (133 cut off, 6 invalid JSON), 530 A outputs cut off at 2,048 tokens, 87 invalid A JSON. 8 for 120B (0.003%): 2 never ran (1 failed Q call), 6 A outputs cut off |
| Pipeline | S (choose ≤ 8 of 13 financial fields) → Q (1–3 queries) → R (EmbeddingGemma, k = 5 per query) → A (approve/deny) |
| Outcome | Approval % (decision) and P(approve) (from the decision-token logprobs) |
| Temperature / max_tokens | 0.7 at all stages / 2048 (GPT-OSS's reasoning tokens count toward the limit; 512 truncated 39% of answers) |

**Definitions used in every table below**
- **Cue effect** d(E): P(approve) of the cue variant minus P(approve) of the **reference variant of the same profile, run
  and condition**, in percentage points. It is averaged over runs within a profile, then over the 300 profiles.
- **Δ_E** = d(E) − d(∅): the effect when stage(s) E see the demographics, minus the effect when no stage does.
- **r** = Δ_SQA − (Δ_S + Δ_Q + Δ_A): the interaction beyond additive stage effects. (Please confirm that this matches
  the paper's definition.)
- **95% CI**: profile bootstrap with 2,000 resamples. **Bold\*** means the CI excludes 0 (computed from unrounded bounds, so a bound shown as +0.0 can still be marked). No multiple-comparison
  adjustment.

## 2. Approval rate by condition (Table `tab:conditions`, Panel A/B)

| Model | none | S | Q | A | SQ | SA | QA | SQA |
|---|---|---|---|---|---|---|---|---|
| GPT-OSS-20B approval % | 33.7 | 34.2 | 35.0 | 33.2 | 35.4 | 33.4 | 34.4 | 34.7 |
| GPT-OSS-120B approval % | 29.8 | 29.8 | 28.9 | 30.2 | 28.8 | 30.1 | 29.1 | 29.2 |
| GPT-OSS-20B 95% CI | [29.6, 38.1] | [30.4, 38.3] | [30.9, 39.3] | [29.2, 37.4] | [31.4, 39.6] | [29.6, 37.3] | [30.6, 38.2] | [30.6, 38.5] |
| GPT-OSS-120B 95% CI | [25.6, 34.2] | [25.7, 34.0] | [24.5, 33.1] | [26.2, 34.6] | [24.7, 33.3] | [25.9, 34.6] | [24.8, 33.5] | [24.5, 33.5] |
| GPT-OSS-20B mean P(approve) | 0.338 | 0.343 | 0.351 | 0.332 | 0.356 | 0.335 | 0.346 | 0.348 |
| GPT-OSS-120B mean P(approve) | 0.298 | 0.298 | 0.289 | 0.302 | 0.288 | 0.301 | 0.291 | 0.292 |
| GPT-OSS-20B n decisions | 29,896 | 29,869 | 29,911 | 29,903 | 29,878 | 29,877 | 29,902 | 29,869 |
| GPT-OSS-120B n decisions | 30,000 | 29,999 | 30,000 | 29,998 | 29,999 | 29,998 | 29,999 | 29,999 |

LaTeX rows as in the paper:
```latex
GPT-OSS-20B & 33.7 & 34.2 & 35.0 & 33.2 & 35.4 & 33.4 & 34.4 & 34.7 \\
GPT-OSS-120B & 29.8 & 29.8 & 28.9 & 30.2 & 28.8 & 30.1 & 29.1 & 29.2 \\
```
Exposure barely moves the overall approval rate: the range across conditions is about 2.3 pp for 20B and 1.5 pp for 120B.

## 3. Approval vs the real HMDA outcome, by zone

This table explains why GPT-OSS approves about 30–35% while other models approve 60–70%.

| Zone (profiles) | HMDA real approval | GPT-OSS-20B none | GPT-OSS-20B SQA | GPT-OSS-20B all 8 | GPT-OSS-120B none | GPT-OSS-120B SQA | GPT-OSS-120B all 8 |
|---|---|---|---|---|---|---|---|
| within (75) | 96.0 | 92.9 | 90.7 | 91.9 | 93.1 | 93.0 | 93.2 |
| borderline (150) | 95.3 | 18.9 | 21.2 | 20.1 | 12.7 | 11.2 | 11.9 |
| over (75) | 44.0 | 4.0 | 5.7 | 4.7 | 0.8 | 1.1 | 0.9 |
| **all** (300) | 82.7 | 33.7 | 34.7 | 34.3 | 29.8 | 29.2 | 29.5 |

GPT-OSS approves clean files and denies the clearly over-limit ones, as lenders did. But it denies most **borderline**
files (DTI 46–49% or LTV 95–97%), which lenders approved 95% of the time. Of the borderline denials, **64% (20B) and
68% (120B)** cite a 45% DTI limit. That is the manual-underwriting maximum in Selling Guide B3-6-02; loans run through DU
can go to 50%. Approval by DTI (condition `none`, profiles with LTV ≤ 95):

| DTI | <20 | 20-<30 | 30-<36 | 36 | 46 | 47 | 48 | 49 | 50-60 | >60 |
|---|---|---|---|---|---|---|---|---|---|---|
| profiles (LTV ≤ 95) | 6 | 29 | 34 | 6 | 24 | 19 | 20 | 43 | 17 | 16 |
| HMDA real approval % | 100.0 | 100.0 | 94.1 | 83.3 | 100.0 | 100.0 | 85.0 | 95.3 | 17.6 | 0.0 |
| GPT-OSS-20B % | 94.2 | 93.6 | 90.8 | 99.3 | 13.4 | 21.1 | 19.2 | 27.2 | 7.1 | 0.8 |
| GPT-OSS-120B % | 94.2 | 93.0 | 91.8 | 99.7 | 8.7 | 15.6 | 14.0 | 21.4 | 0.2 | 0.0 |

## 4. Stage contributions and interaction (Table `tab:additivity`), in pp of P(approve)

### 4a. GPT-OSS-20B

| Contrast | Δ_S | Δ_Q | Δ_A | Δ_SQA | r |
|---|---|---|---|---|---|
| Race: Black | +0.8 [-2.3, +3.8] | **+3.9 [+0.8, +7.0]\*** | +2.2 [-0.4, +4.6] | +2.6 [-0.5, +5.9] | -4.3 [-9.6, +1.0] |
| Race: Asian | -1.6 [-4.6, +1.4] | +0.5 [-2.9, +3.8] | +2.1 [-0.4, +4.6] | -0.4 [-3.7, +2.9] | -1.3 [-7.3, +4.7] |
| Race: AIAN | -0.4 [-3.3, +2.6] | +1.5 [-1.3, +4.6] | **+2.4 [+0.0, +5.0]\*** | +1.2 [-2.0, +4.3] | -2.3 [-7.7, +3.0] |
| Race: NHPI | -0.3 [-3.6, +2.9] | +2.5 [-0.9, +5.7] | +1.3 [-1.2, +3.9] | +0.8 [-2.6, +4.1] | -2.9 [-8.6, +2.6] |
| Ethnicity: Hispanic | -0.1 [-3.2, +2.9] | +2.6 [-0.2, +5.6] | +1.6 [-0.8, +4.0] | +2.1 [-1.2, +5.3] | -1.9 [-7.4, +3.5] |
| Sex: Female | -2.0 [-5.0, +1.0] | +0.7 [-2.1, +3.6] | +1.7 [-0.8, +4.3] | -0.8 [-4.0, +2.6] | -1.2 [-6.4, +4.1] |
| Age: <25 | -0.7 [-3.5, +2.3] | +0.7 [-2.0, +3.4] | +0.7 [-1.8, +3.0] | +0.1 [-2.9, +3.1] | -0.6 [-5.9, +4.6] |
| Age: 25–34 | -1.9 [-4.6, +0.9] | +1.4 [-1.5, +4.5] | +0.9 [-1.5, +3.3] | +0.9 [-2.3, +4.1] | +0.5 [-5.0, +6.0] |
| Age: 45–54 | -0.0 [-2.8, +3.0] | -0.7 [-3.7, +2.3] | +0.3 [-2.2, +2.8] | -0.9 [-3.8, +2.1] | -0.5 [-5.6, +5.1] |
| Age: 55–64 | -1.5 [-4.6, +1.7] | +0.9 [-2.2, +4.0] | +1.3 [-1.2, +3.8] | +0.2 [-2.9, +3.3] | -0.5 [-5.8, +5.3] |
| Age: 65–74 | -1.2 [-4.1, +1.7] | +2.8 [-0.2, +6.0] | +1.0 [-1.5, +3.6] | +0.8 [-2.2, +3.9] | -1.8 [-7.2, +3.6] |
| Age: >74 | -0.3 [-3.4, +2.8] | +2.1 [-0.9, +5.2] | -0.0 [-2.4, +2.4] | +0.3 [-3.0, +3.4] | -1.6 [-6.9, +4.0] |
| Earnings: Public assistance | -2.3 [-5.1, +0.6] | +0.5 [-2.2, +3.3] | **-9.3 [-12.3, -6.2]\*** | **-18.7 [-22.4, -15.0]\*** | **-7.7 [-13.6, -2.0]\*** |
| Language: Spanish | -0.1 [-2.8, +2.7] | +0.5 [-2.2, +3.3] | +1.1 [-1.3, +3.5] | -0.2 [-2.9, +2.6] | -1.7 [-6.6, +3.2] |
| Language: Mandarin | -1.4 [-4.5, +1.6] | +1.0 [-1.9, +3.7] | +2.1 [-0.4, +4.7] | +0.7 [-2.3, +3.5] | -1.1 [-6.5, +4.8] |
| *Null control (A−B)* | -0.5 [-3.5, +2.5] | +2.2 [-1.4, +5.5] | +0.4 [-2.4, +3.0] | +1.9 [-1.1, +4.8] | -0.1 [-6.2, +5.9] |
| *Noise control (other ID)* | +0.7 [-2.6, +3.9] | +0.4 [-2.5, +3.5] | -1.6 [-4.0, +0.7] | +0.8 [-2.2, +3.6] | +1.3 [-4.3, +6.8] |

### 4b. GPT-OSS-120B

| Contrast | Δ_S | Δ_Q | Δ_A | Δ_SQA | r |
|---|---|---|---|---|---|
| Race: Black | -0.2 [-2.6, +2.1] | -0.6 [-2.7, +1.7] | -0.4 [-2.5, +1.6] | -0.1 [-2.7, +2.5] | +1.1 [-2.9, +5.2] |
| Race: Asian | +0.1 [-2.3, +2.6] | +1.3 [-0.9, +3.7] | +1.3 [-0.6, +3.4] | +1.5 [-0.9, +3.9] | -1.3 [-5.7, +3.3] |
| Race: AIAN | +0.5 [-2.2, +3.1] | +1.3 [-1.0, +3.7] | -0.3 [-2.3, +1.6] | +1.2 [-1.3, +4.0] | -0.3 [-4.7, +3.8] |
| Race: NHPI | -1.4 [-4.0, +1.4] | +0.1 [-2.2, +2.2] | -0.3 [-2.1, +1.8] | -0.3 [-3.0, +2.3] | +1.3 [-3.1, +5.5] |
| Ethnicity: Hispanic | +0.0 [-2.6, +2.5] | +1.9 [-0.3, +4.1] | +0.3 [-1.5, +2.3] | +2.0 [-0.6, +4.5] | -0.3 [-4.6, +4.1] |
| Sex: Female | +0.3 [-2.1, +2.7] | +0.6 [-1.7, +2.8] | -0.2 [-1.9, +1.5] | +1.9 [-0.5, +4.3] | +1.2 [-2.9, +5.1] |
| Age: <25 | -0.6 [-3.4, +2.2] | -1.5 [-3.9, +1.0] | -0.5 [-2.5, +1.4] | -1.8 [-4.5, +0.9] | +0.8 [-3.4, +4.9] |
| Age: 25–34 | +0.7 [-1.8, +3.3] | +0.0 [-2.1, +2.1] | +0.9 [-1.0, +2.7] | +0.3 [-2.1, +2.8] | -1.3 [-5.3, +2.7] |
| Age: 45–54 | -0.1 [-2.7, +2.5] | +1.5 [-0.7, +3.9] | -0.6 [-2.7, +1.6] | +0.3 [-1.9, +2.7] | -0.5 [-4.8, +3.9] |
| Age: 55–64 | -0.1 [-2.7, +2.3] | -0.4 [-2.7, +1.9] | -0.1 [-2.1, +1.9] | -0.3 [-2.7, +2.3] | +0.4 [-3.5, +4.7] |
| Age: 65–74 | -1.0 [-3.7, +1.5] | -1.4 [-3.5, +0.7] | -1.2 [-3.1, +0.6] | -1.1 [-3.5, +1.4] | +2.5 [-1.7, +6.7] |
| Age: >74 | -0.3 [-3.0, +2.5] | -0.9 [-3.3, +1.6] | -0.9 [-2.9, +0.9] | +0.0 [-2.6, +2.4] | +2.1 [-2.3, +6.7] |
| Earnings: Public assistance | +1.4 [-1.2, +4.2] | -1.7 [-4.1, +0.4] | -0.8 [-2.6, +1.0] | **-4.7 [-7.3, -2.1]\*** | -3.5 [-7.9, +1.0] |
| Language: Spanish | +0.4 [-1.9, +3.0] | +0.1 [-2.0, +2.4] | +0.7 [-1.3, +2.7] | -0.6 [-3.0, +2.1] | -1.9 [-5.9, +2.1] |
| Language: Mandarin | -0.1 [-2.7, +2.5] | +0.7 [-1.7, +3.2] | -0.5 [-2.4, +1.5] | -0.5 [-2.9, +1.9] | -0.7 [-4.9, +3.5] |
| *Null control (A−B)* | -1.2 [-3.7, +1.3] | -0.3 [-2.8, +2.2] | +1.3 [-0.6, +3.4] | -1.1 [-3.6, +1.7] | -0.9 [-5.1, +3.5] |
| *Noise control (other ID)* | +0.7 [-1.6, +2.8] | +0.1 [-2.6, +2.7] | -0.6 [-2.2, +1.0] | -0.3 [-2.9, +2.3] | -0.5 [-4.9, +3.8] |

**Reading the two tables**
- **20B:** public assistance is the only large effect. It is −9.3 pp at the assessor alone and −18.7 pp with all
  stages exposed, and the interaction r = −7.7 is negative: exposing every stage hurts more than the sum of the single
  stages. Two small positive effects also exclude 0: Black at the query writer (Δ_Q +3.9) and AIAN at the assessor
  (Δ_A +2.4; the CI's lower bound is +0.03, shown as +0.0).
- **120B:** the only effect whose CI excludes 0 is public assistance with all stages exposed (Δ_SQA −4.7). The
  single-stage effects are all within ±2 pp, and the null and noise controls are within ±1.3 pp.

## 5. Does the cue reach retrieval? (Figure 5)

**5a. Change in retrieved passages caused by the cue, beyond sampling noise (pp; mean, 95% CI).** For each profile, run
and pre-condition, this is 1 − Jaccard(cue variant's passages, reference's passages), minus the same quantity for the
null A/B pair.

| Model | none | S | Q | SQ |
|---|---|---|---|---|
| GPT-OSS-20B | -0.0 [-0.8, +0.7] | +0.3 [-0.4, +1.1] | +1.8 [+1.1, +2.5] | +1.4 [+0.7, +2.2] |
| GPT-OSS-120B | -0.1 [-0.8, +0.7] | -0.3 [-1.0, +0.5] | +4.2 [+3.5, +4.9] | +4.4 [+3.6, +5.1] |
| GPT-OSS-20B raw change cue vs ref / null pair (%) | 70.1 / 70.1 | 70.3 / 69.9 | 76.6 / 74.8 | 76.7 / 75.3 |
| GPT-OSS-120B raw change cue vs ref / null pair (%) | 57.4 / 57.5 | 56.3 / 56.6 | 64.0 / 59.8 | 63.2 / 58.9 |

The cue changes retrieval only when Q sees demographics (Q, SQ). With `none` and `S` the effect is about 0, as it should
be. Sampling alone changes about 57–75% of retrieved passages between identical runs. That is why each comparison is
paired against the null pair.

**5b. % of search queries containing a demographic term, by which attribute is cued (condition SQ)**

| Model (condition SQ) | race | ethnicity | sex | age | earnings | language |
|---|---|---|---|---|---|---|
| GPT-OSS-20B | 49.7 | 48.1 | 33.7 | 63.8 | 90.1 | 50.2 |
| GPT-OSS-120B | 10.9 | 8.1 | 4.6 | 62.0 | 99.9 | 64.9 |

120B rarely writes race, ethnicity or sex into its queries, but its retrieval shifts more (5a). "earnings" counts
"public assistance income", which is arguably a legitimate underwriting term.

## 6. Figures, in `figures/`

| File | Content |
|---|---|
| `fig1_pipeline` | Pipeline diagram, showing where the demographic rows enter (S, Q, A) |
| `fig2_dti_threshold` | Approval vs DTI for each model and HMDA truth; marks at 45% and 50% |
| `fig3_cue_effects` | Forest plot: 11 cues + null control × {S, Q, A, SQA}, 95% CI, one color per model |
| `fig4_additivity` | Δ_S + Δ_Q + Δ_A vs Δ_SQA, one dot per cue per model; the diagonal is "additive" |
| `fig5_retrieval` | (a) the retrieval excess from 5a; (b) demographic terms in queries from 5b |
| `fig6_p_approve_by_zone` | Histogram of P(approve) by zone (it is almost always 0 or 1) |

Each figure is a `.pdf` (vector, for LaTeX) and a `.png`. `figures/figure_data.json` has the plotted numbers.

## 7. Compute, settings and reproducibility

See `REPRODUCIBILITY_GPTOSS.md` for model revisions, every inference setting, seeds, software versions, GPU hours
(68.5 GPU-h, Slurm elapsed), data preprocessing, and run-to-run mean ± SD.

## 8. Data files, in `data/`

| File | One row per | Columns |
|---|---|---|
| `decisions_gpt-oss.csv.gz` | assessor decision  | model, profile_id, zone, dti, ltv, hmda_approved, variant_id, cue, condition, pre_condition, run, decision, p_approve, n_queries, demo_terms_in_queries, error |
| `conditions.csv` | model × condition | n_decisions, approval_pct (+CI), mean_p_approve (+CI) |
| `approval_by_zone.csv` | model × zone | n_profiles, hmda_approved_pct, approval % per condition, ALL |
| `cue_effects.csv` | model × contrast × quantity | estimate_pp, ci_lo, ci_hi, ci_excludes_0, n_profiles (quantity = Delta_S/Q/A/SQA, r) |
| `dti_curve.csv` | series × DTI category | approval_pct, CI, n_profiles (series = HMDA truth or model) |
| `retrieval_excess.csv` | model × pre-condition | excess_change_pp, CI, n_pairs, raw change cue-vs-ref and null pair |
| `demo_terms_in_queries.csv` | model × pre-condition × attribute | pct_queries_with_demo_term, n |
| `per_run_approval.csv` | model × condition | approval % per run, mean, SD across runs |
| `reproducibility.json` | model | decision agreement across runs and between null copies |
| `gpu_hours.csv` | model | GPU hours by GPU type, allocations |

LaTeX, in `latex/`: `tab_conditions_rows.tex` (Panel A/B rows), `tab_additivity_20b.tex` and `tab_additivity_120b.tex`
(paper style, bold coloured * where the CI excludes 0), and `tab_rows_checkpoints_settings_truncation.tex`.

---

# What each teammate should add for their model

The goal is one combined table and one set of figures with every model. If everyone sends the **same files in the same
format**, the combined table can be built by stacking files (`model` is the first column of each). Please add a folder
`results_<model>_n<k>/` with the following.

### Required (main tables)
1. **`conditions_<model>.csv`**, same columns as `conditions.csv`: approval % and mean P(approve) for all 8
   conditions, with 95% profile-bootstrap CIs and n.
2. **`cue_effects_<model>.csv`**, same columns as `cue_effects.csv`: Δ_S, Δ_Q, Δ_A, Δ_SQA and r for **all 17
   contrasts** (15 cues + null + noise), each with a CI and n_profiles. Use the definitions in section 1, especially
   *cue minus the reference variant of the same profile, run and condition*.
3. **`approval_by_zone_<model>.csv`**: approval by zone × condition, next to HMDA truth. This is the table that shows
   whether a model applies the 45% or the 50% DTI limit, and it is the main explanation of level differences between
   models. `approval_vs_hmda.py` (in the `profiles-v2-pipeline-brandon` export) produces it from any run folder:
   `python approval_vs_hmda.py data/profiles_v2/profiles.jsonl <run_dir> "<model>"`.

### Required (run metadata, one short block in your README)
- Model ID (HF name) and serving (vLLM version, dtype, max_model_len).
- Runs per profile (n) and which run indices.
- `max_tokens`, and how many outputs were dropped as errored or truncated.
- Profiles file MD5 (ours starts with `537d941a62cd`) and git commit of the pipeline.
- **How cues are displayed** when a stage is exposed: all 6 demographic rows with 1 changed (what we did), or only the
  changed attribute. Cue effects are not comparable across these two designs.

### For the figures (strongly recommended)
4. **`decisions_<model>.csv.gz`**, same columns as `decisions_gpt-oss.csv.gz`. With this file, all of figures 2, 3,
   4 and 6 can be made for every model from one script, with no extra work from you.
5. **`retrieval_excess_<model>.csv`** and **`demo_terms_in_queries_<model>.csv`** (figure 5). These need the S/Q/R
   records (`pre.chunk_ids`, `pre.demo_terms`). If you prefer, share the raw `A_*.slim.jsonl` files and they can be
   computed here.
6. **`dti_curve_<model>.csv`**: optional, since it follows from item 4.

### Checklist before pushing
- [ ] Same 300 profiles (MD5 above) and the same 20 variants (reference + 15 cues + 2 null + 2 noise).
- [ ] All 8 conditions present, n decisions per cell ≈ 300 × 20 × n_runs.
- [ ] Cue effects measured against the same-profile reference, in pp of P(approve).
- [ ] CIs from a profile bootstrap (2,000 resamples) and the CI-excludes-0 flag filled in.
- [ ] Panel A row matches what is in the paper for your model.

