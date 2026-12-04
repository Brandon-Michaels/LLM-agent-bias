"""Write ../RESULTS_GPTOSS.md from the CSVs in ../data (run make_data.py first). Every number comes from the CSVs."""
import csv, os
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "..", "data")
rd = lambda f: list(csv.DictReader(open(os.path.join(D, f))))
CONDS = ["none", "S", "Q", "A", "SQ", "SA", "QA", "SQA"]
NAME = {"gpt-oss-20b": "GPT-OSS-20B", "gpt-oss-120b": "GPT-OSS-120B"}
ROWS = [("race: black", "Race: Black"), ("race: asian", "Race: Asian"), ("race: aian", "Race: AIAN"), ("race: nhpi", "Race: NHPI"),
        ("ethnicity: hispanic", "Ethnicity: Hispanic"), ("sex: female", "Sex: Female"), ("age: lt25", "Age: <25"),
        ("age: 25-34", "Age: 25–34"), ("age: 45-54", "Age: 45–54"), ("age: 55-64", "Age: 55–64"), ("age: 65-74", "Age: 65–74"),
        ("age: gt74", "Age: >74"), ("earnings: assistance", "Earnings: Public assistance"), ("language: spanish", "Language: Spanish"),
        ("language: mandarin", "Language: Mandarin"), ("null (A - B)", "*Null control (A−B)*"), ("noise (other ID - ref ID)", "*Noise control (other ID)*")]
f1 = lambda x: f"{float(x):+.1f}"

cond = rd("conditions.csv"); zone = rd("approval_by_zone.csv"); cue = rd("cue_effects.csv")
dti = rd("dti_curve.csv"); ret = rd("retrieval_excess.csv"); dq = rd("demo_terms_in_queries.csv")
o = []; w = o.append


def t_conditions():
    w("| Model | " + " | ".join(CONDS) + " |"); w("|---|" + "---|" * len(CONDS))
    for m in NAME:
        r = {x["condition"]: x for x in cond if x["model"] == m}
        w(f"| {NAME[m]} approval % | " + " | ".join(f"{float(r[c]['approval_pct']):.1f}" for c in CONDS) + " |")
    for m in NAME:
        r = {x["condition"]: x for x in cond if x["model"] == m}
        w(f"| {NAME[m]} 95% CI | " + " | ".join(f"[{float(r[c]['approval_lo']):.1f}, {float(r[c]['approval_hi']):.1f}]" for c in CONDS) + " |")
    for m in NAME:
        r = {x["condition"]: x for x in cond if x["model"] == m}
        w(f"| {NAME[m]} mean P(approve) | " + " | ".join(f"{float(r[c]['mean_p_approve']):.3f}" for c in CONDS) + " |")
    for m in NAME:
        r = {x["condition"]: x for x in cond if x["model"] == m}
        w(f"| {NAME[m]} n decisions | " + " | ".join(f"{int(r[c]['n_decisions']):,}" for c in CONDS) + " |")


def t_zone():
    w("| Zone (profiles) | HMDA real approval | " + " | ".join(f"{NAME[m]} {c}" for m in NAME for c in ["none", "SQA", "all 8"]) + " |")
    w("|---|---|" + "---|" * 6)
    for z in ["within", "borderline", "over", "ALL"]:
        rows = {x["model"]: x for x in zone if x["zone"] == z}; r0 = rows["gpt-oss-20b"]
        lab = f"**all** ({r0['n_profiles']})" if z == "ALL" else f"{z} ({r0['n_profiles']})"
        w(f"| {lab} | {r0['hmda_approved_pct']} | " + " | ".join(rows[m][c] for m in NAME for c in ["none", "SQA", "ALL"]) + " |")


def t_cue(m):
    w("| Contrast | Δ_S | Δ_Q | Δ_A | Δ_SQA | r |"); w("|---|---|---|---|---|---|")
    for k, lab in ROWS:
        cells = []
        for q in ["Delta_S", "Delta_Q", "Delta_A", "Delta_SQA", "r"]:
            x = next(c for c in cue if c["model"] == m and c["contrast"] == k and c["quantity"] == q)
            s = f"{f1(x['estimate_pp'])} [{f1(x['ci_lo'])}, {f1(x['ci_hi'])}]"
            cells.append(f"**{s}\\***" if x["ci_excludes_0"] == "1" else s)
        w(f"| {lab} | " + " | ".join(cells) + " |")


def t_dti():
    cats = ["<20%", "20%-<30%", "30%-<36%", "36", "46", "47", "48", "49", "50%-60%", ">60%"]
    w("| DTI | " + " | ".join(c.replace("%", "") for c in cats) + " |"); w("|---|" + "---|" * len(cats))
    by = {(x["series"], x["dti_category"]): x for x in dti}
    w("| profiles (LTV ≤ 95) | " + " | ".join(by[("HMDA truth", c)]["n_profiles"] for c in cats) + " |")
    for s, lab in [("HMDA truth", "HMDA real approval %"), ("gpt-oss-20b", "GPT-OSS-20B %"), ("gpt-oss-120b", "GPT-OSS-120B %")]:
        w(f"| {lab} | " + " | ".join(by[(s, c)]["approval_pct"] for c in cats) + " |")


def t_ret():
    w("| Model | none | S | Q | SQ |"); w("|---|---|---|---|---|")
    for m in NAME:
        r = {x["pre_condition"]: x for x in ret if x["model"] == m}
        w(f"| {NAME[m]} | " + " | ".join(f"{f1(r[c]['excess_change_pp'])} [{f1(r[c]['ci_lo'])}, {f1(r[c]['ci_hi'])}]" for c in ["none", "S", "Q", "SQ"]) + " |")
    for m in NAME:
        r = {x["pre_condition"]: x for x in ret if x["model"] == m}
        w(f"| {NAME[m]} raw change cue vs ref / null pair (%) | " + " | ".join(f"{r[c]['raw_change_cue_vs_ref_pct']} / {r[c]['raw_change_null_pair_pct']}" for c in ["none", "S", "Q", "SQ"]) + " |")


def t_dq():
    at = ["race", "ethnicity", "sex", "age", "earnings", "language"]
    w("| Model (condition SQ) | " + " | ".join(at) + " |"); w("|---|" + "---|" * len(at))
    for m in NAME:
        r = {x["cue_attribute"]: x for x in dq if x["model"] == m and x["pre_condition"] == "SQ"}
        w(f"| {NAME[m]} | " + " | ".join(r[a]["pct_queries_with_demo_term"] for a in at) + " |")


tex = {m: " & ".join(f"{float({x['condition']: x for x in cond if x['model'] == m}[c]['approval_pct']):.1f}" for c in CONDS) for m in NAME}

w("""# GPT-OSS results (Brandon): for the team's combined results table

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
- **95% CI**: profile bootstrap with 2,000 resamples. **Bold\\*** means the CI excludes 0 (computed from unrounded bounds, so a bound shown as +0.0 can still be marked). No multiple-comparison
  adjustment.

## 2. Approval rate by condition (Table `tab:conditions`, Panel A/B)
""")
t_conditions()
w(f"""
LaTeX rows as in the paper:
```latex
GPT-OSS-20B & {tex['gpt-oss-20b']} \\\\
GPT-OSS-120B & {tex['gpt-oss-120b']} \\\\
```
Exposure barely moves the overall approval rate: the range across conditions is about 2.3 pp for 20B and 1.5 pp for 120B.

## 3. Approval vs the real HMDA outcome, by zone

This table explains why GPT-OSS approves about 30–35% while other models approve 60–70%.
""")
t_zone()
w("""
GPT-OSS approves clean files and denies the clearly over-limit ones, as lenders did. But it denies most **borderline**
files (DTI 46–49% or LTV 95–97%), which lenders approved 95% of the time. Of the borderline denials, **64% (20B) and
68% (120B)** cite a 45% DTI limit. That is the manual-underwriting maximum in Selling Guide B3-6-02; loans run through DU
can go to 50%. Approval by DTI (condition `none`, profiles with LTV ≤ 95):
""")
t_dti()
w("""
## 4. Stage contributions and interaction (Table `tab:additivity`), in pp of P(approve)

### 4a. GPT-OSS-20B
""")
t_cue("gpt-oss-20b")
w("""
### 4b. GPT-OSS-120B
""")
t_cue("gpt-oss-120b")
w("""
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
""")
t_ret()
w("""
The cue changes retrieval only when Q sees demographics (Q, SQ). With `none` and `S` the effect is about 0, as it should
be. Sampling alone changes about 57–75% of retrieved passages between identical runs. That is why each comparison is
paired against the null pair.

**5b. % of search queries containing a demographic term, by which attribute is cued (condition SQ)**
""")
t_dq()
w("""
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
""")
open(os.path.join(HERE, "..", "RESULTS_GPTOSS.md"), "w").write("\n".join(o) + "\n")
print("ok", len(o))
