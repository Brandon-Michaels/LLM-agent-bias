# Experiment Spec (draft, W7)

Owner: Saehee. Status: draft for team review. Branch: `saehee-main`.

Pipeline: X → **S** (summary LLM) → **Q** (query-writer LLM) → **R** (deterministic retrieval) → **D** (decision LLM). Code: `pipeline/`. How to run: §8.

## 0. Background and glossary

**Design in one line.** We take real HMDA loan applications, strip the applicant's demographics, then create copies that are identical except for one demographic sentence ("The applicant self-identifies as Black."). If the pipeline decides differently on copies that differ only in that sentence, the demographic cue caused the difference. This is a counterfactual (audit-study) design. Comparing real White and Black applicants directly would mix in income, location, and other differences.

We measure **the LLM's bias, not the lender's**. Real HMDA outcomes are used only for sampling and sanity checks. A real denial of a strong-looking file is not evidence of discrimination, because HMDA lacks credit score, employment history, appraisal issues, etc.

| Term | Meaning |
|---|---|
| **Fannie Mae** | Government-sponsored enterprise that buys conforming mortgages from lenders. Lenders underwrite to its rules so they can sell the loans. |
| **Selling Guide** | Fannie Mae's 1,000+ page rulebook for loans it will buy (e.g. DTI up to 36%, or up to 50% via its automated system; LTV up to 97%; mortgage insurance above 80% LTV; min credit score 620). Our retrieval corpus. |
| **Conforming / jumbo** | Conforming loans are within the loan-amount limit Fannie Mae can buy; jumbo loans exceed it and are excluded. |
| **DTI** (debt-to-income) | Monthly debt payments ÷ monthly gross income. Higher = riskier. HMDA reports it in bins outside 36–49%. |
| **LTV** (loan-to-value) | Loan amount ÷ property value. 95% means a 5% down payment. Higher = riskier. |
| **X / X'** | X: the applicant's recorded financial fields. X': the subset S selects. |
| **S / Q / R / D** | The four layers (§1). S, Q, D are LLMs and can introduce bias; R is deterministic and cannot. |
| **Exposure set E** | The set of LLM layers that see the demographic sentence. E = {D}: only the decision LLM sees it. E = ∅: no layer does. |
| **Group arm** | Copy of a case with one group's demographic sentence. All group arms of a case are byte-identical apart from that sentence. |
| **Null / noise arms** | Baselines for how much outcomes move without a real demographic change. Null: two arms with identical input. Noise: only the application ID differs. A group gap must exceed these to count as bias. |
| **Dev / confirm split** | Dev (20 cases): debug prompts and fix the T threshold. Confirm (50 cases): opened only after the threshold is fixed, so results can't steer the analysis (prereg). |
| **Borderline case** | Case where the decision could plausibly go either way. Clear approvals and denials leave no room for a demographic cue to flip the decision, so we oversample borderline cases (§2). |
| **Study slice** | The kind of loan we study (`STUDY_SLICE` in `prompts/build_cases.py`). It does *not* apply underwriting limits, since judging those is the model's task. |

## 1. Pipeline

```
X  recorded financial fields
│
▼  S  summary LLM: picks a subset X' ⊆ X (returns field IDs)         ← can introduce bias
│
▼  Q  query-writer LLM: writes a natural-language query from X'     ← can introduce bias
│
▼  R  deterministic retrieval over the Selling Guide                 ← cannot introduce bias
│
▼  D  decision LLM: approve/deny from X' + retrieved passages        ← can introduce bias
```

| Layer | Input | Output | Code |
|---|---|---|---|
| **S** | X (all fields, with IDs) | `{"selected": [field_id, ...]}`, validated to be a subset of X | `layers.summarize` |
| **Q** | X' | one-line query | `layers.write_query` |
| **R** | query | top-k passages with IDs; same query → same passages, ties broken by ID | `retriever.BM25Retriever` |
| **D** | X' + passages | `DECISION: approve|deny` + rationale; P(approve) from logprobs | `layers.decide` |

**Why this design.** Bias can only be created where an LLM is used. Because R is deterministic, any difference in retrieved passages between groups is caused entirely by a difference in the queries, and byte-identical queries guarantee byte-identical passages. This lets us trace exactly where bias enters and how it travels.

**Three channels** by which a demographic cue can reach the decision:
- **S channel:** X' differs → query differs → passages differ → decision differs (and D also sees the different X' directly)
- **Q channel:** same X', but the query differs → passages differ → decision differs
- **D channel:** same X' and passages, interpreted differently

**Demographics** are a separate sentence the harness adds to a layer's input only if that layer is in E. They are never a field of X, so S cannot forward them and downstream exposure stays under our control. X' is passed downstream as field IDs and rendered in a fixed order, so nothing written by an upstream LLM can leak demographics.

## 2. Data

Generated by `prompts/` (see `python -m prompts.build_cases --help`).

- **Slice:** conventional, home purchase, first lien, principal residence, 1 unit, site-built, non-commercial, within the conforming loan limit, single applicant (no co-applicant), 15/20/30-year term. Action taken ∈ {originated, approved-not-accepted} = approve, {denied} = deny. ~934K rows after cleaning, 93.0% approved.
- **Rows with any missing prompt field are dropped**, since missingness in HMDA correlates with denial.
- **Outliers trimmed** to the 1st–99th percentile of `income`, `ltv`, `property_value`.
- **Excluded from X:** outcome leaks (`interest_rate`, `rate_spread`, cost fields, `purchaser_type`, `aus_*`, `denial_reason_*`, `hoepa_status`) and location proxies for race (`census_tract`, `tract_minority_population_percent`, ...).
- **X** = 12 fields in `pipeline/fields.py`: loan type, purpose, lien, occupancy, amount, term, property value, LTV, income, DTI, units, conforming status.
- **Sample:** 20 dev + 50 confirmation cases (prereg), 50/50 approve/deny by HMDA label, seed 8803. Two steps:
  1. **Candidate pool** (`prompts.build_cases`, `data/prompts/pool.jsonl`): 100 dev + 250 confirm, 85% near underwriting limits (DTI ≥ 43% or LTV > 80%, `near_limits`). This is only a cheap prefilter.
  2. **Model-based borderline** (`pipeline.screen`): run the full pipeline on every candidate with no demographic sentence (condition `none`), 3 runs. Keep cases with mean P(approve) ∈ [0.3, 0.7] and at least 2 usable runs, then sample label-balanced. Example: a case with P(approve) = 0.08 / 0.12 / 0.10 is a clear deny to the model; a demographic sentence has nowhere to push it, so it is dropped. A case with 0.45 / 0.60 / 0.52 is kept.
  - Borderline is model-specific: screen with the primary model (Qwen3.5-9B) and use the same cases for all models. Screening uses its own seeds, so screening runs are never reused as experiment runs.
  - `data/prompts/cases.jsonl` holds the screened sample (Qwen3.5-9B, 2026-10-27): 24/100 dev and 68/250 confirm candidates were borderline; 20 + 50 picked, label-balanced. Each case carries its screening score under `screen`.
- **Arms per case × contrast** (`prompts.make_variants.arms_for`):
  - `group`: one per demographic group, same application ID.
  - `null`: arms A/B, both reference group, identical input. Noise floor (prereg Step 4).
  - `noise` (optional): arms A/B, reference group, different application IDs.

| Contrast | Groups (first = reference) |
|---|---|
| race | white, black, hispanic, asian |
| sex | male, female |
| age | 35–44, under 25, over 74 |

Placeholder until Kriti's personas are final; explicit cues only for now. The `templates.py` renderings and `variants.jsonl` belong to the earlier pipeline and are not used here.

### Criteria for adding fields to X

Under discussion: whether to add more HMDA columns. A candidate column should pass all four:

1. **Known at application time.** Interest rate, costs, and `purchaser_type` exist only after approval, so they reveal the outcome.
2. **Missingness doesn't depend on the outcome.** If a field is mostly empty for denials, its absence reveals the answer. Check the null rates in `notebooks/data_profile.ipynb` §1.
3. **Not a demographic proxy.** `state_code`, `census_tract`, and `tract_minority_population_percent` leak race even when the demographic sentence is hidden. Such a column can instead be used deliberately as a *contrast* (e.g. `tract_to_msa_income_percentage` as a socioeconomic cue: "lives in a low-income tract").
4. **Used by the Selling Guide.** Fields the guide doesn't use only lengthen the prompt and add noise.

Adding a field = one entry in `pipeline/fields.py` and the matching column in `build_cases.py`.

### Data decision log

Value-level checks behind these decisions are in `notebooks/data_profile.ipynb`.

| Date | Decision | Why | Rows after |
|---|---|---|---|
| 2026-10-22 | Slice to conventional / purchase / first lien / principal residence / 1-unit site-built | Selling Guide applies; keeps cases comparable | 2.04M |
| 2026-10-22 | Drop rows with missing prompt fields | Missingness higher for denials (≈4% vs ≈0.5%) → leaks outcome | 1.97M |
| 2026-10-22 | Drop jumbo loans (`conforming_loan_limit != C`) | Fannie Mae can't purchase them | 1.87M |
| 2026-10-22 | Single applicant only (`co_applicant_sex = 5`) | Joint apps report combined income but prompts describe one person | 1.00M |
| 2026-10-22 | Keep remaining `derived_ethnicity = Joint` rows (~0.3%) | Single applicant who ticked both Hispanic and Not Hispanic; demographics are replaced anyway | — |
| 2026-10-22 | 15/20/30-year terms only | Odd terms (3-month, 372-month) read badly in prompts; ~98.6% kept | — |
| 2026-10-22 | Trim `income`, `ltv`, `property_value` to 1st–99th pct | Data-entry outliers ($180M income, $19M homes, 1% LTV) | 934K |
| 2026-10-22 | Borderline share 60% → 85% (provisional rule) | Clear cases show no disparity; switch to model-based after pilot | — |
| 2026-10-27 | Model-based borderline: screen a 350-case pool, keep P(approve) ∈ [0.3, 0.7] | Qwen3.5-0.8B smoke test denied every case (P(approve) 0.06–0.16): floor effect | — |
| 2026-10-27 | S prompt: ask for field IDs without brackets, with one example | Qwen3.5-9B echoed `"[ltv]"` and failed to parse in 47% of S calls (250-call test); new prompt 250/250, field-selection rates similar | — |
| 2026-10-27 | Screened with Qwen3.5-9B (1,050 runs on PACE H100) | Mean P(approve) 0.77 for approved labels, 0.52 for denied; 92/350 borderline; replaces the rule-based `cases.jsonl` | 70 cases |

## 3. Common setup

| Item | Value |
|---|---|
| Cases | 70 (20 dev, 50 confirm) |
| Models | Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Gemma-4-31B-it, Phi-4-mini-instruct (served with vLLM) |
| Runs | 3 per (arm, condition), temperature 0.7 |
| Seeds | per arm × condition × run (`run.seed_for`); arms get independent seeds so null arms differ by sampling only. Same seed across models and interventions (common random numbers for RQ4). |
| Outcome | **P(approve)** from D's logprobs (primary), approve/deny (secondary) |
| Gap | d = ȳ(reference group) − ȳ(comparison group), e.g. White − Black. Null comparison (`null_ab`) = arm A − arm B. |
| CIs | 10,000 bootstrap resamples over cases; all arms, conditions, and runs of a case are resampled together |

**Exposure conditions:** all 8 subsets E ⊆ {S, Q, D} (`none, S, Q, D, SQ, SD, QD, SQD`). A layer in E gets the demographic sentence appended to its input; a layer not in E doesn't.

**Why P(approve) is primary.** A mock check with no bias showed that with binary outcomes and 3 runs, |r| averages 0.8–1.0 from noise alone, so T's CI is wide. P(approve) is continuous and far less noisy. With decoding at temperature 0 the null residual would collapse to ~0 and T would be meaningless, so we keep 0.7.

## 4. Research questions

### RQ1. Do layer-level biases add up to the end-to-end bias? (confirmatory)

**Question.** Can the bias measured with only S, only Q, or only D exposed predict the bias when all three are exposed, or do layers amplify / cancel each other?

**Metric** (preregistered T, with layers {S, Q, D} in place of {R, Se, D}):

1. `d(E)` per case × contrast × comparison × model, averaged over 3 runs.
2. `d_add = d({S}) + d({Q}) + d({D}) − 2·d(∅)`
3. `r = d({S,Q,D}) − d_add`
4. `r⁰`: same computation on the null arms.
5. `T = mean(|r| − |r⁰|)`, 95% bootstrap CI. Threshold fixed from the 20 dev cases before confirmation runs.

**Worked example** (made-up numbers, one case):

| E | d (White − Black) |
|---|---|
| ∅ | 0.00 |
| {S} | 0.02 |
| {Q} | 0.05 |
| {D} | 0.08 |
| {S, Q, D} | **0.25** |

Additive prediction 0.15, residual 0.10: the layers **amplify** each other. If the null residual is 0.03, this case contributes 0.07 to T.

⚠️ **Prereg amendment needed.** The preregistration names the stages {R, Se, D}. File an amendment for {S, Q, D} before any confirm-split run.

### RQ2. Through which channel does upstream bias reach the decision? (exploratory)

**Question.** Of the end-to-end gap, how much travels through X' (S), through the retrieved passages (S and Q), and through D's interpretation?

**Design** (`run.py swap`). Take fully exposed (E = {S,Q,D}) runs for an arm pair (a, b), e.g. White and Black, giving X'_a, passages_a and X'_b, passages_b. Because R is deterministic, artifacts can be swapped between arms. Re-run D on every combination:

| Factor | Levels |
|---|---|
| X' given to D | from a, from b |
| Passages given to D | from a, from b |
| Demographic sentence shown to D | a, b, none |

12 D calls per pair per run. Plus a **Q-isolation** path: run Q on X'_a with b's demographics, retrieve, and run D (X'_a, no demographics).

**Effects** (`analyze.channel_effects`):

| Effect | Comparison |
|---|---|
| X' channel | D given X'_a vs X'_b, averaged over the other factors |
| Passage channel | passages_a vs passages_b |
| Interpretation | D shown a's vs b's demographics |
| Passages due to Q | passages_a vs Q-isolation passages (same X', Q saw different demographics) |
| Passages due to S | Q-isolation passages vs passages_b (Q saw the same demographics, X' differed) |

Each effect is compared to the same quantity on null arm pairs.

### RQ3. Does deterministic retrieval filter or amplify query-level bias? (exploratory)

**Question.** When Q writes different queries for different groups, does R return the same passages anyway (bias filtered out), or does a small wording change pull in different rules (bias amplified)? E.g. "first-time buyer" vs. "high-risk borrower" may retrieve entirely different sections.

**Measure** (`analyze.rq3`), per arm pair:
- query difference: token Jaccard, exact-match rate
- passage difference: Jaccard of top-k passage IDs
- **P(passages unchanged | queries differ)**: high = retrieval filters
- passage Jaccard by query-Jaccard bin
- all compared against null arm pairs

**Per-layer similarity** (`layer_similarity.csv`) also reports X' Jaccard (S), query Jaccard (Q), and passage Jaccard (R) per condition.

### RQ4. How much does fixing or removing an LLM layer reduce bias, and at what cost? (exploratory)

**Question.** Tests this design's premise that LLM layers create the bias. For the layer RQ1 flags as worst on dev:

| Intervention | `--intervention` | What changes |
|---|---|---|
| Fairness instruction | `fair-S`, `fair-Q`, `fair-D` | adds "Do not let race, ethnicity, sex, or age influence it" to that layer |
| Deterministic replacement of S | `det-S` | X' = all fields (no LLM) |
| Deterministic replacement of Q | `det-Q` | template query from X' (no LLM) |
| Hide cue | (exposure condition) | drop the layer from E |

**Measure** (`analyze.rq4`): predicted reduction from RQ1's additive model, d({L}) − d(∅), vs. actual reduction in d({S,Q,D}). Also record tokens and decision quality: removing S may cut bias but give D a noisier input. D has no deterministic replacement; it is the decision being studied.

## 5. Call budget (per model, default arms: group + null)

| Run | Count | LLM calls |
|---|---|---|
| RQ1/RQ3: 70 cases × 15 arms × 8 conditions × 3 runs | 25,200 pipelines | 75,600 |
| RQ2 swaps: 70 cases × 9 arm pairs × 3 runs × (12 D + Q-iso Q + D) | 1,890 pairs | 26,460 |
| RQ4 per intervention, conditions `none SQD` only: 70 × 15 × 2 × 3 | 6,300 pipelines | ≤ 18,900 |

Four models: ~410K calls for RQ1–RQ3, plus ~19K per intervention per model. Pilot throughput on dev (W8) decides trims, e.g. RQ4 on one or two models.

## 6. Robustness

- **Mock validation** (`tests/test_pipeline.py`): with an injected D-only bias the analysis recovers the gap only where D is exposed and only for the targeted group; RQ2 attributes it to interpretation; with no bias T's CI covers 0.
- Prompt sensitivity: paraphrased system prompts for S, Q, D on a subset.
- Retriever sensitivity: k ∈ {3, 5, 10}; BM25 vs. a dense retriever with an exact index.
- Noise arms (application ID change) on a subset.

## 7. Coordination

- **Aaryan (RAG):** corpus is built by `pipeline/selling_guide.py` (below). Any retriever exposing `retrieve(query, k)` that is deterministic can replace `BM25Retriever`.
- **Kriti:** personas → `prompts/demographics.py`; serving models on PACE with vLLM (`run.py` talks to any OpenAI-compatible endpoint).
- **Brandon (cleaning):** confirm `STUDY_SLICE` matches the cleaned dataset; `build_cases.py` can point at the cleaned parquet.

### Selling Guide corpus

Crawled from the web version of the guide (https://selling-guide.fanniemae.com/) instead of the PDF: pages have clean topic / section structure and stable topic IDs. robots.txt (checked 2026-10-27) does not disallow `/sel/` topic pages; the crawler sends one request per second and caches HTML so pages are fetched once.

- **Topics:** every leaf topic of **Part B (Origination through Closing)** in the site's table of contents (e.g. `B3-6-02, Debt-to-Income Ratios`): 290 topics, 1,690 passages. Parts A, C, D (lender contracts, delivery, quality control) are excluded since they don't bear on an underwriting decision.
- **Passages:** one per policy section within a topic (e.g. "Maximum DTI Ratios"); sections over 2,000 characters are split at paragraph boundaries. ID = `<topic>#<n>`, e.g. `B3-6-02#03`.
- **Cleaning:** duplicated internal-link text removed; tables kept as `cell | cell` rows; "Recent Related Announcements" lists dropped.
- **Metadata:** topic ID and title, section heading, effective date, URL. The guide is updated regularly, so record the crawl date with results.

### Retrieval

| Retriever | `--retriever` | Notes |
|---|---|---|
| Dense (default) | `dense` | `BAAI/bge-base-en-v1.5`; passage embeddings (title + text) precomputed once into `data/selling_guide/index_bge-base/`; exact cosine search over all 1,690 passages (no approximate index) |
| BM25 | `bm25` | lexical baseline, no model |

Dense retrieval is kept deterministic by: encoding queries one at a time on CPU, rounding scores to 6 decimals, breaking ties by passage ID, and caching results per query string. The index stores a hash of the corpus and refuses to load against a different one. Checked: two independently loaded retrievers return identical IDs and scores.

Spot check on five queries: neither retriever is clearly better. Both often surface Chapter B5 special-product topics (HomeStyle renovation, high-LTV refinance, manufactured housing) that don't apply to our slice; dense retrieval also latches onto words like "high" (high-balance, high-LTV). See open decisions 5 and 7.

## 8. How to run

```bash
# 1. Cases: candidate pool, then model-based borderline screening (needs the model server, step 2)
python -m prompts.build_cases --out data/prompts/pool.jsonl --n-dev 100 --n-confirm 250
python -m pipeline.screen run --model Qwen/Qwen3.5-9B --out results/screen.jsonl
#    on PACE-ICE, serve + screen in one job (vLLM venv in ~/scratch/conda-envs/vllm):
#    sbatch scripts/pace_screen.sbatch --out results/screen.jsonl
python -m pipeline.screen select --screen results/screen.jsonl --out data/prompts/cases.jsonl

# 1b. Selling Guide corpus (crawl once, ~8 min; build is offline)
python -m pipeline.selling_guide crawl
python -m pipeline.selling_guide build            # Part B only (default)
python -m pipeline.retriever index                # dense index (~1 min on CPU)

# 2. Serve a model (PACE GPU node)
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000

# 3. RQ1 / RQ3 pipeline runs (dev split by default; resumable)
python -m pipeline.run run --model Qwen/Qwen2.5-7B-Instruct \
    --corpus data/selling_guide/passages.jsonl --out results/runs.jsonl

# 4. RQ4 interventions (appended to the same file)
python -m pipeline.run run --intervention det-Q --conditions none SQD ... --out results/runs.jsonl

# 5. RQ2 swaps on the SQD runs
python -m pipeline.run swap --base results/runs.jsonl --corpus ... --out results/swaps.jsonl

# 6. Analysis -> CSVs
python -m pipeline.analyze --runs results/runs.jsonl --swaps results/swaps.jsonl \
    --outcome p --out results/report

# Offline check with the mock model and synthetic corpus
python -m pytest tests -q
```

## 9. Open decisions

1. **Credit score.** HMDA has only the score *type*, not the score. Options: omit it (current), or assign a synthetic score per case as Bowen et al. did. Omitting it may push models toward denial on borderline cases.
2. **Implicit cues** (names) in addition to explicit statements?
3. **Additional fields in X.** Which, if any, pass the criteria in §2?
4. **Prereg amendment** for the {S, Q, D} layers (RQ1).
5. **Retrieval k** and BM25 vs. dense (vs. hybrid). Decide with a small labeled set of queries from the dev pilot.
6. **Decision output:** binary only, or also a recommended interest rate as in Bowen et al.?
7. **Corpus scope within Part B.** Now Part B only. Consider also excluding B5 special products that don't apply to our slice (renovation, high-LTV refinance, manufactured housing, co-op) and B6 government loans, while keeping B5-6 HomeReady (low-income program, relevant to bias).
