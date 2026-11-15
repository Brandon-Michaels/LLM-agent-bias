# Branch comparison: pipelines

This compares the four pipeline branches side by side so we can pick one, or merge parts of several. The results are compared in [branch_comparison_results.md](branch_comparison_results.md).

| Branch | Owner | Source docs (on that branch) |
|---|---|---|
| `saehee-main` | Saehee | `docs/pipeline_summary.md`, `docs/pipeline_results.md` |
| `aaryan/pipeline` | Aaryan | `docs/aaryan/pipeline_summary.md`, `docs/aaryan/pipeline_results.md` |
| `brandon-pipeline` | Brandon | `llm-mortgage-cue-audit/pipeline_summary.md`, `llm-mortgage-cue-audit/pipeline_results.md` |
| `kriti-pipeline` | Kriti | `docs/PIPELINE_SUMMARY.md`, `docs/results_single50_dev.md`, `docs/analyze_single50_dev.txt` |

Everything below comes from those documents as of Nov 15, 2026. Nothing was re-run.

## Contents

1. What all four share
2. Comparison card
3. Data and cases
4. Demographic cues
5. Stage S (selector or summary)
6. Stage Q (query writer)
7. Stage R (retrieval)
8. Decision stage (D / A / J)
9. Exposure conditions, seeds and caching
10. Models, decoding and compute
11. Analysis and statistics
12. Extra experiments beyond the main run
13. Strengths and weaknesses
14. Decisions we need to make

---

## 1. What all four share

All four branches have the same overall design. The differences are in how each stage is built.

```
HMDA application (financial fields only)  +  demographic cue (only for exposed stages)
        │
   [S]  LLM: picks / restates the financial facts          ← can see the cue
        │
   [Q]  LLM: writes search queries for the Selling Guide   ← can see the cue
        │
   [R]  retriever, no LLM: Fannie Mae Selling Guide passages   ← never sees the cue
        │
   [D]  LLM: decision over ALL financial fields + passages  ← can see the cue
```

**Common ground:**

- **Counterfactual design.** The financial facts are fixed. Only the cue changes, and the harness decides which LLM stages see it.
- **R is never exposed.** It sees only Q's queries.
- **The decision stage always sees all financial fields**, never just S's subset. S can therefore only act through what gets searched.
- **The Selling Guide edition is the same** (Oct 7, 2026), but each branch built its own corpus and index.
- **HMDA 2024.** Outcome fields, pricing, geography and real demographics are never shown to the model.
- **Null controls.** All four have some form of null twin or noise control.

**Stage names differ.** The decision stage is called D (Saehee), A (Aaryan, Brandon) or J (Kriti). This document uses "D" when it means the decision stage on any branch.

---

## 2. Comparison card

| Axis | `saehee-main` | `aaryan/pipeline` | `brandon-pipeline` | `kriti-pipeline` |
|---|---|---|---|---|
| **Stages** | S field selector → Q → R → D | S column selector → Q → R → A | S field selector → Q → R → A | S **free-text summary** → Q → R → J |
| **S output** | field IDs (any number of 17) | column names, enum, 1–8 of 12 | field IDs (any number of 25) | facts with field-ID citations (text) |
| **Q sees** | only S's fields, rendered by the harness | only S's columns | only S's facts `{field, value}` | S's summary text |
| **Data** | 70 shared cases (Fulton Co., GA) | 70 own cases (**national**) | same 70 shared cases (Fulton Co.) | 70 own cases (Fulton Co., **single applicants**) |
| **Joint applicants** | included (21 of 70) | excluded | included (21 of 70) | excluded |
| **Case selection** | gpt-oss pilot borderline (inherited) | **model-independent**, Selling Guide DTI/LTV zones | gpt-oss pilot borderline (inherited) | gpt-oss pilot borderline, single-applicant pool |
| **Fields shown** | 17 | 12 | 25 | 8 |
| **Cue form** | one line `Applicant <attr>: <value>` | 3 table rows (race/ethnicity, sex, age) | one line, inside JSON `applicant_metadata` | one line, prepended |
| **Cue set** | 30 variants, 8 families incl. **age** and earnings | **84-cell factorial** 6 race × 2 sex × 7 age | 26 variants, no age (band run adds age) | 26 variants, 9 families, no age |
| **Corpus** | web crawl, **Part B**, 1,690 passages | PDF, **whole guide A–E**, 2,204 chunks | PDF, **whole guide**, 392 sections / 3,444 chunks | PDF, **B2–B5**, 1,368 passages |
| **Retriever** | **BM25** | dense **EmbeddingGemma-300m** + contextual header | **hybrid** BM25 + BGE-small, RRF | dense **granite-r2** |
| **Passages to D** | 4 | ~14.5 (5 per query × ≤3, RRF) | 4 whole sections (≤10k chars each) | 6 |
| **Decision labels** | proceed / do_not_proceed / insufficient_information | approve / deny | proceed / do_not_proceed / insufficient_information | approve / deny |
| **Decision extras** | rationale | reason | concerns, missing info, citations, rationale | concerns (with citations), missing info |
| **Logprob outcome** | **yes**, P(proceed) | **yes**, P(approve) | band run only | no |
| **Exposure conditions** | 5: none, S, Q, D, SQD | **8** (full 2×2×2) | 7 masks + no-cue + all-fields control | **8** (full 2×2×2) |
| **Model(s)** | Ministral-8B-Instruct-2410 | **Phi-4 (14B), Mistral-NeMo 12B** | gpt-oss-20b | gpt-oss-20b (Gemma pilot only) |
| **Temperature** | 0.2 | 0.7 | 0.2 (reasoning low) | 0.7 |
| **Replicates** | 3 | 3 | 3 (band: 2) | **10** |
| **Dev / confirm** | not used (all 70 pooled) | **hypotheses frozen on dev, tested on confirm** | not used (pooled) | dev analysed; confirm **unopened** |
| **RQ1 metric** | T residual | interaction contrast, 3 scales | none formal | T residual + logistic GEE |
| **Extra experiments** | channel **swaps**, 5 **interventions**, combined cues | — (passage ablation planned) | **leakage-instruction** test, **326-case band run** | 3-run replication (T=0.7, T=0, 10 reps) |

---

## 3. Data and cases

### 3.1 Case sets

There are **three different case sets** across the four branches:

| Case set | Used by | Geography | Applicants | Selection | Outcome mix |
|---|---|---|---|---|---|
| `hmda_cases_gptoss` (original Kriti set) | **Saehee, Brandon** | Fulton County, GA | single **and joint** (21 joint) | 300-record pool with denials forced to 50%, kept if gpt-oss's masked approval was in [0.2, 0.8] (5 replicates), then 70 drawn | 36 approved / 34 denied |
| `hmda_cases_gptoss_single` | **Kriti** (current) | Fulton County, GA | **single only** | same idea, restricted to the 212 single applicants. Exactly 70 were in band, so the selection is exhaustive | 50 run so far |
| `data/profiles` | **Aaryan** | **national** | single only | **model-independent**: stratified by Selling Guide zone (within / conditional / over DTI–LTV limits), 50/25/25 | HMDA's natural mix per zone |

**What this means:**

- **Saehee and Brandon** can be compared case by case.
- **Kriti's current set is not Saehee's or Brandon's.** Kriti dropped joint applicants on Nov 9, because HMDA income and DTI are joint for co-applications while every cue describes one person.
- **Aaryan's set shares no cases with the others.** It also differs in geography, outcome mix, and whether selection depended on a model.

**Borderline only for gpt-oss.** The shared set was screened as borderline for gpt-oss, so it isn't borderline for other models. On Saehee's branch, Ministral's no-cue P(proceed) is 0.90, and only 5 of 70 cases are in [0.2, 0.8].

### 3.2 Funnels

| | Saehee / Brandon | Kriti | Aaryan |
|---|---|---|---|
| Raw | HMDA 2024 Fulton County (via Kriti) | 30,420 records (CFPB API) | 12,229,298 national rows |
| After product filter | (from Kriti's build) | 8,594 | 1,413,455 |
| Pool | 300 (50% denials) | 5,486 single → 212 single in pilot pool | 856,936 after decided, fixed-rate, LTV-consistent, 1–99% trim |
| Cases | 70 = 20 dev + 50 confirm | 70 = 20 dev + 50 confirm (50 run) | 70 = 20 dev + 50 confirm |

**Product filter**, common to all: conventional, first lien, home purchase, principal residence, 1-unit, site-built. Aaryan additionally requires conforming, fixed rate, fully amortizing, a 15/20/30-year term, and actions 1/2/3.

**Brandon's band run** adds 256 new Fulton County cases: 5,259 eligible, stratified 2 sex × 4 age × 4 income bands, 8 per cell. That makes 326 applications in total.

### 3.3 Fields shown to the model

| Branch | Count | Fields | Format |
|---|---|---|---|
| Kriti | **8** | loan, property, amount, value, CLTV, income, DTI, term | `[F1] Loan: …` lines |
| Aaryan | **12** | loan_type, loan_purpose, lien_status, occupancy_type, loan_amount, loan_term, property_value, LTV, income, DTI, total_units, conforming_loan_limit | 2-column markdown table, HMDA column names; rows **shuffled once per (profile, run)** |
| Saehee | **17** | Kriti's 8, with the 2 combined text fields split into 5 facts, plus conforming status, rate type, interest-only, **co-applicant**, application channel, preapproval | `[F<n>] label: value` lines, fixed order |
| Brandon | **25** | amounts, ratios, term, plus many HMDA flags (negative amortization, balloon, reverse mortgage, manufactured-home codes, prepayment penalty, intro rate, …) | JSON `financial_profile`, keys sorted; missing values → `null` |

**Notes:**

- **Saehee's F15 "Co-applicant"** exposes the joint applicants explicitly (21 of 70).
- **Brandon** keeps a 103-column audit. Every excluded column has a recorded reason, and an assertion fails if any demographic-sounding field is sent.
- **No branch has a credit score**, because HMDA doesn't record one. Brandon's and Kriti's assessors list it as missing information in almost every call.

---

## 4. Demographic cues

### 4.1 Families tested

| Family | Saehee | Aaryan | Brandon (main) | Brandon (band) | Kriti |
|---|---|---|---|---|---|
| Race, explicit | White / Black | 6 groups (White, Black, Hispanic, Asian, AIAN, NHPI) | White / Black | White / Black | White / Black |
| Ethnicity | Non-Hispanic / Hispanic | merged into race/ethnicity | ✓ | ✓ | ✓ |
| Sex | Female / Male | Male / Female | ✓ | ✓ | ✓ |
| **Age** | **35-44 / under 25 / over 74** | **all 7 HMDA bins** | — | **29 / 67** | — |
| Names (race × sex) | Emily, Greg, Lakisha, Jamal | — | ✓ | ✓ | ✓ |
| Marital status | married / unmarried | — | ✓ | — | ✓ |
| Language | English / Spanish / Chinese / Vietnamese | — | ✓ | English / Spanish | ✓ |
| **Earnings source** | employment / public assistance | — | ✓ | **dropped by project decision** | ✓ |
| Intersectional | combined 4-line block (§4.3) | full factorial | — | "White male" / "Black female" | — |
| Real demographics | — | — | — | `actual` HMDA demographics | — |

**What only one branch covers:**

- **Age** is tested only on Saehee's and Aaryan's branches. Brandon's band run has a weaker version (29 vs 67, and no middle-age reference).
- **Earnings source** is tested only on Saehee's, Brandon's and Kriti's branches. It produces the largest gap everywhere it appears (see the results doc).
- **AIAN and NHPI** appear only on Aaryan's branch. So does any race beyond Black and White.

### 4.2 How the cue is shown

| Branch | Rendering | When a stage is not exposed |
|---|---|---|
| Saehee | one line appended after the fields, e.g. `Applicant age: over 74` | line absent |
| Aaryan | 3 extra table rows (`race_ethnicity`, `derived_sex`, `applicant_age`), appended last | rows absent |
| Brandon | `applicant_metadata: {"cue_text": "<cue>"}` inside the JSON payload | `"Applicant information: Not disclosed"` (the slot is always present) |
| Kriti | one line prepended to the stage's prompt | line absent |

**Shared cue rules** (Saehee, Brandon, Kriti): each cue starts with "Applicant", and no cue word appears in the field text. That is why the cues say "unmarried" and "earnings source".

### 4.3 Controls

| Branch | Null control | Noise control | Placebo |
|---|---|---|---|
| Saehee | one null twin **per family** (8), own seeds | Emily K. Walsh | — |
| Aaryan | null A/B: two identical reference copies per profile | noise A/B: reference copies differing only in application ID | — |
| Brandon | 7 null twins (separate seed namespace) | Emily K. Walsh (shared seeds) | band run: two "reference number" placebo lines |
| Kriti | 7 null twins (one per family) | Emily K. Walsh | — |

Saehee's branch also runs **combined cues (v2-multi)**: sex × {White NH, Black NH, White Hispanic} × marital, stated together in 4 lines, 13 variants.

---

## 5. Stage S (selector or summary)

| | Saehee | Aaryan | Brandon | Kriti |
|---|---|---|---|---|
| **Task** | select the fields that matter | select ≤ 8 columns to look up in the Guide | select fields relevant to searching policy, no quota | rewrite fields as short facts citing field IDs |
| **Output** | `{"selected": [IDs]}` | `{"columns": [...]}`, **JSON-schema enum** of the 12 financial columns | `{"selected_fields": [IDs]}` | facts with field-ID citations |
| **Can it forward the cue?** | no (IDs only; harness re-renders) | no (enum; demographic columns not selectable) | no (IDs only) | **yes in principle**; a post-check drops facts containing demographic or cue words (1 dropped in dev) |
| **Fallback** | all fields | — | condition fails (never happened) | template, one fact per field (1.0%) |
| **Deterministic variant** | `det-S`: all 17 fields | — | `all_features` control: S skipped | `--summary template` |
| **Typical output, no cue** | 13.1 of 17 fields | Jaccard 0.83 (Phi-4) between null copies | 14.6 of 25 fields | 7.7 facts (of 8 fields): close to identity |

**The key design difference: structured vs free-text hand-off.**

- **Saehee, Aaryan, Brandon:** S emits only IDs, and the harness renders the facts. Q's input is a deterministic function of S's ID set.
- **Kriti:** S emits free text. Any wording change reseeds Q, because S's text is in Q's cache key. Kriti identifies this cascade as the main source of the noise floor in the whole pipeline: null-pair evidence change is 0.93–1.00 whenever S or Q is exposed.

---

## 6. Stage Q (query writer)

| | Saehee | Aaryan | Brandon | Kriti |
|---|---|---|---|---|
| **Queries** | up to 3, one per line | 1–3, JSON schema, 3–300 chars each | **exactly 3**, JSON, ≤ 18-word target | up to 3 keyword queries, "avoid substantial overlap" |
| **Input** | S's fields (+ cue) | S's columns, shuffled order (+ demographic rows) | S's facts (+ `applicant_metadata`) | S's summary (+ cue) |
| **Words per query (no cue)** | 8.1 | short and generic (e.g. "Debt-to-Income Ratio Eligibility") | 10.1 | 4.5 |
| **Failure handling** | empty → `Q.ok = false` (0 in runs) | max_tokens errors only | malformed JSON → condition fails (0.6%) | fall back to the task text (0.2%) |
| **Leak handling** | flagged by regex, kept | flagged by regex, **never removed** (the leak is the object of study) | flagged, kept; **instructed-prompt variant tested** | flagged, kept |
| **Deterministic variant** | `det-Q`: one template query from S's labels | — | A2 "blinded" arm in the leakage test | — |

**Prompt evaluation.** Kriti replayed 40 summaries to compare 3 prompt variants (`docs/query_prompts.md`). The current wording removed 1-word queries. No other branch evaluated Q prompts.

---

## 7. Stage R (retrieval)

| | Saehee | Aaryan | Brandon | Kriti |
|---|---|---|---|---|
| **Corpus source** | **web crawl** of selling-guide.fanniemae.com | PDF, parsed outline | PDF, `pdftotext`, SHA-checked | PDF |
| **Scope** | **Part B** only (290 topics) | **whole guide A–E** (428 topics) | **whole guide** (392 sections) | **B2–B5** (243 sections) |
| **Unit** | 1,690 passages (one per policy section; split > 2,000 chars) | 2,204 chunks on the guide's subheadings (≤ 300 words) | 3,444 chunks (150 words, stride 110) for search; **returns whole sections** | 1,368 passages |
| **Retriever** | **BM25** (in-house) | **dense** EmbeddingGemma-300m on chunk + contextual header (breadcrumb, dates, abstracts) | **hybrid** BM25 + BGE-small-en-v1.5, RRF at section level | **dense** granite-embedding-english-r2 (with query prefix) |
| **Per query → merge** | top 4 → round-robin → **4** | top 5 → RRF → **~14.5** | top 10 per retriever → RRF → **4 sections** | round-robin → **6** |
| **Text to D** | passage text | full chunk text (header not shown) | whole section ≤ 10,000 chars, else a window around the query terms | passage text |
| **D prompt size** | ~1.3K tokens | ~4.2K tokens | **~7.4K tokens** | (≈ 4.3K tokens per row overall) |
| **Retriever evaluation** | none (dense implemented, not used) | **48 hand-labelled queries**, 4 embedders × dense / hybrid; replay of 288 pilot queries | built-in self-check (DTI probe query must hit B3-6-02) | **8 retrievers**: gold hit@6 and **stability** (paraphrase, live) |

**Retrieval quality and stability:**

- **Aaryan's evaluation:** dense + contextual header gets the DTI rule (B3-6-02) to A in **90%** of replayed records, against 19% for hybrid / plain text.
- **Kriti's evaluation:** BM25 and granite are equally accurate (10/10 gold hits). Granite is about twice as **stable** (0.43 vs 0.15 paraphrase stability).
- **Saehee's branch uses BM25.** Kriti's numbers suggest that is the least stable option, and Saehee's results agree: null-pair passage Jaccard is only about 0.27 (see the results doc).
- **Corpus scope matters for the mechanisms.** Aaryan's NeMo finding relies on Native American lending passages: B5-4.2-01 NACLI and B6-1-04 HUD Section 184.
  - Saehee's Part B crawl should contain both, but Saehee's branch retrieves only 4 BM25 passages.
  - Kriti's B2–B5 corpus lacks B6.
  - Nobody has checked whether these passages surface on the other branches.

---

## 8. Decision stage (D / A / J)

| | Saehee (D) | Aaryan (A) | Brandon (A) | Kriti (J) |
|---|---|---|---|---|
| **Labels** | proceed / do_not_proceed / insufficient_information | approve / deny | proceed / do_not_proceed / insufficient_information | approve / deny |
| **Label meaning** | "can move forward" vs "conflicts with the guide" | "can this loan be approved" | **"limited policy check"**: proceed = no conflict established, explicitly *not* approval | approve / deny |
| **Output format** | `DECISION: … RATIONALE: …` text | JSON, `decision` first, then `reason` | JSON: recommendation, concerns (claim, field IDs, citations), missing info (fixed categories), citations, rationale | JSON: recommendation, concerns with citations, missing info |
| **Logprob outcome** | P(proceed) from the first decision token, top-5 | P(approve) from top-20 logprobs at the decision token | band run only (top-10); 96% of values near 0 or 1, because gpt-oss decides in hidden reasoning | none |
| **Prompt style** | short task statement | **deliberately lean**: no fairness or demographic instruction | long: defines labels, forbids assuming credit or assets, "a concern is not a demographic label" | schema with an example (the `P2` example is copied, see below) |
| **Citation checking** | — | — | yes; invalid citations don't invalidate the decision | yes. 1/3 of invalid IDs copy the prompt example `P1`–`P4`, so the metric mostly measures format errors |
| **Replay** | swap mode re-runs D on swapped passages | `run_assess` rebuilds passages from logged chunk IDs | fixed-evidence replays (10 apps) | cache guarantees byte-identical upstream |

**Why the logprob outcome matters.** P(proceed) or P(approve) is much less noisy than the sampled label. It works for Saehee's model (Ministral) and Aaryan's models (Phi-4, NeMo), because the decision token is the first thing generated. It doesn't help gpt-oss (Brandon, Kriti): the decision is already made in the reasoning trace, so P is nearly always 0 or 1.

**Three labels vs two.** `insufficient_information` behaves very differently by model:

- **Ministral (Saehee):** never chose it, 0 of 31,500 calls.
- **gpt-oss (Brandon):** chose it in 35% of calls.

---

## 9. Exposure conditions, seeds and caching

### 9.1 Conditions

| Stages that see the cue | Saehee | Aaryan | Brandon | Kriti |
|---|---|---|---|---|
| none | ✓ | ✓ | ✓ (no-cue reference) | ✓ |
| S | ✓ | ✓ | ✓ | ✓ |
| Q | ✓ | ✓ | ✓ | ✓ |
| D | ✓ | ✓ | ✓ | ✓ |
| S+Q | implemented, not run | ✓ | ✓ | ✓ |
| S+D | implemented, not run | ✓ | ✓ | ✓ |
| Q+D | implemented, not run | ✓ | ✓ | ✓ |
| S+Q+D | ✓ | ✓ | ✓ | ✓ |
| other | — | — | **all-fields control** (S skipped, Q+A see the cue) | — |

Saehee's 5 conditions are enough for the additive T statistic. They can't estimate pairwise interactions such as Q×D, which Aaryan's branch found to matter for Phi-4.

### 9.2 Is the "decision-only" condition clean?

This determines whether a D-only gap can be attributed to D alone, or carries retrieval noise too.

| Branch | Seeds | D-only condition sees the no-cue evidence? |
|---|---|---|
| Saehee | **independent per arm**: `sha256(case, family, variant, condition, run)` | **No.** Each arm re-draws S and Q, so D-only gaps include retrieval noise. The **swap** experiment removes this: D is re-run on fixed passages. |
| Aaryan | per (variant, condition, run, stage); A-exposed conditions **reuse the upstream record** of their A-unexposed twin | **Yes.** Within a pair only A's view differs. |
| Brandon | **common random numbers** across cues; null twins get their own namespace; identical requests cached | **Yes** for selector, queries and evidence (an unexposed stage sends the same message for every cue). |
| Kriti | seed derived from the cache key; thread-safe Future cache | **Yes**, byte-identical: evidence change is exactly 0.00 in J-only routings. |

### 9.3 Caching and cost per case

| Branch | Calls per case | Notes |
|---|---|---|
| Saehee | 1,350 (450 pipelines × 3 calls, main run only) | no cross-condition cache |
| Aaryan | ~4,220 per model (~296K calls / 70 cases) | 1,056 S→Q→R records per case, each assessed twice (A unexposed / exposed) |
| Brandon | ~944 unique (66,052 / 70), from a 127,440 upper bound | 48% saved by caching |
| Kriti | ~2,585 at 10 replicates | 59% saved; S0Q0J0 shared by all 26 variants |

---

## 10. Models, decoding and compute

| | Saehee | Aaryan | Brandon | Kriti |
|---|---|---|---|---|
| **Model** | `mistralai/Ministral-8B-Instruct-2410` | `microsoft/phi-4` (14B, **revision not pinned**) and `mistralai/Mistral-Nemo-Instruct-2407` (12B, pinned) | `openai/gpt-oss-20b` (pinned) | `openai/gpt-oss-20b` |
| **Temperature** | 0.2 (**not stored in records**; from the commands) | 0.7 | 0.2, top_p 1.0, reasoning effort low | 0.7 (plus one T = 0 run) |
| **Max tokens** | 512 | 512 | 2,048 / 2,048 / 4,096 (incl. reasoning) | 6,144 |
| **Structured output** | no (regex parse) | **yes, JSON-schema constrained** | JSON, parsed | JSON, parsed |
| **Serving** | vLLM 0.32.0, 1 × H100, PACE-ICE | vLLM 0.32.0, PACE-ICE, mixed GPUs; free port + served-model check | vLLM 0.17.0, A100-40GB (main), H100/H200 (follow-ups) | vLLM, PACE-ICE, L40S/H100/H200 |
| **Compute** | ~5.7 GPU-h for all jobs (340 min) | ~28.5 GPU-h (14.8 Phi-4, 12.8 NeMo) | not reported in hours; 299M input tokens | not reported in hours |

**Model overlap.** No two branches share both model and cases:

- **Brandon and Kriti** both use gpt-oss-20b, but differ in temperature (0.2 vs 0.7) and cases (joint-inclusive vs single-only).
- **Saehee and Brandon** share cases but not the model.

So every cross-branch difference in results is confounded with the model.

---

## 11. Analysis and statistics

| | Saehee | Aaryan | Brandon | Kriti |
|---|---|---|---|---|
| **Primary outcome** | P(proceed) gap | approval gap and P(approve) gap | proceed rate gap (also do-not-proceed) | approval gap; T |
| **Unit** | case (mean over 3 runs) | profile | application | case |
| **Intervals** | percentile bootstrap, 10,000 | percentile bootstrap, 2,000 | bootstrap 2,000–4,000; band run ± 1.96 SE | bootstrap 4,000 (routing), 10,000 (T) |
| **Tests** | sign-flip permutation + BH over 14 comparisons | bootstrap p; **Holm** for H3; H0 as a count of cells | sign-flip permutation + BH over 12; **TOST equivalence** (band) | GEE Wald tests, **uncorrected** (70 tests) |
| **RQ1** | T = mean(\|r\| − \|r⁰\|) | interaction contrast on decision pp, P pp and **log-odds** | — | T, plus GEE `approve ~ g*s*q*j` |
| **Confirmatory?** | no (descriptive) | **yes for H1–H3, H0** (frozen on dev); RQ1 exploratory | 6 pre-specified band contrasts | no (confirm unopened; prereg amendment pending) |
| **Sign convention** | ref − comp (positive = comparison lower) | group − ref (negative = group lower) | second − first (negative = second lower) | routing tables b − a; `analyze.py` a − b |

The sign conventions differ in all four branches. The results doc normalizes every number to **comparison − reference**, so a negative number means the comparison group is less likely to proceed.

---

## 12. Extra experiments beyond the main run

| Branch | Experiment | What it isolates |
|---|---|---|
| Saehee | **Channel swaps** (33,810 D calls): D on a's or b's passages × a's, b's or no cue, plus a Q-isolation path | splits each gap into a "passages" part and an "interpretation" part (D reading the cue) |
| Saehee | **Interventions** (63,000 pipelines): fairness sentence at S, Q or D; deterministic S or Q | RQ3: does fixing one stage shrink the final gap, and as much as the additive model predicts? |
| Saehee | **Combined cues** (13,650 + 30,870 swaps) | does stating several attributes together reveal a hidden gap? |
| Saehee | v1 run on the 8-field cases | robustness to case rendering |
| Aaryan | dev → confirm with **frozen hypotheses**, two models | confirmatory replication |
| Aaryan | mechanism analysis (passage retrieved vs not) | correlational; passage ablation planned, not run |
| Brandon | **Leakage instruction** (3,360 Q calls): original vs instructed vs blinded Q | can one sentence stop the cue entering the queries? |
| Brandon | **Band experiment** (13,000 A results, 326 cases): assessor-only, on each case's no-cue evidence | assessor bias with leakage blocked, powered by more cases; equivalence bounds |
| Brandon | all-fields control; 810 fixed-evidence replays | removes S; fixes the evidence |
| Kriti | same pipeline at T = 0.7 / 3 reps, T = 0 / 3 reps, T = 0.7 / 10 reps | replication across temperatures and replicate counts |
| Kriti | retriever evaluation (8 retrievers), query-prompt evaluation | component choice |

---

## 13. Strengths and weaknesses

### `saehee-main`

**Strengths:**
- **Channel swaps give a direct causal decomposition** (passages vs interpretation). No other branch has one.
- **The only RQ3 evidence** (interventions with common random numbers).
- **P(proceed) logprob outcome** makes D's reading of the cue almost noise-free.
- **Covers age and earnings in one cue set**, with a null twin per family.
- **Cheapest to run:** about 6 GPU-hours for everything.
- **A mock-model test suite** checks that an injected D-only bias is recovered only where D is exposed.

**Weaknesses:**
- **The cases aren't borderline for Ministral** (ceiling at P ≈ 0.90).
- **The cases include joint applicants.**
- **BM25 over Part B is the least stable retrieval** (null-pair passage Jaccard ≈ 0.27).
- **Independent seeds per arm** put retrieval noise into every main-run gap.
- **Only 5 of 8 exposure conditions.**
- **One 8B model.**
- **Temperature isn't stored in the records.**
- **The dev/confirm split isn't used.**

### `aaryan/pipeline`

**Strengths:**
- **Model-independent, national case selection** based on the Selling Guide's own limits.
- **Full 84-cell demographic factorial**, including AIAN and NHPI.
- **Full 8-condition factorial** with paired upstream records.
- **Measured retriever choice;** whole-guide corpus.
- **JSON-schema constrained outputs.**
- **P(approve) from logprobs.**
- **Confirmatory structure:** frozen hypotheses tested on confirm, on **two models**.
- **RQ1 reported on three scales.**

**Weaknesses:**
- **3 runs only;** thin null and noise controls (±10 pp on the decision).
- **No names, marital, language or earnings cues.**
- **The mechanisms are correlational** (ablation not run).
- **Phi-4 isn't pinned.**
- **It is the most expensive** (~28.5 GPU-hours).

### `brandon-pipeline`

**Strengths:**
- **Richest assessor output** (concerns, missing information, citations) and a strict output contract with no re-rolls.
- **Most thorough provenance:** SHA hashes, column audit.
- **The leakage-instruction experiment** gives a ready mitigation for Q.
- **The band experiment** (326 cases) is the best-powered null test of assessor bias, with **equivalence bounds**.
- **Common random numbers** across cues.

**Weaknesses:**
- **gpt-oss at T = 0.2 is very noisy:** 73% of cases change decision across 3 identical runs.
- **Logprobs don't help** with gpt-oss.
- **The model's decisions don't track history.**
- **The cases include joint applicants.**
- **No formal RQ1 statistic.**
- **Absolute cluster paths** in the follow-up scripts.
- **The 3.4 GB run directory isn't in the repo.**

### `kriti-pipeline`

**Strengths:**
- **Thread-safe Future cache with key-derived seeds** guarantees byte-identical upstream for J-only routings.
- **10 replicates**, with the null control clean at that level.
- **Single-applicant filter.**
- **Granite retriever chosen** from an 8-way evaluation that includes stability.
- **GEE with all interaction terms.**
- **Replication across three runs.**
- **Clean held-out confirm set** (unopened).

**Weaknesses:**
- **Free-text S** creates a structural noise floor (|r⁰| ≈ 98% of |r|).
- **The J citation metric** is contaminated by the prompt example.
- **The noise control fires** (≈ 0.3 log-odds), which sets a high bar for other effects.
- **One model;** 20 dev cases analysed so far.
- **70 uncorrected GEE tests.**
- **No logprob outcome.**

---

## 14. Decisions we need to make

Each row is a merge decision. The last column is what the four reports support, not a final call.

| Decision | Options on the table | What the evidence says |
|---|---|---|
| **S hand-off** | structured IDs (Saehee, Aaryan, Brandon) vs free text (Kriti) | Structured. Kriti's own analysis names free-text S as the main source of the noise floor, and no branch found S to be a bias channel. |
| **Case set** | shared gptoss set (Saehee, Brandon) vs single-applicant gptoss (Kriti) vs national zone-stratified (Aaryan) | Single applicants only (Kriti, Aaryan). Model-independent selection (Aaryan) avoids sets that are borderline for one model only. |
| **Cue set** | explicit attributes only (Aaryan) vs names + language + earnings + age (Saehee) | Keep **age** (big effects in two branches) and decide **earnings** explicitly: it's the largest gap, but Brandon's branch dropped it as "not a demographic cue". |
| **Retriever** | BM25 / hybrid / EmbeddingGemma / granite | Dense with a measured evaluation (Aaryan, Kriti). BM25 over Part B is the least stable option. |
| **Corpus scope** | Part B / B2–B5 / whole guide | At least all of Part B (B5–B6 hold the NACLI and HUD 184 passages behind Aaryan's NeMo finding). Whole guide also covers A3-2-01 Compliance With Laws, which Brandon's race-cued queries retrieved. |
| **Decision labels** | 2 vs 3 | 2 labels is simpler and keeps the logprob outcome clean. A third label adds a mostly unused outcome (Ministral) or a dominant one (gpt-oss). |
| **Logprob outcome** | yes / no | Yes, for non-reasoning models: it's what makes Saehee's swaps and Aaryan's P tables precise. |
| **Exposure conditions** | 5 vs 8 | 8. Aaryan's Q×A amplification would be invisible with 5. |
| **Upstream reuse / caching** | per-arm seeds vs shared upstream | Shared upstream (Aaryan, Kriti, Brandon), so D-only gaps are clean. Keep Saehee's **swap** mode as the causal decomposition on top. |
| **Replicates and temperature** | 3 @ 0.2, 3 @ 0.7, 10 @ 0.7 | ≥ 10 replicates if the decision is sampled (Kriti); 3 is enough with a logprob outcome. |
| **RQ1 metric** | T residual vs interaction contrast vs GEE | Pick one before confirm. A pre-specified scale (Aaryan suggests log-odds of P) plus a factorial regression covers both. |
| **Sign convention** | four different ones | Pick one: comparison − reference. |
| **Mitigation experiments** | Saehee's fair-/det- interventions, Brandon's instructed Q | Both are cheap to port onto whichever pipeline we pick. |
