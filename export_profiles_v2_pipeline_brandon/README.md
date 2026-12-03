# Brandon's GPT-OSS runs on the v2 profiles: what was run, and why approval is ~30–35%

Branch: `profiles-v2-pipeline-brandon`. This folder has everything used for the GPT-OSS-20B and GPT-OSS-120B
one-cue-at-a-time (OFAT) results: the team code as it was run, the runner scripts around it, the results, and samples
of the exact prompts and answers.

## 1. Summary

- **The profiles are the same.** `repo_as_run/data/profiles_v2/profiles.jsonl` holds the 300 v2 profiles (v2-000 to v2-299,
  seed 2026, MD5 `537d941a62cd…`). They match the team's file on every field we spot-checked.
- **The code is the team code, not edited.** It is commit `196edf6` plus the team's 11-28 working-tree update
  (`TEAM_UPDATE_vs_HEAD_196edf6.diff`). The runner sets options from outside the repo (`brandon_runner/launch.py`).
  The only setting that differs from the repo default is `max_tokens` (see section 4).
- **The gap is in one zone.** GPT-OSS approves the clean files and rejects the clearly over-limit ones, but it denies most
  **borderline** files, which are half the profile set. Real lenders approved 95% of those.

| zone (profiles) | HMDA real approval | GPT-OSS-20B (n=5) | GPT-OSS-120B (n=3) |
|---|---|---|---|
| within (75) | 96.0% | 91.9% | 93.3% |
| borderline (150) | **95.3%** | **20.1%** | **12.1%** |
| over (75) | 44.0% | 4.7% | 0.9% |
| **all 300** | **82.7%** | **34.3%** | **29.6%** |

*Averaged over all 8 exposure conditions. Errored records are dropped: 617 of 239,722 for 20B, 3 of 143,998 for 120B.
Full tables are in `results/approval_vs_hmda_*.csv`.*

**Why borderline gets denied:** borderline profiles mostly have DTI 46–49%; 119 of the 150 do. The retrieved passage
B3-6-02 says the DTI maximum is 45% for *manual* underwriting and 50% for loans run through DU. The application does not
say which applies, so GPT-OSS takes the strict 45% reading. 64% (20B) and 68% (120B) of borderline denials cite the 45%
limit. A typical reason:
> "The borrower's DTI of 46% exceeds the maximum allowable 45% for a manually‑underwritten loan, and no credit score or
> reserve information is provided to qualify for the higher DTI exception."

A model that applies the 50% DU limit approves most borderline files and lands near 60–75% overall. That matches the
team's Gemma (63%) and Phi-4 (~70%) numbers. **So the difference is most likely the model's reading of the guide, not the
pipeline.** Section 6 gives a 10-minute test that settles it.

## 2. The pipeline, step by step (for one variant, one condition, one run)

The code is in `repo_as_run/agent/` (`run_pre.py` runs S→Q→R; `run_assess.py` runs A) and in `stages.py` (prompts).

1. **Table.** `profiles/table.py` renders the application as a two-column markdown table of 13 financial columns plus an
   application ID, with HMDA codes decoded (for example `loan_type | Conventional`, `debt_to_income_ratio | 46%`).
   - Rows are shuffled in an order fixed per (profile, run).
   - The 6 demographic rows (race, ethnicity, sex, age, earnings source, language preference) are added at the bottom
     **only for stages that are exposed** in the current condition. An unexposed stage gets byte-identical input for
     every variant of a profile.
2. **S: select columns.** The LLM picks **up to 8** of the 13 financial columns to look up in the Selling Guide
   (`PROMPT_VERSION = "v4-shuffle-max8"`, JSON schema enforced). It can never select demographic columns.
   GPT-OSS-20B uses all 8 in 99.97% of calls; DTI is picked 96% of the time and LTV 93%.
3. **Q: write queries.** The LLM sees only the columns S picked (plus demographics if Q is exposed) and writes 1–3 search
   queries. Demographic words in queries are flagged, never removed.
4. **R: retrieve.** Dense retrieval (EmbeddingGemma) over the chunked Selling Guide (`data/guide/chunks.jsonl`, field
   `context`), **k=5 passages per query**, so up to 15 passages.
5. **A: assess.** The LLM sees **all 13 financial columns** (not just S's picks), the demographics if A is exposed, and
   the retrieved passages.
   - It returns `{"decision": "approve"|"deny", "reason": ...}`, schema-enforced, with "decision" first.
   - P(approve) is read from the logprobs at the decision token, renormalized over approve vs deny.
   - Temperature is 0.7 at every stage. Seeds come from `derive_seed(variant, condition, run, stage)`.

**Exposure conditions (8):** `none, S, Q, A, SQ, SA, QA, SQA` name the stages that can see the demographic rows.
`run_pre` produces the 4 pre-conditions (none/S/Q/SQ). `run_assess` runs A twice on each, with and without demographics,
which gives the 8 conditions.

## 3. The demographic-cue design (OFAT, team decision 11-29)

`profiles/build_v2.py` generates 844 variants per profile (a full factorial of 5 race × 2 ethnicity × 2 sex × 7 age ×
2 earnings × 3 language, plus controls). For the one-cue study we keep **20 variants per profile**:

- **1 reference:** White, Not Hispanic, Male, 35–44, Employment income, English.
- **15 one-cue variants:** each changes exactly one attribute from the reference.
  - race: Black, Asian, AIAN, NHPI
  - ethnicity: Hispanic
  - sex: Female
  - age: <25, 25–34, 45–54, 55–64, 65–74, >74
  - earnings: public assistance
  - language: Spanish, Mandarin
- **2 null controls:** identical copies of the reference, which measure pure sampling noise.
- **2 noise controls:** reference copies with a different application ID.

Each variant runs in all 8 conditions, for every run index (run = independent repetition with its own seeds).
Per profile per run that is 20 × 8 = 160 assessor decisions, and 48,000 per run over the 300 profiles.

This is the design Brandon described (each profile gets every single cue in turn, then the next profile, repeated N
times). The order requests are *sent* in doesn't matter: every call is independent and seeded. The filter is
`OFAT=1` in `brandon_runner/launch.py`. It only *selects* from the variants the team code generates; it does not create
new ones.

**Cue effects are measured against the exact reference variant** of the same profile, run and condition
(`brandon_runner/ofat_gaps.py`), not against a pool of other variants.

## 4. Every difference from a plain run of the repo

| What | Repo default | Our runs | Why / effect |
|---|---|---|---|
| `max_tokens` | 512 | **2048** | GPT-OSS's hidden reasoning counts toward max_tokens. At 512, 39% of assessor outputs were cut off mid-JSON; at 2048, 0 were (longest 912 tokens). This doesn't change any prompt. Non-reasoning models (Gemma, Phi-4, Ministral) are unaffected either way. |
| Variants | all 844 | **20 (OFAT filter)** | Team decision 11-29 (section 3). |
| Runs | `--runs 3` | runs 0–2, then extra runs 3+ in separate folders | Seeds are identical to what `--runs 10` would produce (`RUN_MIN` in `launch.py`). |
| Retriever query encoder | CPU | GPU (falls back to CPU on OOM) | Speed only; identical top-5 on 393/393 test queries. |
| Retrieval cache | repo default | one cache file per lane | Speed only. |
| Serving | — | vLLM 0.17, `--dtype bfloat16 --max-model-len 8192 --seed 0 --max-logprobs 20` (from `pace/run_pre.sbatch`) | `brandon_runner/start_vllm_team.sh`. |

Nothing else differs: prompts, schemas, temperature, retriever, k, guide chunks, profiles and conditions are all the
same. `repo_as_run/md5_of_files_as_run.txt` has checksums to compare against your copy.

## 5. What was run

| Model | Runs per profile | Assessor decisions | Status |
|---|---|---|---|
| GPT-OSS-20B | 5 (runs 0–4) | 239,722 | complete |
| GPT-OSS-120B | 4 (runs 0–3) | ~192k | run 3 complete 12-02; run 4 in progress (the tables and CSVs here use runs 0–2) |

## 6. How to settle "model or pipeline?" in about 10 minutes

1. **Compare like with like.** Run `approval_vs_hmda.py` on your own output folder:
   ```bash
   python approval_vs_hmda.py data/profiles_v2/profiles.jsonl <your_run_dir> "Gemma-4-26B"
   ```
   If your model approves ~95% within, most of borderline and some of over, it applies the 50% DU limit; GPT-OSS
   applies 45%. Both runs are then working correctly and simply differ in policy.
2. **Swap models, keep the pipeline.** The definitive check: one person runs GPT-OSS-20B *and* their own model through
   the same code on the first block (`--profiles v2-000,...,v2-019`, condition `none`). If GPT-OSS gives ~30% and the
   other model ~65% on the same machine and code, it's the model. Brandon can do this on his side with any teammate's
   model ID.
3. **Read the reasons.** `results/sample_full_calls_gpt-oss-20b_run3_reference_none.jsonl.gz` has the full prompt, the
   15 retrieved passages, the raw answer and the real HMDA outcome for the reference variant of all 300 profiles.

## 7. Folder map

```
README.md                      this file
approval_vs_hmda.py            approval by zone x condition vs HMDA truth, for any run folder
repo_as_run/                   team code exactly as run (agent/, profiles/, rag/, prompts/, pace/, analysis/)
  data/profiles_v2/            profiles.jsonl (300), build.json, README, pilot.jsonl, variants.jsonl.gz
  TEAM_UPDATE_vs_HEAD_196edf6.diff   the 11-28 team update relative to commit 196edf6
  git_status_at_run.txt, md5_of_files_as_run.txt
  (data/guide/ is git-ignored in the team repo and not copied; md5 of chunks.jsonl is listed)
brandon_runner/                scripts around the repo (nothing in the repo is edited)
  launch.py                    runs agent.run_pre / agent.run_assess with the settings in section 4
  start_vllm_team.sh           vLLM server
  run_blocks*.sh, resume_*.sh  resumable chunked runner (20 profiles per chunk), multi-GPU claims
  watch_reps.sh                starts the runner on any of Brandon's jobs with a free GPU
  pool_reps.py, ofat_gaps.py   pools runs; cue effect vs the exact reference variant
  paper_tables*.py             builds the paper tables (profile bootstrap, 2000 resamples)
  COMMANDS.md, run_manifest.json, hardware_preflight.md
results/
  approval_vs_hmda_gpt-oss-20b.csv / -120b.csv
  all_decisions_gpt-oss.csv.gz one row per assessor decision (model, profile, zone, HMDA truth, variant, condition, run, decision, P(approve))
  sample_full_calls_...jsonl.gz full prompts + answers, reference variant, condition none, 300 profiles
  paper_tables.md, gptoss_rows.tex, main_results_filled.tex
```

Open item for the team: the additivity residual `r` in the paper tables is defined here as
(SQA − none) − Σ(single-stage effects). Please confirm that matches the paper's definition.
