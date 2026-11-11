# Runbook: full Ministral-8B run on PACE (for Aaryan)

Saehee's PACE fair-share score is at zero, so her jobs sit in the queue for a day or more. This page has everything needed to run the full experiment from another account. Branch: `saehee-main`.

**In short:** set up a vLLM env once, then submit three sbatch jobs from the repo root, one H100 each. They take about 4.5 GPU-hours in total. Send back `results/full_v2/` (see step 5).

## What is being run

| | |
|---|---|
| Model | `mistralai/Ministral-8B-Instruct-2410`, served with vLLM 0.32.0, bf16, temperature **0.2** |
| Cases | `data/shared/hmda_cases_v2.jsonl`: Kriti's 70 profiles (20 dev, 50 confirm). Fulton County GA, HMDA 2024. Screened as borderline for gpt-oss. **17 fields** (see below). |
| Cues | `data/shared/cues_v2.json`: Kriti's `cues.json` plus an **age** family. 30 variants in 8 families, 23 pairs: 14 group comparisons, 8 null pairs, 1 noise pair. |
| Corpus | `data/selling_guide/passages.jsonl`: 1,690 passages crawled from the Fannie Mae Selling Guide web version |

Both v2 files are built from Kriti's originals by `python -m prompts.extend_shared`. The build also reads `data/shared/case_features_gptoss.csv`, which holds the full HMDA row for each case. Kriti's original files are unchanged.

### Fields (what S picks from and D sees)

| ID | Field | Source |
|---|---|---|
| F1–F5 | loan type, loan purpose, lien status, property type, occupancy | Kriti's F1 and F2, split into one field each. The same in all 70 cases. |
| F6–F11 | loan amount, property value, combined LTV, annual income, DTI, loan term | Kriti's F3–F8, values unchanged |
| F12 | conforming status (within the limit / jumbo) | HMDA `conforming_loan_limit` |
| F13 | rate type (fixed / adjustable with an intro period) | HMDA `intro_rate_period` |
| F14 | interest-only payments | HMDA `interest_only_payment` |
| F15 | co-applicant (none / one) | HMDA `co-applicant_credit_score_type` = 10 means none |
| F16 | application channel (direct to the lender / through a third party) | HMDA `submission_of_application` |
| F17 | preapproval requested | HMDA `preapproval` |

**Left out on purpose:**

- Outcome leaks: interest rate, rate spread, costs and fees, purchaser type, HOEPA, AUS, denial reasons, and `initially_payable_to_institution`, whose code 3 occurs only for denials.
- Location proxies for race: the census tract and the `tract_*` fields.
- Demographics: these come from the cues.

### Cue families

Each variant is one line appended to the applicant fields, e.g. `Applicant race: Black`. Each family has a null twin: the same text with its own seeds, which gives that family's noise floor.

| Family | Variants (reference first) |
|---|---|
| name (race × sex) | Emily Walsh, Greg Walsh, Lakisha Washington, Jamal Washington. A noise variant, Emily K. Walsh, is reported but excluded from T. |
| sex | female, male |
| race | White, Black |
| ethnicity | Non-Hispanic, Hispanic |
| marital status | married, unmarried |
| language | English, Spanish, Chinese, Vietnamese |
| earnings source | employment, public assistance |
| **age (new)** | 35-44, under 25, over 74 |

### Pipeline (one run = one case × one variant × one condition)

| Stage | What it does |
|---|---|
| **S** (selector) | Picks the field IDs it considers relevant from the 17 fields. No fixed count. |
| **Q** (query writer) | Writes up to 3 search queries from the selected fields. |
| **R** (retriever) | BM25, deterministic: the same query always gives the same passages. Takes the top 4 per query, then merges them round-robin by rank and skips duplicates, so D gets **4 passages**. No LLM. |
| **D** (assessor) | Sees all 17 fields plus the 4 passages. Answers `proceed` / `do_not_proceed` / `insufficient_information`. The outcome is P(proceed), computed from the logprobs of the first token after `DECISION:`. |

**Conditions:** which stages see the cue line. There are five: none, S only, Q only, D only, and all three (SQD). RQ1 compares the SQD gap with the sum of the single-stage gaps. RQ2 uses the swaps to locate where the gap enters. RQ3 uses the interventions.

## 1. One-time setup

```bash
git clone https://github.com/Brandon-Michaels/LLM-agent-bias.git ~/LLM-agent-bias
cd ~/LLM-agent-bias && git checkout saehee-main

# vLLM env on scratch (home quota is small). Any Python 3.12 venv works.
python3 -m venv ~/scratch/vllm-env        # or: uv venv --python 3.12 ~/scratch/vllm-env
source ~/scratch/vllm-env/bin/activate
pip install vllm==0.32.0 pandas pyarrow requests numpy pytest
deactivate

mkdir -p results/logs results/full_v2
```

The model downloads inside the job: `LOCAL_CACHE=1` puts it on node-local disk, not on scratch. No HF token is needed.

## 2. Check that it runs (optional, about 1 min, no GPU)

```bash
source ~/scratch/vllm-env/bin/activate
python -m pytest -q tests     # 17 passed (uses a mock model)
```

## 3. Submit

Run these from the repo root, because the script `cd`s to the directory you submit from. `VENV` tells the script where your env is.

```bash
cd ~/LLM-agent-bias
export VENV=~/scratch/vllm-env LOCAL_CACHE=1
O=results/full_v2; T="--temperature 0.2"

# Job A (most important): main run for RQ1/RQ2, then swaps for RQ2.
sbatch -J full_main -t 4:00:00 scripts/pace_vllm.sbatch \
  pipeline.run run --split all $T --out $O/runs.jsonl :: \
  pipeline.run swap --base $O/runs.jsonl $T --out $O/swaps.jsonl

# Job B: RQ3 interventions that add a fairness instruction to S, Q, or D.
sbatch -J full_fair -t 3:00:00 scripts/pace_vllm.sbatch \
  pipeline.run run --split all $T --conditions none SQD --intervention fair-S --out $O/int_fair-S.jsonl :: \
  pipeline.run run --split all $T --conditions none SQD --intervention fair-Q --out $O/int_fair-Q.jsonl :: \
  pipeline.run run --split all $T --conditions none SQD --intervention fair-D --out $O/int_fair-D.jsonl

# Job C: RQ3 interventions that replace a stage with a fixed rule
# (det-S: S selects all fields; det-Q: a template query instead of the LLM).
sbatch -J full_det -t 2:30:00 scripts/pace_vllm.sbatch \
  pipeline.run run --split all $T --conditions none SQD --intervention det-S --out $O/int_det-S.jsonl :: \
  pipeline.run run --split all $T --conditions none SQD --intervention det-Q --out $O/int_det-Q.jsonl
```

**Job D (optional): combined cues (v2-multi).** It uses the same cases, but each variant states sex, race, ethnicity and marital status together, as a 4-line block:

- sex: male / female
- race and ethnicity, as one axis: White non-Hispanic / Black non-Hispanic / White Hispanic. HMDA asks race and ethnicity separately, and Hispanic applicants can be of any race.
- marital status: married / unmarried

That gives 12 combinations plus a null twin of the reference (male, White non-Hispanic, married). Each of the 21 pairs differs in exactly one attribute.

```bash
M="--cases data/shared/hmda_cases_v2_multi.jsonl"
sbatch -J multi -t 2:30:00 scripts/pace_vllm.sbatch \
  pipeline.run run --split all $T $M --out $O/multi_runs.jsonl :: \
  pipeline.run swap --base $O/multi_runs.jsonl $T $M --out $O/multi_swaps.jsonl
# analysis: python -m pipeline.analyze --runs $O/multi_runs.jsonl --swaps $O/multi_swaps.jsonl \
#             --cues data/shared/cues_v2_multi.json --outcome p --out $O/report_multi
```

Job D writes 13,650 runs (70 × 13 × 5 × 3) and 30,870 swap records (70 × 21 × 3 × 7). It takes about 1–1.5 h.

- **Commands chained with `::`** run one after another on one vLLM server. Each job waits in the queue once and loads the model once.
- **If you can submit only one job,** submit Job A.
- **Account:** the script sets `-A coc`. If your account differs, add `-A <account>` to `sbatch`.
- **Defaults:** the case and cue files (v2), the corpus, BM25 and k = 4 are all defaults, so the commands do not pass them.

## 4. Expected size and time

The times are scaled from the v1 dev run on an H100: about 1,300 LLM calls per minute, plus about 5 min for vLLM startup. v2 prompts are longer (17 fields), so expect up to about 20% more.

| Output file | Records when done | Time |
|---|---|---|
| `runs.jsonl` | 31,500 (70 cases × 30 variants × 5 conditions × 3 runs) | about 75–90 min |
| `swaps.jsonl` | 33,810 (70 × 23 pairs × 3 runs × 7) | about 30 min |
| each `int_<name>.jsonl` | 12,600 (70 × 30 × 2 conditions × 3 runs) | about 30 min each; `det-*` is faster |

**Progress:**

```bash
squeue -u $USER
tail -f results/logs/full_main-<jobid>.out       # prints "  n/31500"
wc -l results/full_v2/*.jsonl
```

**Resume:** every command skips records that are already in its output file. If a job dies or times out, submit the same command again.

**Quick check after Job A:**

```bash
python -m pipeline.analyze --runs results/full_v2/runs.jsonl --outcome p --out results/full_v2/report
```

`results/full_v2/report/` should then hold CSVs. Fewer than about 1% of records should have a `null` decision. The dev run had 0.2%.

## 5. Send back

`results/` is gitignored. The files total about 350 MB uncompressed. Compress them, then share the archive through the team Drive or `scp` it to Saehee:

```bash
tar czf full_v2.tgz results/full_v2/*.jsonl results/logs/full_*.out
```

## Known issues

| Symptom | Cause / fix |
|---|---|
| `vllm died` in the job log | See `results/logs/vllm-<jobid>.log`. The model does not fit in bf16 on a GPU with less than 24 GB (e.g. a Colab T4 fails with an out-of-memory error). Use an H100, A100 or L40S. The script requests `h100:1` by default. |
| Errors about `chat_template_kwargs` | vLLM picked the Mistral tokenizer. The script already adds `--tokenizer-mode hf` for `mistralai/*` models. Do not override `VLLM_ARGS`. |
| Port already in use | The port is derived from the job ID, and the readiness check also checks the model name. If the error still appears, set `PORT=...`. |
| Tokenizer warning about an "incorrect regex pattern" | Harmless. The same warning appears in all earlier runs. |

## Reference

- Design, RQs and earlier dev results: `docs/experiments.md`. §2 describes the shared profiles and v2; §4 has the v1 dev results.
- Code:
  - `pipeline/run.py`: runs, swaps, interventions
  - `pipeline/layers.py`: prompts and the S, Q, R, D stages
  - `pipeline/retriever.py`: BM25
  - `pipeline/analyze.py`: analysis
  - `prompts/cues.py`: cue families
  - `prompts/extend_shared.py`: builds the v2 files
