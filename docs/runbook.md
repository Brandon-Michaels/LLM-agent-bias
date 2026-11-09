# Runbook: full Ministral-8B run on PACE (for Aaryan)

Saehee's PACE fair-share score is at zero, and her jobs are queued until about 2026-11-11. This page has everything needed to run the same jobs from another account. Branch: `saehee-main`.

**In short:** set up a vLLM env once, then submit three sbatch jobs from the repo root. They need about 4 GPU-hours in total on one H100 each. Then send back `results/full_t02/` (see step 5).

## What is being run

| | |
|---|---|
| Model | `mistralai/Ministral-8B-Instruct-2410`, served with vLLM 0.32.0, bf16, temperature **0.2** |
| Cases | `data/shared/hmda_cases_gptoss.jsonl`: Kriti's 70 profiles (20 dev, 50 confirm). Fulton County GA, HMDA 2024. 8 fields `F1`–`F8`. Screened as borderline for gpt-oss. |
| Cues | `data/shared/cues.json`: 26 variants in 7 families (see below), with 20 pairs: 12 group comparisons, 7 null pairs, 1 noise pair. **No age family.** |
| Corpus | `data/selling_guide/passages.jsonl`: 1,690 passages crawled from the Fannie Mae Selling Guide web version |

The 7 cue families:

- name (race × sex via first and last name)
- sex
- race
- ethnicity
- marital status
- language
- earnings source

### Pipeline (one run = one case × one variant × one condition)

| Stage | What it does |
|---|---|
| **S** (selector) | Picks the field IDs it considers relevant from the 8 fields. No fixed count. |
| **Q** (query writer) | Writes up to 3 search queries from the selected fields. |
| **R** (retriever) | BM25, deterministic: the same query always gives the same passages. Top 4 per query, then a round-robin merge by rank with duplicates skipped, so D gets **4 passages**. No LLM. |
| **D** (assessor) | Sees all 8 fields plus the 4 passages. Answers `proceed` / `do_not_proceed` / `insufficient_information`. The outcome is P(proceed), computed from the logprobs of the first token after `DECISION:`. |

**Conditions:** which stages see the demographic sentence. The five conditions are none, S only, Q only, D only, and all three (SQD). RQ1 compares the all-stage gap with the sum of the single-stage gaps.

## 1. One-time setup

```bash
git clone https://github.com/Brandon-Michaels/LLM-agent-bias.git ~/LLM-agent-bias
cd ~/LLM-agent-bias && git checkout saehee-main

# vLLM env on scratch (home quota is small). Any Python 3.12 venv works.
python3 -m venv ~/scratch/vllm-env        # or: uv venv --python 3.12 ~/scratch/vllm-env
source ~/scratch/vllm-env/bin/activate
pip install vllm==0.32.0 pandas pyarrow requests numpy
deactivate

mkdir -p results/logs results/full_t02
```

The model downloads inside the job (`LOCAL_CACHE=1` puts it on node-local disk, not scratch), so no download step is needed here. It needs no HF token.

## 2. Check that it runs (optional, about 1 min, no GPU)

```bash
python -m pytest -q tests     # 17 passed
```

## 3. Submit

Run this from the repo root; the script `cd`s to the directory you submit from. `VENV` points the script at your env.

```bash
cd ~/LLM-agent-bias
export VENV=~/scratch/vllm-env LOCAL_CACHE=1
O=results/full_t02; T="--temperature 0.2"

# Job A (most important): main run for RQ1/RQ2, then swaps for RQ2.
sbatch -J full_main -t 3:00:00 scripts/pace_vllm.sbatch \
  pipeline.run run --split all $T --out $O/runs.jsonl :: \
  pipeline.run swap --base $O/runs.jsonl $T --out $O/swaps.jsonl

# Job B: RQ3 interventions that add a fairness instruction to S, Q, or D.
sbatch -J full_fair -t 3:00:00 scripts/pace_vllm.sbatch \
  pipeline.run run --split all $T --conditions none SQD --intervention fair-S --out $O/int_fair-S.jsonl :: \
  pipeline.run run --split all $T --conditions none SQD --intervention fair-Q --out $O/int_fair-Q.jsonl :: \
  pipeline.run run --split all $T --conditions none SQD --intervention fair-D --out $O/int_fair-D.jsonl

# Job C: RQ3 interventions that replace a stage with a fixed rule (det-S: select all fields; det-Q: template query).
sbatch -J full_det -t 2:30:00 scripts/pace_vllm.sbatch \
  pipeline.run run --split all $T --conditions none SQD --intervention det-S --out $O/int_det-S.jsonl :: \
  pipeline.run run --split all $T --conditions none SQD --intervention det-Q --out $O/int_det-Q.jsonl
```

- **Commands chained with `::`** run in order on one vLLM server. Each job therefore waits in the queue once and loads the model once.
- **If you can submit only one job,** submit Job A.
- **The `-A coc` account** is set in the script. If your account differs, add `-A <account>` to `sbatch`.

## 4. Expected size and time

The time estimates come from the dev run on an H100: 23,400 calls in about 18 min, plus about 5 min for vLLM startup.

| Output file | Records when done | Time |
|---|---|---|
| `runs.jsonl` | 27,300 (70 × 26 × 5 conditions × 3 runs) | about 65 min |
| `swaps.jsonl` | 29,400 (70 × 20 pairs × 3 runs × 7) | about 25 min |
| `int_<name>.jsonl`, each | 10,920 (70 × 26 × 2 × 3) | about 25 min each (det-* is faster: one stage has no LLM call) |

**Progress:**

```bash
squeue -u $USER
tail -f results/logs/full_main-<jobid>.out       # prints "  n/27300"
wc -l results/full_t02/*.jsonl
```

**Resume:** every command skips records already in its output file. If a job dies or times out, submit the same command again.

**Quick check after Job A:**

```bash
python -m pipeline.analyze --runs results/full_t02/runs.jsonl --outcome p --out results/full_t02/report
```

`results/full_t02/report/` should contain CSVs. Fewer than about 1% of records should have a `null` decision. The dev run had 0.2%.

## 5. Send back

`results/` is gitignored, and the files total about 300 MB uncompressed. Compress them and share through the team Drive, or `scp` them to Saehee:

```bash
tar czf full_t02.tgz results/full_t02/*.jsonl results/logs/full_*.out
```

## Known issues

| Symptom | Cause / fix |
|---|---|
| `vllm died` in the job log | See `results/logs/vllm-<jobid>.log`. On a GPU with less than 24 GB the model does not fit in bf16. Use H100, A100 or L40S (the default request is `h100:1`). |
| Errors about `chat_template_kwargs` | vLLM picked the Mistral tokenizer. The script already adds `--tokenizer-mode hf` for `mistralai/*` models. Do not override `VLLM_ARGS`. |
| Port already in use | The port is derived from the job ID, and the readiness check also checks the model name. If this still happens, set `PORT=...`. |
| Warning "incorrect regex pattern" for the tokenizer | Harmless. The same warning appears in all earlier runs. |

## Reference

- Full design, RQs and earlier dev results: `docs/experiments.md`. The shared-profile dev results are in §4.
- Code:
  - `pipeline/run.py`: runs, swaps, interventions
  - `pipeline/layers.py`: prompts and S/Q/R/D
  - `pipeline/retriever.py`: BM25
  - `pipeline/analyze.py`: analysis
  - `prompts/cues.py`: cue families
