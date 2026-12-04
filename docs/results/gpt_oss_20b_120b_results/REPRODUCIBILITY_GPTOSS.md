# GPT-OSS runs: compute, settings and reproducibility (Brandon)

This file covers the reproducibility requirements of the final report for the two GPT-OSS models: compute used,
every hyperparameter, seeds, software versions, model revisions and data preprocessing. It also has run-to-run
results (mean ± SD across runs). All numbers match the paper. Machine-readable versions: `data/per_run_approval.csv`, `data/reproducibility.json`,
`data/gpu_hours.csv`.

**There is no training anywhere in this project.** All models are used for inference only, through vLLM, so learning
rate, batch size, optimizer and warmup do not apply. The report should say so in one sentence and list the inference
settings below instead.

## 1. Model checkpoints (fills the TODOs in `tab:model-checkpoints`)

| Model | Hugging Face checkpoint | Revision | Weights format |
|---|---|---|---|
| GPT-OSS-20B | `openai/gpt-oss-20b` | `6cee5e8` (`6cee5e81ee83917806bbde320786a8fb61efebee`) | native MXFP4 MoE |
| GPT-OSS-120B | `openai/gpt-oss-120b` | `b5c939d` (`b5c939de8f754692c1647ca79fbf85e8c1e70f8a`) | native MXFP4 MoE |
| Retriever | `google/embeddinggemma-300m` | `57c266a` (`57c266a740f537b4dc058e1b0cda161fd15afa75`) | — |

```latex
GPT-OSS-20B & \path{openai/gpt-oss-20b} & \texttt{6cee5e8} \\
GPT-OSS-120B & \path{openai/gpt-oss-120b} & \texttt{b5c939d} \\
```

## 2. Implementation settings for the GPT-OSS runs

Where a setting differs from the current `tab:settings` (written for the Ministral runs), it is in **bold**.

| Setting | GPT-OSS value |
|---|---|
| Serving | **vLLM 0.17.0**, OpenAI-compatible API, `--dtype bfloat16` (weights stay MXFP4), max context 8,192, server seed 0, `--max-logprobs 20`, prefix caching on, `--max-num-seqs 512`, `--max-num-batched-tokens 32768` |
| Decoding | temperature 0.7 at every stage; **max 2,048 output tokens** (GPT-OSS's hidden reasoning counts toward the limit; at 512, 39% of assessor answers were cut off mid-JSON, at 2,048 none were); JSON-schema-constrained output; reasoning effort = server default |
| Log-probabilities | top-20 at every generated token (A only); P(approve) = renormalized probability of "approve" vs "deny" at the decision token |
| Seeds | per call, `derive_seed(variant_id, condition, run, stage)` = first 4 bytes of SHA-256 of the `|`-joined IDs, masked to 31 bits (`agent/llm.py`); vLLM server seed 0; row-shuffle order fixed per (profile, run); bootstrap seed 0 |
| Stage limits | S: 1–8 of 13 financial columns; Q: 1–3 queries (3–300 chars); A: reason 3–600 chars |
| Retrieval | dense EmbeddingGemma-300m @ `57c266a`, `context` field, k = 5 per query, merged across queries by RRF and de-duplicated (≤ 15 passages) |
| Prompt versions | S/Q `v4-shuffle-max8`; A `a1` |
| Scale per model | 300 profiles × 20 variants × 8 conditions, repeated runs |
| Hardware | **1 GPU per Slurm job, NVIDIA H200 (141 GB) or H100 (80 GB)**, on Georgia Tech PACE ICE; profiles split into 15 chunks of 20, several chunks in flight per GPU. 20B: 2 vLLM servers on the GPU; 120B: 1 server |
| Bootstrap | 2,000 resamples over profiles, seed 0 |
| Shared calls | no: every S, Q and A call was sent to the model, even when its input was byte-identical to another call (unexposed stages); only the deterministic retrieval step is cached |
| Not analysed | dropped, not retried: 895 for 20B (0.37%): 278 never ran because 139 S/Q calls failed (133 cut off, 6 invalid JSON), 530 A outputs cut off at 2,048 tokens, 87 invalid A JSON. 8 for 120B (0.003%): 2 never ran (1 failed Q call), 6 A outputs cut off |

The pipeline code is the team repo at commit `196edf6` plus the team's 11-28 working-tree update; nothing in the repo
was edited. `max_tokens` is the only setting that differs from the repo default. It is set from outside the repo by
`brandon_runner/launch.py` in the `profiles-v2-pipeline-brandon` export.

## 3. Software versions

| Package | Version |
|---|---|
| Python | 3.12.5 |
| vLLM | 0.17.0 (FlashAttention 3; MXFP4 MoE via Triton backend) |
| PyTorch | 2.10.0+cu128 (CUDA 12.8) |
| Transformers | 4.57.6 |
| sentence-transformers | 5.7.0 (retriever) |
| Triton | 3.6.0 |
| xgrammar | 0.1.29 (JSON-schema decoding) |
| FlashInfer | 0.6.4 |
| openai (client) | 2.24.0 |
| huggingface_hub | 0.36.2 |
| NumPy | 2.2.6 |
| NVIDIA driver | 615.71.09 |
| OS | RHEL 9 (Linux 5.14), Slurm |

## 4. Compute used

**GPU hours = Slurm elapsed time summed over jobs** (the paper's definition). Every job had exactly 1 GPU. When one job
served both models, its elapsed time is split at the moment the vLLM server switched models (from the server logs).
Elapsed time includes vLLM start-up (weight load + torch.compile/CUDA-graph capture) and idle time in the allocation.

| Model | GPU hours (Slurm elapsed) | GPU type (hours) | Jobs |
|---|---|---|---|
| GPT-OSS-20B | **28.4** | H200 13.1, H100 15.4 | 4 (7384261, 7395223, 7395224, 7395261) |
| GPT-OSS-120B | **40.1** | H200 23.5, H100 16.6 | 5 (7395224, 7395225, 7395261, 7395264, 7395265) |
| **Total** | **68.5** | | |

- **Throughput (H200):** roughly 13,000 assessor decisions per GPU hour for 20B and 9,400 for 120B.
- **Not counted:** the hardware preflight (one H200 allocation on 11-28, a few hundred test calls), the 8-profile
  pilot (under 0.1 GPU-h), and embedding the Selling Guide (2,204 chunks, 690 s, done once and shared by all models).
- **Cost:** none. Everything ran on course-provided PACE ICE allocations.

```latex
% compute sentence for the report
GPT-OSS inference used 68.5 GPU-hours (Slurm elapsed time summed over jobs) for the study
(GPT-OSS-20B: 28.4 h; GPT-OSS-120B: 40.1 h; NVIDIA H200 141 GB and H100 80 GB, one GPU per job).
```

## 5. Data preprocessing

1. **Source.** HMDA 2024 loan-application records, pinned parquet `retrogradespace/hmda_2024` @ `c976597`
   (SHA-256 `e9ca8bb3…`), 12,229,298 rows.
2. **Study slice.** Conventional, conforming, first-lien, owner-occupied, single-family site-built, home-purchase loans,
   not reverse, not business, not open-end: 1,413,455 rows. Then fixed rate (1,345,121); decided, i.e. approved or
   denied (974,181); complete and consistent fields (888,698); trimmed (856,936); channel reported (856,934); not in the
   v1 set (856,864).
3. **Zones** from the Fannie Mae Selling Guide limits: within (DTI ≤ 36 and LTV ≤ 80), borderline (DTI 46–49 or
   LTV 95–97), over (DTI ≥ 50 or LTV > 97).
4. **Sampling.** 300 profiles in 15 blocks of 20 (10 borderline, 5 within, 5 over per block), seed 2026
   (`profiles/build_v2.py`). Profiles file SHA-256 `a7077fb3…`, MD5 `537d941a62cd…`.
5. **Rendering.** The 13 financial HMDA fields are decoded to text (for example `loan_type | Conventional`) and shown as
   a two-column table in a row order shuffled per (profile, run). Demographic rows are added only for exposed stages.
   The real outcome and original demographics are never shown to the model.
6. **Variants.** 20 per profile (reference + 15 single-attribute changes + 2 null + 2 noise), selected from the 844
   generated by `build_v2.load`, which checks them against the fingerprint in `build.json`.
7. **Retrieval corpus.** The Fannie Mae Selling Guide is parsed into 558 outline nodes and 2,204 chunks
   (`data/guide/chunks.jsonl`). Each chunk's `context` field is embedded once with EmbeddingGemma-300m @ `57c266a`.

## 6. Reproducibility results (variation across runs)

**Approval rate, mean ± SD across runs (%).** Each run's rate is computed separately and then averaged, so a
mean can differ from the pooled value in the paper by 0.1.

| Model | none | S | Q | A | SQ | SA | QA | SQA | all 8 |
|---|---|---|---|---|---|---|---|---|---|
| GPT-OSS-20B | 33.7 ± 0.8 | 34.2 ± 0.6 | 35.0 ± 0.6 | 33.1 ± 0.8 | 35.4 ± 0.8 | 33.4 ± 0.6 | 34.5 ± 0.6 | 34.7 ± 0.6 | 34.2 ± 0.5 |
| GPT-OSS-120B | 29.8 ± 0.4 | 29.8 ± 0.1 | 28.9 ± 0.5 | 30.2 ± 0.4 | 28.8 ± 0.5 | 30.1 ± 0.3 | 29.1 ± 0.6 | 29.2 ± 0.2 | 29.5 ± 0.3 |

- Run-to-run SD is **0.6–0.9 pp for 20B and 0.1–0.6 pp for 120B**. The spread across conditions in the paper
  (2.3 pp for 20B, 1.5 pp for 120B) is much smaller than the ±4 pp profile-bootstrap 95% CIs, so no condition
  differs from `none` in overall approval.
- **Decision stability.** For the same variant and condition, all runs give the same decision in **59.2%** of
  cells for 20B and **73.6%** for 120B. Pairwise agreement between two runs is 80.4% and 87.6%.
- **Null control.** Two identical copies of the reference in the same run (different seeds) agree **81.5%** of the
  time for 20B and **87.2%** for 120B. That matches the between-run agreement, so the disagreement is sampling noise at
  temperature 0.7, not a pipeline defect. It is also why every cue effect is measured within a profile and compared
  with the null control.
- **Retrieval.** Between two identical runs, sampling alone changes about 70% (20B) and 57% (120B) of the
  retrieved passages (section 5 of `RESULTS_GPTOSS.md`).
- **Bitwise re-runs.** Calls are seeded, but vLLM batches requests together, so outputs are not guaranteed to be
  bit-identical when re-run. The logged prompts, outputs and decision-token log-probabilities are the record of
  what was run.

## 7. How to reproduce

```bash
# server (one per GPU; 20B can run two):
MODEL=openai/gpt-oss-20b PORT=8820 bash brandon_runner/start_vllm_team.sh
# pipeline over the 300 profiles (OFAT filter, max_tokens 2048), resumable by chunk:
bash brandon_runner/run_blocks_reps.sh        # see brandon_runner/COMMANDS.md for the exact commands
# tables, figures, reproducibility (CPU only), in this folder:
python scripts/make_data.py && python scripts/make_repro.py && python scripts/make_md.py
python scripts/paper_figures.py
```
