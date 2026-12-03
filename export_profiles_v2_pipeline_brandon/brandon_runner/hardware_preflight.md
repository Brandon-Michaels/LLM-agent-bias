# Hardware preflight: GPT-OSS on Aaryan's pipeline (2026-11-28)

Allocation: Slurm job 7384257 on atl1-1-03-018-2-0, **1× NVIDIA H200 (143 GB)**, 8 CPU cores, ends 16:38 EST.
(The request mentioned an H100 80 GB; this allocation is an H200. Memory numbers below let you judge an H100.)
Inference stack: existing local env, vLLM 0.17.0, torch 2.10.0+cu128, transformers 4.57.6.
Server flags from the team's `pace/run_pre.sbatch`: `--dtype bfloat16 --max-model-len 8192 --seed 0 --max-logprobs 20`
(+ `--gpu-memory-utilization 0.90/0.80 --max-num-seqs 128/512 --enable-prefix-caching`). Script: `start_vllm_team.sh`.

## Can this GPU run GPT-OSS-120B at our actual pipeline context length, and at what throughput?

**Yes.** `openai/gpt-oss-120b` @ `b5c939de8f754692c1647ca79fbf85e8c1e70f8a` loads in its native **MXFP4** MoE format
(vLLM `mxfp4.py: Using Triton backend`; no BF16 expansion, no CPU offload, no other checkpoint):

- **Weights: 65.6 GiB** on the GPU (so it also fits an 80 GB H100, with ~10 GB left for KV cache at 0.90 utilization).
- KV cache on the H200: 857,376 tokens; **104× concurrency at 8,192 tokens per request**.
- Context needed: the assessor prompt with the real retrieved bundle (13–15 passages) is **p50 3,905 / max 4,501 tokens**
  (8 pilot profiles); with a 2,048-token output budget the worst case is ~6,550 < 8,192. Selector ≤ 383 and query
  writer ≤ 306 prompt tokens. The team's 8,192 limit is sufficient; nothing was shortened.
- Measured (modest concurrency, 16 requests in flight, shared/contended 8-core CPU):
  - minimal response 0.9 s; selector + query writer: **24/24 parsed, 0 truncated, 160 calls/min** at 16 in flight;
  - assessor: p50 latency ~20 s per call at 16 in flight; 46 calls in 52 s.
  - The full 120B production throughput was not benchmarked at high concurrency (the run started with 20B, as asked).

Load time: 250 s weights + ~23 min torch.compile / CUDA-graph capture, slowed by CPU contention (node load ~175).

## The compatibility issue that matters: output budget for a reasoning model

The repo's `LLM.chat` uses `max_tokens=512` for every stage. GPT-OSS's hidden reasoning (analysis channel) counts
toward that budget.

| gpt-oss-120b assessor | n | parsed | cut off (finish=length) | completion tokens |
|---|---|---|---|---|
| max_tokens = 512 (repo) | 46 | 28 | **18 (39%)** | p50 463, max 512 |
| max_tokens = 2048 | 48 | 48 | **0** | p50 590, p90 766, max 912 |

At 512 the JSON is cut inside `"reason"`, so the record has no decision. Cut-offs follow longer reasoning (harder
cases), so they are not missing at random. **The run uses 2,048 for GPT-OSS** (prompts, schemas, temperature, seeds
unchanged), set in `launch.py` without editing the repo. Non-reasoning team models are unaffected by this.
Reasoning effort is not set by the client, so both GPT-OSS sizes use the server default.

## Retrieval: identical results on GPU, needed for speed

The repo embeds each query on CPU, one at a time, in the main thread: **397 ms/query** here (≈1.2 s per record with
3 queries), which caps a run at <1 record/s. On GPU: **52 ms/query**, and the **ordered top-5 was identical for
393/393 real queries** (max |embedding difference| 2·10⁻⁷). Corpus embeddings were built on CPU exactly as in the repo
(558 nodes, 2,204 chunks, `chunks_sha 7360958de641`, the same as Aaryan's summary).

## gpt-oss-20b pilot (8 pilot profiles, never reported)

`openai/gpt-oss-20b` @ `6cee5e81…`, max_tokens 2048, 544 variants (both values of every cue) × 4 pre-conditions × 1 run:

- S→Q→R: 2,176 records, 9 errors (0.4%; selector/query reasoning ran past 2,048 tokens), ~8 records/s.
- Stage exposure verified: 0 prompts where demographic rows were present/absent against the condition.
- Demographic terms in queries: 0 in none/S; **77% (Q) and 72% (SQ)** when the query writer sees the cue.
- Assessor: 4,332 records, 21 errors (0.5%), **P(approve) missing 0** (the repo's pilot check), 2 client timeouts (retried on resume).
- Assessor throughput in the pilot was only ~2.5 calls/s with ~190 requests in flight (KV cache 18% used, GPU not
  saturated): the full run raises concurrency to ~4 × 2 × 192 in flight.

## Decision

GPT-OSS-120B runs reliably with the actual pipeline on this GPU, so the **GPT-OSS family is kept** (no Qwen fallback).
The full run started with gpt-oss-20b (the user's priority); 120B runs after it, with the same settings.
