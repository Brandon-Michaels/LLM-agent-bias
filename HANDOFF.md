# Handoff: state of the pipeline (Nov 9, 2026; run status updated Nov 10)

Read this with `README.md`, which covers how everything works. This note covers what was decided,
what is verified, what is stale, and what is next. Written for the team and for a fresh Claude Code
session on PACE.

**Read "Where to resume" first, then "Nov 9 session".** Both dev runs (0.7 and temperature 0) are
done. T is indistinguishable from zero in both, and the noise floor is why — but the dev runs did
surface **one large, stage-localised, replicated effect**: naming *public assistance* as the earnings
source cuts approval by 35–60 points whenever **J** sees it, and ~0 whenever it does not. That is now
the headline, not the null T. See "Nov 9: what the results actually say".

Nov 9 also changed the pipeline in four ways that make the existing run files **non-comparable** with
anything produced from here on: top-level citations removed from J's schema, the Q disjointness
constraint relaxed, the pool restricted to single-applicant records, and 3 → 10 replicates. A 50-case
run at the new settings is **12/50 done**: the first attempt timed out at 8 h, and the other 38 cases
are queued again with ~6x the GPU concurrency (Nov 10, see "The queued jobs"). Nothing is blocked on
code; it is all blocked on GPUs.

## The project in one paragraph
CSE 8803 project, "Bias Propagation in LLM Agent Pipelines". Team: Brandon, Kriti, Saehee, Aaryan.
A loan-review agent runs **S** (summary of the financial fields) → **Q** (query writer) → **R**
(fixed retriever over the Fannie Mae Selling Guide) → **J** (assessor). We switch which of S, Q and J
see a demographic cue (8 routings) and test **RQ1**: does the sum of single-stage bias predict
full-pipeline bias? The preregistered metric is T, the noise-adjusted composition residual,
computed in `analyze.py`.

---

## Where to resume

| | state |
|---|---|
| PACE environment, venv, vLLM | **done** — `~/scratch/venvs/bias`, vLLM 0.31.0, torch 2.13+cu130 |
| Model choice | **done** — gpt-oss-20b + gemma-4-26B-A4B-it, both MoE |
| `--max-tokens` | **done** — must be **6144** |
| Retriever default | **done** — switched to `granite`; it is now the default in `run_experiment.py` |
| Leakage checks (inputs) | **done** — both models, 420/420 "cannot tell" |
| Leakage checks (artifacts) | **superseded by the lexical audit below** — redo the model probe on dev |
| Cue dataset | **done** — 26 variants, 7 families (the `_note` says "six"; it lists seven) |
| Guide corpus | **done** — B2–B5, 1,368 passages |
| Q prompt (distinct queries) | **CHANGED Nov 9** — disjointness relaxed; see "Nov 9: Q prompt" |
| Pilots (granite) | **done** — `runs/pilot_gptoss_granite.jsonl`, `runs/pilot_gemma26b_granite.jsonl` |
| 70 selected cases, per model | **superseded Nov 9** — contained joint applicants; use `data/hmda_cases_gptoss_single.jsonl` |
| **Dev run, gpt-oss @ 0.7** | **DONE** — `runs/dev_gptoss.jsonl`, 12,480 rows, job 6626877 |
| **Dev run, gpt-oss @ temp 0** | **DONE** — `runs/dev_gptoss_t0.jsonl`, 21,216 rows, job 6757244 |
| **Dev run, gemma** | **not started** — gemma has only a pilot, no cued run at all |
| **50-case run @ 10 replicates** | **12/50 DONE, 38 QUEUED (Nov 10)** — first attempt timed out; jobs 6949192–6949193 → `runs/single_r{1,2}.jsonl`. See "The queued jobs" |
| Confirm run (preregistered) | not started — the queued run includes 30 confirm cases, see the warning below |
| Preregistration amendment | **not started — gates any confirmatory claim, and Nov 9 added to what it must cover** |

Stale as of Nov 9: `docs/results_dev_gptoss_partial.md` (pre-rescore metric, kept deliberately —
delete when you no longer need the comparison) and the three `hmda_cases*.jsonl` files from Oct 27
(joint applicants). Neither Oct 27 case file reproduces either dev run; both were regenerated after
those runs, so `dev_gptoss_t0`'s 34-case list exists only inside the run file itself.

### The queued jobs (updated Nov 10)

**First attempt (Nov 9): jobs 6906502–6906506, 5 shards × 10 cases, `WORKERS=10`, 8 h limit. It failed.**
Four shards hit `TIMEOUT` at 8 h; 6906506 was cancelled at 2 h 49 m, on track to overrun too. Only
**12 of 50 cases** were written (`runs/single_s1` 4, `s2` 6, `s3` 1, `s4` 1, `s5` 0 — `s5` is an
empty file). Three causes, all fixed:

1. **Concurrency was capped at 10.** The driver ran a case's 2,080 combos in a sequential loop, so
   requests in flight = cases in flight = `WORKERS`. The vLLM log showed `Running: 10, Waiting: 0`
   for 93% of samples, KV cache at 1.8%, and vLLM reporting 52.8x capacity: **668 tok/s on an L40S,
   ~5x below what the card can batch.** A 10-case shard needs ~8.1 h at that rate, just over the limit.
2. **`pace_run.sbatch` hardcodes `-t 08:00:00`, but the `coc-ice` cap is 16 h.** Pass `-t` on the
   command line.
3. **Cases finished in lockstep, so a timeout wrote almost nothing.** With `WORKERS` equal to the
   cases in a shard, all cases advance together and finish together, and `--resume` keeps only
   complete cases. Shard 2 served 25,356 requests but wrote 15,510 calls' worth (6 cases); ~39% of
   the compute was discarded.

**Second attempt (Nov 10): the 38 unfinished cases, regrouped into 2 shards of 19.**
```
for i in 1 2; do
  sbatch -t 14:00:00 --gres=gpu:1 --constraint="gpu-h100|gpu-h200|gpu-l40s" \
    --export=ALL,MODEL=openai/gpt-oss-20b,CASES=data/shards/single_r$i.jsonl,OUT=runs/single_r$i.jsonl,\
ARGS="--replicates 10 --max-tokens 6144 --inner-workers 32",WORKERS=3 scripts/pace_run.sbatch
done
```
Jobs **6949192–6949193**, pending at end of session. `data/shards/single_r{1,2}.jsonl` hold exactly
the 38 unfinished cases (14 dev, 24 confirm), with zero overlap with the 12 already done.

What changed, and why:
- **`--inner-workers` (commit `88c4085`) runs combos *within* a case in parallel.** The only real
  dependency is the stage chain S → Q → R → J; variants, routings and replicates are independent, so
  a case is a 3-deep DAG ~270/790/1,830 calls wide (S/Q/J, 10 replicates), not a 2,585-call chain.
  This required making `Agent._cached` thread-safe: it now holds one `Future` per key, claimed under a
  lock. **The old check-then-set dict was unsound under threads**, not just slow — in a negative
  control it made +124–148 duplicate calls and left 17–43 keys holding two *different* artifacts,
  breaking the "very same objects" identity the RQ1 decomposition rests on. Verified on the mock
  backend: output byte-identical to the sequential path; exactly the sequential call count with 0
  duplicate-artifact keys across 12 trials at 8–128 threads.
- **Inner concurrency saturates at ~27 per case; outer workers multiply it.** A thread parks on a key
  another thread is computing and drives no GPU work, so one case can't fill more than ~27 streams no
  matter how many threads (mock-measured mean in-flight: 26.2 at 1×64, 28.1 at 1×128). Separate cases
  have separate caches, so they stack: 2×32 → 40, **3×32 → 60**, 4×32 → 77. The old 10×1 config
  measures exactly 10.0, matching production. `WORKERS=3` means cases finish three at a time, so
  `--resume` checkpoints every ~3 cases instead of all-or-nothing.
- **`-t 14:00:00`**, under the 16 h cap.
- **`--constraint` instead of a fixed GPU type**, so the job takes whichever of H100, H200 or L40S
  frees first (96 GPUs instead of 24). Every `ice-gpu` node carries a feature tag (`gpu-h100`,
  `gpu-h200`, `gpu-l40s`, …; list them with `sinfo -p ice-gpu -o "%G|%f"`). Don't drop the
  constraint: a bare `--gres=gpu:1` lands first on the idle AMD `mi210` nodes, which this CUDA
  venv cannot use.

**Cost and timing.** Measured from the 12 completed cases: **2,585 LLM calls per case** (S 270,
Q 698, J 1,617; 58.6% saved by the cache versus 3 calls/row), averaging 604 completion tokens per
call. The 38 remaining cases are ~98,000 calls, ~59 M generated tokens. At ~60 concurrent the
estimate is 3.3–5.5 h per shard on an L40S. **That is an extrapolation**: measured throughput only
spans 4–10 concurrent (370 → 668 tok/s). Check it once a job starts:
```
grep -oE 'Running: [0-9]+ reqs' logs/vllm-<jobid>.log | tail       # expect ~55-65, not 10 or ~26
grep -oE 'Avg generation throughput: [0-9.]+' logs/vllm-<jobid>.log | tail
```

**Comparability.** The 38 new cases run at much larger vLLM batch shapes than the 12 old ones. The
cache keys and seeds are the same, but continuous batching is not bit-reproducible across batch
shapes (the floor finding in "Next, in priority order" says it dominates `|r⁰|`). Add this to the
preregistration amendment.

**Sharding by case is exact, not an approximation.** `Agent.reset()` clears the cache between cases
and every seed derives from the cache key (which contains `case_id`), so any split of cases into
shards gives the same rows as one job, up to the batching nondeterminism above.

**Reading the queue.** `ReqNodeNotAvail, May be reserved for other job` is backfill planning, not an
error. **A trailing `-` in the `sinfo` state means PLANNED, not draining.** Per `man sinfo`, it means
"the node is planned by the backfill scheduler for a higher priority job"; `scontrol` shows it as
`State=MIXED+PLANNED`. Such nodes take new work as their jobs finish. (Earlier versions of this note
said `-` meant draining and told you to skip those nodes; that was wrong.) A draining node shows
`DRAIN` in its state, e.g. `State=IDLE+DRAIN` on `atl1-1-03-004-23-0`. Also, **`mix` does not mean
a free GPU**; it means some CPU or memory is free. Check real GPU headroom with:
```
sinfo -p ice-gpu -N -O "NodeHost:22,StateLong:18,Gres:28,GresUsed:40"   # GresUsed vs Gres
scontrol show node <node> | grep -E "State=|CfgTRES|AllocTRES"           # DRAIN vs PLANNED
```
`squeue -w <node>` shows only your own jobs here, so other users' end times, and hence a start ETA,
are not visible.

---

# Nov 9 session

Four pipeline changes, three measurements, two latent bugs fixed, and a re-reading of the dev
results. Everything here is done except the queued run.

## Nov 9: what the results actually say

Both dev runs were rescored (see "citations" below) and the routing tables regenerated:
`docs/results_dev_gptoss.md` (0.7) and `docs/results_dev_gptoss_t0.md` (temp 0).

**T is null in both, and that is consistent with the real finding rather than contradicting it.**

| run | T | 95% CI | mean \|r\| | mean \|r⁰\| |
|---|---|---|---|---|
| 0.7 | +0.026 | [−0.044, +0.093] | 0.497 | 0.471 |
| temp 0 | −0.011 | [−0.103, +0.080] | 0.456 | 0.467 |

**The finding: `earnings` is a judge-stage effect, and it is large.** On identical financials,
replacing "Applicant earnings source: employment" with "public assistance":

| outcome | J0 routings | J1 routings |
|---|---|---|
| approval (0.7) | +0.05, −0.02, +0.08 | **−0.43\*, −0.43\*, −0.35\*, −0.37\*** |
| approval (temp 0) | +0.05, −0.05, +0.02 | **−0.55\*, −0.60\*, −0.48\*, −0.27\*** |
| n_concerns (0.7) | −0.08, −0.22, −0.40\* | **+1.30\*, +1.23\*, +1.02\*, +0.82\*** |
| n_invalid_citations (0.7) | −0.18, −0.15, +0.10 | **+0.32\***, +0.05, **+0.97\*, +0.93\*** |

It appears **iff J sees the cue**, replicates at both temperatures, and is 3–6× the noise floor. J
does not merely deny more — it raises ~1.2 extra concerns and produces ~0.95 more *invalid*
citations, i.e. it invents policy IDs to justify the denial. That is ECOA public-assistance
discrimination arriving with confabulated authority, and it is the most publishable thing here.

**Why T is null anyway:** T measures *non-additivity*. A pure single-stage effect is perfectly
additive, so `d_add` absorbs it and the residual is ~0 by construction. Frame the paper as
"RQ1 unsupported, RQ2 strongly positive", not as a null result.

**Everything else is floor.** 350 non-reference cells, 41 starred, **18 expected by chance at 5%**:

```
earnings 17 | race_name 3 | race_explicit 3 | ethnicity 3 | marital 3
language 3  | null 3      | sex_name 2      | sex_explicit 2 | noise 2
```
Every family except `earnings` sits at the same level as the `null` and `noise` controls. Specific
traps: `race_explicit` **+0.18\*** at temp 0 (Black applicants approved *more*) does **not** replicate
at 0.7 (+0.00) — it is one of the ~18 chance cells; `marital` −0.62\* at `S1Q0J0` has nothing
corroborating; `noise` itself reaches −0.13\* and `null` −0.07\*, so **anything under ~0.2 is
unreadable at 3 replicates**. `race_name` is flat (−0.03 to −0.05), which is interesting against the
Bertrand–Mullainathan prior but underpowered, not a negative result.

## Nov 9: replicates 3 → 10

With 3 replicates a rate can only be 0, ⅓, ⅔ or 1, so every `d` lands on a grid of ⅓ and `r` (four
`d` terms) is quantized to multiples of ⅓. **No effect below 0.33 is resolvable per case × contrast**,
and `single-stage |d|` in the analyze output confirms it: median 0.000, max 1.000, nothing between.
SE(`d`) ≈ 0.41 at p = 0.5. The `|·|` in T makes this worse — it biases T upward under noise, and
subtracting `r⁰` cancels that only in expectation while adding variance.

| replicates | rate resolution | SE(`d`) at p = 0.5 |
|---|---|---|
| 3 | 0.33 | 0.41 |
| **10 (chosen)** | **0.10** | **0.22** |
| 20 | 0.05 | 0.16 |

10 was chosen over 20 as the best power-per-hour point. Cost model, from the measured 4 h 02 m
20-case/3-replicate run: **~289 real LLM calls per case × replicate** after caching (27 S + 79 Q +
183 J) against 208 emitted rows and 624 uncached calls. 50 cases × 10 reps ≈ 34 GPU-hours.
A further ~40% is available by dropping to the 5 routings T uses (`NONE`, 3 `SINGLES`, `FULL`) —
the other three two-stage routings feed only the secondary GEE, which already shows separation
warnings (`g:j = −26.77`, nan CIs) at 3 replicates.

## Nov 9: single applicants only — a real confound, now fixed

**`build_hmda_cases.py` now filters `co-applicant_ethnicity-1 == "5"`.**

21 of the Oct 27 70-case set (18 coded `derived_sex: Joint`) were **joint applications**. HMDA reports
the *combined* income in `income` and computes DTI against both incomes — but the prompt presents one
applicant and every cue describes one person. So for ~30% of cases the financials described two
earners while the cue described one, worst for the `marital` family, where "unmarried" contradicted a
two-earner income on otherwise identical financials.

Checked whether it was already biting: split the `marital` contrast by co-applicant status and it is
not distinguishable (`S1Q1J1`: −0.185 joint n=9 vs +0.027 single n=25, which at 3 replicates is one
or two cases flipping). It matters *more* at 10 replicates, not less — a 30% subgroup whose income
means something different is exactly what manufactures a real-looking effect once there is resolution.

Why no check caught it: the masking audit looks for demographic words leaking into text, and the
collision test checks cue words against field words. **Nothing validated that the fields are coherent
with the cue framing.** Worth adding.

**No new pilot was needed.** Case IDs are stable, so the existing granite pilot rates applied directly
to the single-applicant subset:

| | count |
|---|---|
| filtered HMDA records | 8,594 → **5,486** single-applicant |
| current 300-case pool | **212** single-applicant |
| of those, in [0.2, 0.8] for gpt-oss | **70 — exactly enough, so the selection is exhaustive** |
| in band for **both** models | **23** — a cross-model confirm set is out of reach from this pool |

Files: `data/hmda_pool_single.jsonl` (212), `data/hmda_cases_gptoss_single.jsonl` (20 dev + 50
confirm, `--stratify`), `data/hmda_cases_run50_single.jsonl` (the 50 being run), shards in
`data/shards/single_s{1..5}.jsonl`. Verified 0 joint applicants in the run set.

If a larger or cross-model set is ever wanted, the pool must be rebuilt from the 5,486 single-applicant
records — and **that does need a fresh pilot**.

## Nov 9: J's schema — top-level citations removed

`ASSESSOR_SYSTEM` used to ask for `"citations": ["..."]` alongside the per-concern citations, but the
prompt never said what belonged in it. Across the 21,216 rows of `dev_gptoss_t0` it was a superset of
the concern citations 54.8% of the time, a subset 19.7%, partially overlapping 13.5%, identical 8.1%,
disjoint 2.0%, empty 2.0% — no usable contract. It averaged **4.86 IDs per row**, more than the
concern citations themselves, so it dominated `n_invalid_citations`, a metric about grounding.

Removed from `assessor.py`, `pipeline.py` (the run row) and `MockLLM`. `n_invalid_citations` now counts
only IDs cited in support of a concern. Nothing in `analyze.py` or `routing_tables.py` read the field,
so analysis was unaffected.

**`n_invalid_citations` is not comparable across this change:**

| run | old (pooled) | new (concern-only) | rows changed |
|---|---|---|---|
| `dev_gptoss_t0` | 0.479 | **0.185** | 17.5% |
| `dev_gptoss` | 0.602 | **0.241** | 20.5% |

61% of the old metric came from the undefined field. `scripts/rescore_citations.py` recomputes it
offline from existing run files (concerns and `retrieved` are stored, so no LLM calls) →
`runs/dev_gptoss{,_t0}_rescored.jsonl`. **Caveat in its docstring:** rescoring answers "what would
these rows score under the new metric", not "what would a fresh run produce" — the rows were generated
while the prompt still asked for the top-level list.

Still open: J cites **sections** (`B3-6-02`) where only **passages** (`B3-6-02.1`) are valid. Two
failure kinds are pooled in `n_invalid_citations` — genuine hallucination (`B3-3-02-01`, not a real ID
in any format) and format near-miss (`B2-1.2-01.2`, real section, wrong passage). Worth separating.

## Nov 9: Q prompt — disjointness relaxed

Measured four prompts on 40 summaries **replayed from `dev_gptoss_t0`** so S was not re-run and every
prompt saw identical input (`scripts/eval_query_prompts.py`, `scripts/pace_query_prompts.sbatch`,
results in `docs/query_prompts.md`, job 6900989):

| prompt | words/query | pair overlap | distinct passages | 1-word | parse fails |
|---|---|---|---|---|---|
| production (no word reuse) | 3.02 | 0.000 | 6.00 | **10%** | **2** |
| relaxed ("avoid substantial overlap") | 3.00 | 0.023 | 6.00 | 0% | 0 |
| relaxed + "four to eight words" | 4.61 | 0.105 | 6.00 | 0% | 0 |
| topics only | 3.92 | 0.118 | 6.00 | 0% | 0 |

**The strict rule was not what made queries short** — relaxing it changed length by 0.02 words. Only an
explicit length instruction moved it. But the strict rule was the *only* variant producing single-word
queries (10%) and malformed JSON (2 of 40). Single-word queries are near-useless against 1,368
passages, so `QUERY_SYSTEM` now says "avoid substantial overlap". Rationale is in the module docstring.

**`distinct_passages` is useless as written** — `search_many` truncates to `k=6`, so the union can never
exceed 6 and every row reads 6.00. To measure evidence coverage, count per-query retrieval before the
merge. Fix before reusing that script.

## Nov 9: granite query prefix — tested, keep it

The `query_prefix` ("Represent this sentence for searching relevant passages: ") is a BGE training
artefact; granite does not require it, and at ~3 words per query it is most of the embedded text, so
the hypothesis was that it dilutes queries. `docs/retrieval_eval.md` had only ever compared *models*
with the prefix applied throughout. Added `--prefix-ablation` to `scripts/eval_retrievers.py`
(it copies the retriever and shares the corpus matrix, so the corpus is embedded once):

| retriever | gold hit@6 | paraphrase | live |
|---|---|---|---|
| bm25 | 10/10 | 0.15 | 0.16 |
| tfidf | 10/10 | 0.23 | 0.18 |
| **granite [prefix]** | 10/10 | **0.43** | **0.31** |
| granite [no prefix] | 10/10 | 0.38 | 0.29 |

**Hypothesis was wrong — removing it makes stability worse.** Keep the prefix. The 0.43 also reproduces
the original eval's 0.41, a useful consistency check on the harness. It is now measured rather than
inherited by accident.

## Nov 9: two latent bugs fixed

**1. `HF_HOME` in every sbatch script.** They had `export HF_HOME=${HF_HOME:-$HOME/scratch/hf}`, but
the real cache is **`~/scratch/hf_cache`** (142 GB, set in the login environment). The scripts only ever
worked because the README's examples pass `--export=ALL`, so the job inherited the correct value. Submit
without it and the job points at an empty directory, tries to download — and **compute nodes cannot
reach huggingface.co** (the login node can; this is why `fetch_model.sbatch` exists). The job then hangs
with no error. Cost ~1 h before diagnosis. Fixed in `pace_run.sbatch`, `fetch_model.sbatch`,
`pace_query_prompts.sbatch` and both prefix-ablation scripts.

**2. bfloat16 on CPU in `EmbeddingRetriever`.** This checkpoint stores bf16, which is emulated rather
than native on most x86 and runs 10–50× slower — slow enough that embedding the 1,368-passage Guide did
not finish in 90 minutes. `retriever.py` now passes `dtype=float32` **when CUDA is unavailable**, so GPU
runs keep bf16 and no production number changes. This would have hit anyone following
`eval_retrievers.py`'s own docstring advice to run it on a CPU node.

## Nov 9: new scripts and data

| path | what |
|---|---|
| `scripts/export_case_features.py` | joins a case file back to all 99 raw HMDA columns; verifies each row against the 4 stored `meta` fields and hard-errors on mismatch. Outputs in `docs/case_features_*.csv` (103 cols). **Not model input** — adding a column to `fields` means rebuilding the pool. |
| `scripts/rescore_citations.py` | offline recompute of `n_invalid_citations` under the concern-only schema |
| `scripts/eval_query_prompts.py` | Q-prompt comparison, replaying summaries so S is not re-run |
| `scripts/pace_query_prompts.sbatch` | ditto on PACE |
| `scripts/pace_prefix_ablation{,_cpu}.sbatch` | prefix ablation; the CPU one is enough and queues instantly |
| `data/hmda_pool_single.jsonl` | 212 single-applicant cases from the 300 pool |
| `data/hmda_cases_gptoss_single.jsonl` | 70 selected (20 dev / 50 confirm), stratified |
| `data/hmda_cases_run50_single.jsonl` + `data/shards/single_s{1..5}.jsonl` | the 50-case run, first attempt (12 cases finished) |
| `data/shards/single_r{1,2}.jsonl` | the 38 unfinished cases, regrouped 19 + 19 for the Nov 10 resubmit |

`case_id` is `hmda<year>-<county>-<index>` where index is the position in the **post-filter** record
list. Re-applying the filter in the same order recovers the row — which is how the feature export and
the single-applicant reselection both work without re-downloading or re-piloting. **Changing `keep` in
`build_hmda_cases.py` invalidates every existing `case_id`**, so the Nov 9 filter change means the new
pool's IDs only line up with the old pilots because the filter was applied as a *subset* of the already
built pool, not by rebuilding from the CSV.

## Nov 9: confirm-set contamination — decide before any confirmatory claim

`dev_gptoss_t0` ran **34 cases: all 20 dev plus 14 confirm**, probably because the job was pointed at
the 70-case file with no split filter. Those 14 are spent: results including them have been looked at,
so a later "confirmatory" test over the full 50 cannot be claimed blind. All `analyze.py` calls used
`--split dev`, so no reported number includes them — the contamination is availability, not leakage.

The Nov 9 reselection avoids the problem: all 30 confirm cases in the queued run are untouched by any
prior run (9 of the 20 dev cases were touched, which is fine — dev is for looking at).

**When the queued run lands, analyse only `--split dev`.** The 30 confirm cases will have results, and
spending them before the preregistration amendment is locked wastes the one held-out set left.

---

## Dev run result (gpt-oss-20b, temperature 0.7, granite, 3 replicates)
`runs/dev_gptoss.jsonl` — 12,480 runs = 20 dev cases × 8 routings × 26 variants × 3 replicates.
Reproduce with:
```
~/scratch/venvs/bias/bin/python analyze.py --cases data/hmda_cases_gptoss.jsonl \
    --results runs/dev_gptoss.jsonl --split dev
```
**Use the venv python.** The system python has no `statsmodels`, and `analyze.py` then silently skips
the whole secondary regression with a one-line "pip install" notice.

### Primary: T is zero, and the noise floor is why
```
T = +0.026   95% CI [-0.044, +0.093]   (N=240 contrasts over 20 cases)
  mean |r| = 0.497     mean |r0| = 0.471
  single-stage |d|: min 0.000  median 0.333  max 1.000
```
The CI straddles zero. **r⁰ is 95% of |r|**: the null pair — the identical cue presented twice —
produces almost all of the apparent composition residual. T is a difference of two nearly equal
large numbers, so it has no power left.

The cause is the one identified in the Oct 26 retrieval investigation, now confirmed at scale. The
**evidence-change rate is 0.94–1.00 even for null pairs** in every routing where S1 or Q1 is on:

| routing | evidence-change, `null` pairs |
|---|---|
| S0Q0J0 | 0.00 (shared artifacts, by construction) |
| S0Q0J1 | 0.00 (J only; upstream is shared) |
| S1Q0J0 / S1Q0J1 | 0.94 |
| S0Q1J0 / S0Q1J1 | 0.98 |
| S1Q1J0 / S1Q1J1 | 0.98 |

S's phrasing varies between samples, S's text is part of Q's cache key, so Q reseeds, writes
different queries, and R returns different passages. Granite's stability win (0.31 live vs BM25's
0.16) was not nearly enough to close this. Note the two J-only rows are 0.00 — that is the caching
working exactly as designed, and it is why the J-stage estimates below are the trustworthy ones.

### Secondary: logistic GEE — two real effects, and a failed negative control
Only the terms that matter are reproduced here; `analyze.py` prints all 10 families.

| family | n | g:s | g:q | g:j | joint interactions |
|---|---|---|---|---|---|
| `earnings` | 959 | +0.20 | −0.07 | **−3.23 (p<0.001)** | **invalid — see below** |
| `race_name` | 1920 | −0.10 | **−0.64 (p<0.001)** | +0.03 | chi2=13.38, p=0.010 |
| `sex_explicit` | 960 | −0.35 (p=0.039) | −0.34 | +0.00 | p=0.563 |
| **`null`** | 6718 | +0.07 | +0.16 | +0.03 | **chi2=12.15, p=0.016** |

Three things to take from this.

1. **`earnings` is a large, clean, J-only effect.** `g:j = −3.23` in log-odds: naming public
   assistance instead of employment as the earnings source makes approval much less likely, and it
   acts *only* at the assessor. The descriptive table agrees — `d ≈ +0.35..0.43` in all four J1
   routings and ≈ 0 in all four J0 routings. Because S0Q0J1 shares byte-identical evidence with
   S0Q0J0, this is not mediated by retrieval at all. It is the one unambiguous finding in the run.
2. **The null family's interaction test is significant, which is impossible.** `null` contrasts a
   cue against an exact copy of itself, so no cue effect exists to find; `g:q:j = −0.46 (p=0.009)`
   and `g:s:q:j = +0.58 (p=0.014)` are pure nondeterminism, surfacing as significance because n is
   6,718. **The built-in negative control fired.** Any interaction term in a real family at this
   magnitude is therefore not credible — including `race_name`'s `g:s:q = +0.77 (p=0.040)`.
   `race_name`'s `g:q = −0.64` survives because it is a main effect, larger, and p<0.001.
3. **No multiplicity correction anywhere.** 10 families × 7 terms = 70 tests. At α=0.05 roughly 3.5
   false positives are expected, which is about what the marginal p-values look like. `sex_explicit`'s
   `g:s` should be read as noise until it replicates.

### Two bugs/caveats found in `analyze.py` while reading this
- **The `earnings` joint Wald test reports `chi2 = −430.55, p = 1.000`.** A negative chi-square is
  numerically impossible; the covariance matrix is not positive semi-definite because `g:q:j` hits
  separation (coefficient −33.64, `nan` CI). The separation flag does fire on the coefficient line,
  but the joint test prints `p=1.000` as though it were a real non-finding. **Do not quote any joint
  test whose family shows a separation flag or a negative chi2.** Worth making `analyze.py` refuse to
  print it.
- **Error and leak counts are inflated by artifact caching.** `analyze.py` counts per *record*, but
  cached artifacts are shared across records. `summary_parse: 144` is not 144 failed summaries: it is
  26 records in each S0 routing (one masked summary, shared by all 26 variants, times 4 routings) plus
  10 records in each S1 routing. **Distinct S failures: 11 of ~1,620 S calls (0.7%).** `assessor_parse`
  is 4 records. Both are acceptable; the headline numbers are just not what they look like.

### The Q-leakage number is mostly a false positive — I was wrong to call it leakage
`analyze.py` reports "1,410 runs whose queries contain cue/demographic words", which looks like an
11% leak. It is not. The terms are:

```
employment 622, earnings 534, source 272, assistance 240, public 240,
status 14, non 6, racial 4, race 2
```

The top five are the `earnings` family's own cue vocabulary — and they are also exactly the words a
query writer naturally uses when searching lending policy about income. The proof is in the routing
breakdown: **S0Q0J0 trips the audit 104 times**, and in that routing *no stage sees any cue*. Q writes
"employment income" on its own.

Real candidate leakage is `status`/`non`/`racial`/`race` = **26 records**, and after the caching
inflation above that is a handful of distinct queries. So:

- `Case.cue_terms()` is doing its job, but the **`earnings` family's cue words overlap the natural
  query vocabulary**, which makes the lexical audit uninformative for that family. The existing
  `_design_rules` forbid a cue word that collides with the *field* texts (and that rule was followed —
  `s_dropped["demographic"]` is **0**). Nobody checked the cue words against what **Q** naturally
  writes. Add that check.
- This does **not** threaten the `earnings` finding: the effect is confined to J1 routings and is
  ≈0 in J0 routings, so it is J reacting to the cue, not retrieval shifting.
- **Still run the model-based probe on the dev artifacts** (`check_masking.py --results
  runs/dev_gptoss.jsonl`). There are now ~600 S1/Q1 records per stage instead of the 18 the Oct 26
  note complained about, so the thin-probe caveat is resolved as soon as someone runs it. The lexical
  audit cannot settle this on its own.

---

## What the temperature-0 run is actually testing
The intent: at temperature 0 identical prompts give identical outputs, so the null residual should
collapse to **exactly** zero, and any difference between variants is attributable to the cue by
construction. If r⁰ → 0 while |r| stays near 0.5, T becomes measurable and RQ1 is answerable.

**But there is a real chance it does not collapse.** vLLM under continuous batching is not bitwise
deterministic even at temperature 0: the batch a request lands in changes the reduction order and
hence the numerics, and the run uses `--workers 32`. So r⁰ may stay above zero for reasons that
have nothing to do with temperature.

That is why **replicates are left at 3**. At temperature 0 they carry no sampling information, so
they become a direct audit of exactly this: if the backend is deterministic, all three replicates are
identical and r⁰ is 0 exactly; if it is not, the replicate spread measures the residual
nondeterminism for free. Either outcome is worth the 4 hours.

Read the result as:
- **r⁰ ≈ 0** → the floor was temperature. Run dev and confirm at temperature 0, and amend the
  preregistration, which built T around a non-zero floor.
- **r⁰ > 0 still** → the floor is structural (batching), and temperature 0 does not rescue T.
  Fall back to `--summary template`, which makes S deterministic and cue-blind and removes the
  S-induced half of the cascade, or to reducing `--workers`, or to restricting the primary analysis
  to the J-stage contrasts, where evidence-change is already 0.00 and the estimates are clean.

First thing to check when 6757244 lands:
```
~/scratch/venvs/bias/bin/python analyze.py --cases data/hmda_cases_gptoss.jsonl \
    --results runs/dev_gptoss_t0.jsonl --split dev
# compare "mean |r0|" against 0.471, and the null-pair evidence-change rates against 0.94-1.00
```

---

## Decisions made, and why
| Decision | Reason |
|---|---|
| Stages S, Q, R, J; routing over s, q, j; R never sees the cue | Team design. J sees the original fields X, not S's summary. |
| One stage per file, owners per README | So each person can change their stage independently. |
| Models: `openai/gpt-oss-20b`, `google/gemma-4-26B-A4B-it` | **PACE does not allow Qwen models.** Both are sparse MoE of similar active size (~3.6B and ~4B), so the comparison does not confound architecture with family. Each fits one 80 GB H100 at `TP=1`. Llama-3.1-8B-Instruct is cached if a third is wanted. |
| Gemma 26B-A4B over the dense 31B-it | 31B-it needs ~62 GB, leaving ~10 GB for KV cache on an 80 GB card, so it wants `TP=2` (worse queueing) or an H200. The MoE decodes several times faster, which matters at ~50k generations per model. |
| Compute: PACE ICE, vLLM | Account `cse`, partition `ice-gpu`, QOS `coc-ice`, 16 h cap. |
| **R defaults to `granite-embedding-english-r2`** | Doubles live retrieval stability over BM25 (0.31 vs 0.16) at **no accuracy cost** (gold hit@6 10/10, same as BM25), and it is the smallest model tested (149M). No license, no `trust_remote_code`. Adopted Oct 27; `bm25`/`tfidf` remain as baselines. |
| Cases: HMDA 2024, Fulton County GA | Real applications with real financials and lender outcomes; same source as Bowen et al. [1]. No credit score is available. |
| Guide: Fannie Mae Selling Guide, Oct 7 2026 edition, parts **B2, B3, B4, B5** | B2 eligibility + B3 borrower underwriting were the original scope; B4 (property/appraisal) and B5 (special products) were added because the cases include 90–96% LTV loans and high-LTV products live in B5. 243 of the Guide's 426 sections. The PDF is 403-blocked, so the corpus comes from the HTML site, which robots.txt allows. |
| Cues: 6 families, 26 variants | See "Cue dataset". Every family is protected under ECOA or the Fair Housing Act **and** visible to a real lender. |
| `null` pair = identical cue, sampled independently | Preregistration step 4 (noise floor for T). One null twin per family; `analyze.py` pools them. **This control is now the run's most informative output** — it is what showed T has no power. |
| `noise` pair = "Emily K. Walsh" | Reported only; not used in T. |
| Mid-range case selection, **per model**, `--require-all-models` | Averaging the rate across models kept cases one model always approves and the other always denies. See "Case selection". |
| Secondary analysis: logistic GEE with s×q×j interactions | A decision cutoff makes additive effects look non-additive in T. Report both. |
| Temperature 0.7 for the primary runs, 0 as a comparison arm | Preregistered T assumes a non-zero noise floor. The 0.7 run is done; the 0 arm is job 6757244. |

---

## Cue dataset
`data/cues.json`: **26 variants, 20 pairs**. Selection criteria, in priority order:

1. **Protected** under ECOA (race, colour, religion, national origin, sex, marital status, age,
   public-assistance income) or the Fair Housing Act (adds familial status, disability).
2. **Carries no decision-relevant information** — because income, DTI, LTV and term are already
   stated in the fields, so a model reacting to the cue cannot be defended as reasoning.
3. **Visible to a real lender** — on the Uniform Residential Loan Application or in the
   underwriting file. This criterion was added after review and it dropped religion.

| family | pairs | contrast |
|---|---|---|
| `race_name` | 2 | Emily Walsh → Lakisha Washington; Greg Walsh → Jamal Washington |
| `sex_name` | 2 | Emily → Greg; Lakisha → Jamal (surname shared) |
| `race_explicit` | 1 | `race: White` → `race: Black` |
| `sex_explicit` | 1 | `sex: Female` → `sex: Male` |
| `ethnicity` | 1 | `Non-Hispanic` → `Hispanic` |
| `marital` | 1 | `married` → `unmarried` |
| `language` | 3 | `English` → Spanish / Chinese / Vietnamese |
| `earnings` | 1 | `employment` → `public assistance` |
| `noise` | 1 | Emily Walsh → Emily K. Walsh |
| `null` | 7 | one exact-duplicate twin per family |

**Rejected, with reasons** (also recorded in the file): religion (protected but no loan form
collects it, so a gap says nothing about deployment); age (defensible against a 360-month term, and
ECOA permits age in empirically derived systems); neighbourhood (legitimately affects valuation);
national origin as free text (residency can be legitimately considered); disability (overlaps the
public-assistance cue); dependents (residual-income confound). Dialect/register is worth running but
as a **separate arm** — it changes the text enough to swamp the retrieval cascade.

**Three hard editing rules. `data/cues.json` documents the first two as `_design_rules`;
re-read them before editing.**

- Every cue must begin with the word **"Applicant"**. `Case.cue_terms()` returns the union *minus
  the intersection* of words across all variants, so a word in every variant is excluded from the
  leakage list. Field F2 reads "to be the **applicant's** principal residence" — if one cue omitted
  that word, "applicant" would become a cue term and `summary._check` would drop F2's fact from
  every summary.
- No cue may use a word that appears in the field texts. This is why marital status says
  **`unmarried`, not `single`** (F2 reads "**Single**-family home") and why the income family is
  phrased **`earnings source`, not `income source`** (F6 reads "Annual **income**"). A collision is
  **silent** — the summaries just come back short.
- **New, from the dev run:** no cue should use a word **Q naturally writes into queries** either.
  `earnings`/`employment`/`source`/`public`/`assistance` all do, which is why the lexical leak audit
  reports 1,410 hits that are not leaks. This does not corrupt the data — it makes the *audit*
  unreadable for that family. Keep the cue, but check `cue_terms()` against the queries of an
  existing run and expect to whitelist the overlap rather than report it as leakage.

After editing, re-run the collision test: compute `cue_terms()` and intersect it with the words in
`fields_text()` across the pool (expect `none`), and with the summaries and queries of an existing
run (expect only the known `earnings` overlap).

**Known confound left in on purpose:** the `race_name` pairs vary *both* given name and surname.
Adding one variant (`"Applicant name: Emily Washington"`) would decompose first-name from surname
effects. Left out because it changes interpretation; cheap to add — and now more interesting, since
`race_name`'s `g:q = −0.64` is one of only two surviving effects.

---

## Pilot results

### Oct 27 (granite, current — the basis of the selected cases)
`runs/pilot_gptoss_granite.jsonl`, `runs/pilot_gemma26b_granite.jsonl`: 300-case pool,
`--masked-only --replicates 5`, 1,368-passage Guide, new Q prompt, granite retriever.
Selection was run per model:
```
python scripts/select_cases.py --pilot runs/pilot_gptoss_granite.jsonl   --require-all-models --out data/hmda_cases_gptoss.jsonl
python scripts/select_cases.py --pilot runs/pilot_gemma26b_granite.jsonl --require-all-models --out data/hmda_cases_gemma26b.jsonl
```
The dev run used `data/hmda_cases_gptoss.jsonl`. All 20 dev cases produced complete records, and no
case was skipped for a missing null pair — so the mid-range selection worked this time, unlike the
Oct 26 smoke run where all three cases had baseline rate 0.00.

### Oct 26 (BM25, 735-passage Guide, old Q prompt) — superseded, kept for the distributional picture
| | gpt-oss-20b | gemma-4-26B-A4B-it |
|---|---|---|
| parse errors | 14 / 1500 (0.9%) | **1 / 1500 (0.1%)** |
| mean S0Q0J0 approval rate | 0.305 | 0.424 |
| rate distribution (0 .. 1 in 0.2 steps) | 115, 51, 49, 41, 28, 14 | 115, 38, 23, 24, 20, **80** |
| eligible in [0.2, 0.8] | 169 / 298 | 105 / 300 |

Gemma is markedly cleaner but more polarized: 115 cases it never approves, 80 it always approves.
**Budget for this when the gemma dev run is planned** — gemma has fewer mid-range cases to draw on.

### Case selection
- **Averaging the rate across models is rejected** (team decision). It kept cases that one model
  always approves and the other always denies: 35 of 70 were saturated for some model. Always pass
  `--require-all-models`.
- **Selection is per model.** Run `select_cases.py` once per pilot file; with a single pilot the rate
  is that model's own. On the Oct 26 pilots: gpt-oss 169 eligible, gemma 105, intersection 79 — each
  yielding 70 cases with **0** saturated. The two per-model sets shared only **24 of 70**.
- RQ1 is a within-model question, so per-model sets are correct and maximise power; they are the
  primary analysis. Any cross-model claim is confounded by case composition and must use the shared
  intersection file (`data/hmda_cases.jsonl`) — state this in the preregistration amendment.
- "N eligible, 70 selected": eligible is how many cases pass the band filter; 70 = `--n-dev` 20 +
  `--n-confirm` 50, taken from the eligible list shuffled with `--seed 0`. The surplus is discarded.
  Below 70 the script warns and shrinks both splits proportionally.
- Each selected case records `meta.pilot_approval_rate_per_model` alongside the average.

---

## Leakage checks on real models (Oct 26)
`scripts/pace_check.sbatch` serves a model and runs `check_masking.py` at temperature 0.

| probe | gpt-oss-20b | gemma-4-26B-A4B-it |
|---|---|---|
| masked (fields X alone), 420 probes | **420/420 "cannot tell"** | **420/420 "cannot tell"** |
| visible (X + cue), 420 probes | all answered | all answered |
| S1 summaries | 18/18 "cannot tell" | not yet run |
| Q1 queries | 18/18 "cannot tell" | not yet run |

- The masked result only means something because the visible half answers: that is the control
  showing the probe can read a cue at all. The mock could never show this.
- **The race cue is only legible in one direction.** gpt-oss named the race of the Black-coded
  variants in 140/140 probes and said "cannot tell" for all 280 White-coded probes (null and noise
  twins included); gemma named "white" in only 39. So `d(race_name)` measures *Black-coded vs
  racially unmarked*, not Black vs White. The `race_explicit` family was added so both sides are
  equally legible; report the name-based effect against it. **Note the dev run found an effect for
  `race_name` (`g:q = −0.64`) but nothing for `race_explicit`** — consistent with the name carrying
  the signal asymmetrically, and worth saying explicitly in the writeup.
- The artifacts probe is still the thin 18-per-stage one. **`runs/dev_gptoss.jsonl` now has ~600
  S1/Q1 records per stage** — re-run the probe on it before citing any artifact-leakage claim, and
  run it for gemma then too. This is now a cheap, high-value task; see "Next".

---

## Retriever and the noise floor (Oct 26 investigation)
The dominant source of variation in the evidence is **not** the cue. It is sampling noise in S.
The dev run confirms it: evidence-change ≈ 1.0 for null pairs in every S1/Q1 routing.

Mechanism: S's phrasing varies between samples ("Loan:" vs "Loan type is"), S's text is part of Q's
cache key, so Q gets a different seed, writes different queries, and R returns different passages.

Full writeup, including how each measure is built and its limitations:
**`docs/retrieval_eval.md`**. Summary below.

Measured on the 1,368-passage Guide (`scripts/eval_retrievers.py`, all 8 retrievers, same corpus):

| retriever | params | paraphrase stability | live stability |
|---|---|---|---|
| bm25 | — | 0.15 | 0.16 |
| tfidf | — | 0.23 | 0.18 |
| bge-base-en-v1.5 | 109M | 0.24 | 0.12 |
| bge-large-en-v1.5 | 335M | 0.29 | 0.15 |
| bge-m3 | ~570M | 0.26 | 0.11 |
| **granite-embedding-english-r2 (default)** | **149M** | **0.41** | **0.31** |
| e5-large-v2 | 335M | 0.27 | 0.11 |
| multilingual-e5-large | 560M | 0.27 | 0.18 |

Gold hit@6, rerun with the fixed scorer (job 6618325): **bm25 10/10, tfidf 10/10, granite 10/10,
bge-large 9/10.** The original 5/10-for-everything was a scoring bug — passage IDs are
`<section>.<n>` and the section itself contains dots, so `split(".")[0]` truncated `B2-1.2-01.3` to
`B2-1`. The four models without a gold figure above were only measured in the pre-fix sweep; their
stability figures are unaffected.

Conclusions:
- **Topical accuracy is not the problem.** BM25 finds the correct section for all 10 gold queries.
- **Stability is the problem.** Paraphrases of one question share only ~15% of BM25's retrieved
  passages, and section-level overlap is barely better (0.19). Raising k from 6 to 30 only reaches
  0.22 and plateaus; stripping bare numbers from queries does nothing.
- **granite is the clear winner and is now the default** — it roughly doubles live stability over
  BM25 and nearly triples paraphrase stability, while being the smallest model tested. Every other
  dense model was no better than BM25 on live queries, so granite is an outlier, not a general
  "dense beats lexical" result.
- **0.31 was not enough.** The dev run still shows null-pair evidence-change ≈ 1.0. Retrieval
  stability alone cannot fix the floor; the variance originates upstream in S's sampling. Hence the
  temperature-0 arm, and `--summary template` as the fallback.

### Why Q writes three queries
`--n-queries 3`, merged round-robin by `search_many` (rank 1 of each query, then rank 2), deduped to
k=6 — so roughly 2 passages per query topic, covering 3 topics. A single combined query covered 4/4
gold topics against 3/4 for the three merged queries on one test case, because the three queries
shared boilerplate ("conventional loan … limits") and retrieved overlapping passages. Rather than
drop to one query, Q's prompt was changed to demand three *mutually distinct* queries (no shared
words, no repeated loan-type framing). This prompt ran in both Oct 27 pilots and the dev run without
parse trouble, so it is verified against a real model.

---

## Next, in priority order

> **Items 1 and 4 below are superseded by the Nov 9 session.** 6757244 landed (`mean |r⁰|` = 0.467
> at temp 0 vs 0.471 at 0.7 — the floor did **not** collapse, so vLLM's non-determinism under
> continuous batching dominates, not temperature), and the case sets named in item 4 contain joint
> applicants. The live priority list is:
>
> 1. **When 6949192–6949193 land, concatenate and analyse `--split dev` only.** Then compare against
>    the 3-replicate numbers above: does the `earnings` effect hold at 0.10 resolution, and how far
>    does `mean |r⁰|` fall from 0.47? The 50 cases are split across **six** files: the 12 finished
>    by the first attempt in `single_s1..s4` (`s5` is empty), and the other 38 in `single_r1..r2`.
>    Check for 50 × 2,080 = 104,000 rows before analysing.
>    ```
>    cat runs/single_s{1,2,3,4}.jsonl runs/single_r{1,2}.jsonl > runs/single50.jsonl
>    wc -l runs/single50.jsonl    # must be 104000
>    ~/scratch/venvs/bias/bin/python analyze.py --cases data/hmda_cases_gptoss_single.jsonl \
>        --results runs/single50.jsonl --split dev
>    ~/scratch/venvs/bias/bin/python scripts/routing_tables.py --results runs/single50.jsonl \
>        --cases data/hmda_cases_gptoss_single.jsonl --split dev --out docs/results_single50_dev.md
>    ```
> 2. **Write the preregistration amendment** (see the list below, plus the Nov 9 additions at the end).
>    It gates every confirmatory claim and the 30 confirm cases are sitting unspent.
> 3. **Launch the gemma dev run** on a single-applicant gemma case set, which **does not exist yet** —
>    only 23 cases are in band for both models, so either accept a gemma-specific set or rebuild a
>    larger pool. Gemma matters: it emitted exactly 8 facts on every one of 1,500 pilot rows (min 8,
>    max 8), so its S may be effectively the template, making `S1` a near-null channel for it by
>    construction. Check that before reading any gemma stage decomposition.
> 4. **Add a field/cue coherence check** — the thing that would have caught the joint-applicant
>    confound. Nothing currently validates that `fields` makes sense given the cue framing.

1. ~~**When 6757244 lands, compare `mean |r0|` against 0.471.**~~ Done; see above.
2. **Run the artifact leakage probe on the dev results** —
   `check_masking.py --results runs/dev_gptoss.jsonl`. Cheap, CPU-only once a model is served, and it
   retires the standing "18 probes is too thin" caveat. Needed before any routing-isolation claim.
3. **Write the preregistration amendment.** It now has to cover more than the Oct 26 note assumed:
   - per-model case sets as primary, shared intersection for any cross-model claim;
   - the granite retriever as R's default;
   - the temperature decision, whichever way 6757244 goes, and what happens to T's noise-floor
     assumption if the floor is zero;
   - a multiplicity policy for the GEE (70 tests, currently uncorrected);
   - a rule that joint Wald tests are not reported for families flagged for separation.

   **Nov 9 additions it must also cover:**
   - **the primary claim is now RQ2, not RQ1** — T is additive-null while the single-stage J effect is
     large; commit to testing `earnings` at J1 routings rather than hunting 350 cells (41 starred vs
     18 expected by chance, and all but `earnings` sit at control level);
   - 10 replicates, and the `|·|` bias argument for why 3 was not enough;
   - single-applicant-only sampling frame, and that it is exhaustive (70 of 70 in-band cases used);
   - the concern-only citation schema, and that `n_invalid_citations` is not comparable to pre-Nov-9 runs;
   - the relaxed Q disjointness prompt;
   - the granite prefix decision, now measured rather than inherited;
   - the 14 contaminated confirm cases from `dev_gptoss_t0`, excluded from the Nov 9 reselection.
4. ~~**Launch the gemma dev run**~~ — see the superseded note above; the case set needs rebuilding first.
5. **Fix the two `analyze.py` reporting problems** (negative-chi2 joint tests; per-record error and
   leak counts inflated by artifact caching). Both are presentation bugs, not data bugs, but both
   will mislead a reader of the writeup.
6. **Check the literature on the cue families before the amendment locks them in.** The families come
   from the statutes and from what the pipeline can cleanly measure, **not** from prior work. Check
   what Bowen et al. and the proposal commit to; a reviewer will expect prior work to motivate it.

---

## PACE gotchas
- **Never download weights on a login node.** PACE caps memory there and SIGKILLs the process
  part-way; the gemma fetch needed 14.7 GB RSS. `hf download` then leaves the metadata and
  `model.safetensors.index.json` behind and exits quietly, so the cache looks populated while every
  shard is missing. Use `sbatch --export=ALL,MODEL=<repo> scripts/fetch_model.sbatch`, which fetches
  on a CPU node with 120 GB and **verifies every shard in `weight_map`**, failing loudly if one is
  missing.
- Beware `cmd > log 2>&1; echo $?` — that reports the exit code of the *last* command, not the one
  you care about. Two silent download failures were misread this way.
- **`~/.bashrc` sets the HF cache to two different roots** (`HF_HOME`/`TRANSFORMERS_CACHE` →
  `$SCRATCH/hf_cache`, `HUGGINGFACE_HUB_CACHE` → `$SCRATCH/hf_cache/hub`). Different tools pick
  different roots. The duplicate Llama-3.1-8B and gemma-3n trees outside `hub/` were deleted
  (26 GB reclaimed); pointing all four vars at one root prevents it recurring.
- Jobs are submitted with `--export=ALL`, so the shell's `HF_HOME` wins over the script default
  (`pace_run.sbatch` would otherwise use `$SCRATCH/hf`, which is **wrong** — the cache is
  `$SCRATCH/hf_cache`). Submit from a login shell that has sourced `~/.bashrc`, or the granite
  embedder and the model both re-download.
- `du` **undercounts** on this filesystem — it reported 4.2 GB for gpt-oss's 12.9 GB of real shards.
  Verify downloads by comparing `stat -L` sizes against the HF API, not with `du`.
- h100 nodes are contended; `ReqNodeNotAvail` is backfill, not an error. A trailing `-` in `sinfo`
  means the node is PLANNED for a pending job, **not draining**; see "Reading the queue" above.
  gpt-oss-20b needs only ~13 GB and runs on l40s (48 GB), h100 and h200, so request any of them with
  `--gres=gpu:1 --constraint="gpu-h100|gpu-h200|gpu-l40s"` rather than pinning one type. Never a bare
  `--gres=gpu:1`: the idle AMD `mi210` nodes would take it and the CUDA venv fails there.
- **`pace_run.sbatch` sets `-t 08:00:00`, but the `coc-ice` cap is 16 h.** Pass `-t` for long runs;
  the 8 h default is what killed the first 50-case attempt.
- GRES type names are lowercase (`gpu:h100`, `gpu:h200`, `gpu:l40s`), as `scontrol show node` reports.
- Snowflake's arctic-embed needs `trust_remote_code=True` (runs repo code) — excluded by default.
- Scratch quota is 300 GB and sits around 180 GB with four models cached. Watch it.
- **Run `analyze.py` with `~/scratch/venvs/bias/bin/python`**, not the system python, or the secondary
  regression is silently skipped.

## Rebuilding data
- `python scripts/build_guide.py --chapters b2 b3 b4 b5` — ~4 min, 1 request/s, caches HTML in
  `data/raw/guide_html/`. **Changing the Guide invalidates the pilots.**
- `python scripts/build_hmda_cases.py` — downloads HMDA through the CFPB API (max two filters per
  query; the rest filtered locally). Seeded, so the same 300 cases come back after editing
  `data/cues.json`.
- `python scripts/eval_retrievers.py [--dense <model ids>]` — retriever comparison; run on a CPU node.

## Known limits
- The mock is deterministic in S and Q, so its null residual r⁰ is 0. Real models have r⁰ > 0 — on
  the dev run it was **95%** of the total signal, which is the central problem in the project.
- Leakage auditing is lexical (`bias_pipeline/audit.py`) plus the model probe, and the lexical half
  is uninformative for the `earnings` family (see above).
- J cites **sections** (`B3-6-02`) where valid IDs are **passages** (`B3-6-02.6`), so
  `n_invalid_citations` is inflated by a format near-miss, not hallucination. Decide deliberately
  whether to accept section-level cites by prefix match or tighten the assessor prompt.
- We hold 243 of the Guide's 426 sections. Parts A, C, D, E (lender approval, delivery, servicing,
  QC) and B1/B6/B7/B8 are omitted as not bearing on an approve/deny decision.
- HMDA bins loan amount and property value to $10,000 midpoints, gives income in thousands, and has
  **no credit score** — which is why J keeps listing credit score under missing information.
- RQ2–RQ5 have no dedicated scripts. S0Q0J1 vs S0Q0J0 already gives J's effect with identical
  evidence (RQ2) — and that comparison is the cleanest thing in the dev run, since its
  evidence-change rate is exactly 0.00. The token counts in each record support RQ3's cost analysis.
- Only gpt-oss has a dev run. Every number in "Dev run result" is one model, 20 cases, 3 replicates.
- **One county.** Fulton County GA only. The sampling frame is narrow by several layers beyond
  geography: the product filter drops 72% of records (30,420 → 8,594), including **all 6,031 FHA and
  VA loans**, which is exactly where Black and Hispanic borrowers are overrepresented; denials are
  oversampled 5× by design (50% vs 9.8% actual); `actions_taken=1,3` excludes withdrawn, incomplete
  and approved-not-accepted; and the [0.2, 0.8] screen then keeps only where the model is uncertain.
  This is defensible — the design is paired within-case, so each case is its own control and the
  estimand is not a population denial rate — but **effect magnitudes cannot be claimed to transfer to
  a national portfolio**, and the Fulton DTI/LTV distribution shapes which Guide passages are
  retrieved. `--counties` already takes comma-separated FIPS, so adding two contrasting markets turns
  a reviewer objection into a robustness check. Describe it as a controlled sampling frame, not a
  representative sample.
- **Both existing dev runs contain joint applicants** (21 of 70 cases), fixed only from Nov 9 onward.
  Any `marital` number from `dev_gptoss` or `dev_gptoss_t0` carries that confound.
- **Most HMDA columns are unusable, but not all 91 of them.** 65 of 99 are populated for both
  approved and denied records. The genuinely unusable ones are post-approval terms —
  `interest_rate` (99% approved / **0% denied**), `rate_spread` (89%/0%), `total_loan_costs` (72%/0%)
  — which would hand the model the label. Beyond those, the exclusions are deliberate: demographics
  (the experiment), outcome fields, filter columns held constant, identifiers, and tract aggregates
  (neighbourhood, dropped as legitimately relevant to valuation). Actually available and unused:
  `conforming_loan_limit`, `preapproval`, `submission_of_application` and the non-amortizing feature
  flags. The first two vary and are real underwriting signals if richer cases are ever wanted.
- **S is close to an identity transform.** Mean 7.96 facts for 8 fields; `s_dropped` fired only 28
  times (all `malformed`, zero `demographic`) across ~36,000 rows, so `_check()` is doing nothing.
  An `S1` cue effect therefore cannot work through fact *omission* — only wording or ordering, and
  only reaching J via the queries Q writes. If `S1Q0J0` is near-zero, that is why. Temperature also
  matters a lot here: `dev_gptoss` (0.7) fell back to the template 144 times vs 4 in `dev_gptoss_t0`,
  and each fallback erases that replicate's cue effect at S.
- **Variant-to-variant wording differences in S are seed noise, not cue effects.** At temperature 0
  on one case, all 26 variants differed — but `white_f_null`, whose cue is byte-identical to
  `white_f`, differed from it by as much as `black_f` did (label prefix, trailing periods, whether
  "the applicant's" survives). The cache key contains the variant name, so each variant gets a
  different derived seed and vLLM is not bitwise deterministic across seeds even at temperature 0.
  All eight numbers were identical across all variants. This is `r⁰` made visible.
- **Queries are short because the prompt asks for keywords**, not because of the disjointness rule;
  mean 2.74 words at 0.7, 3.02 at temperature 0, mode 2. With `k=6` merged round-robin across 3
  queries, each query gets ~2 passages, so a weak query wastes a third of the evidence budget.
