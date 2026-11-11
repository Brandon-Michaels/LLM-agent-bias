# Retriever selection for the fixed retrieval stage (R)

Oct 26, 2026. Reproduce with `scripts/eval_retrievers.py`.

## Why we ran this

R is the one stage of the pipeline that is not an LLM and never sees the demographic cue. It is meant
to be a **fixed** function from queries to evidence. During the first real-model runs we found it was
not behaving like one: the evidence J received changed in essentially every run, including runs where
the cue was *identical*.

The mechanism is a cascade. S's phrasing varies between samples at `--temperature 0.7` ("Loan:" vs
"Loan type is"). S's text is part of Q's cache key, so Q draws a different seed, writes different
queries, and R returns different passages. Measured evidence-change rate was ~1.0 **even for null
pairs** — pairs where the cue is byte-identical and the true effect is zero by construction.

That matters because the preregistered metric T subtracts a noise floor r⁰ estimated from those null
pairs. On the first smoke run r⁰ accounted for **half** the apparent signal (`mean |r| = 0.667`,
`mean |r0| = 0.333`). Anything that reduces retrieval instability directly increases how much of the
measured effect is attributable to the cue rather than to sampling.

So the question was not "which retriever finds the best passages" but **"which retriever returns the
same passages when asked the same question in different words."**

## What is measured

Three numbers per retriever, all at k=6 over the 1,368-passage Guide corpus (parts B2–B5, edition of
October 7 2026).

### 1. `gold hit@6` — topical accuracy

Ten queries whose correct Guide section is unambiguous, each hand-labelled with the section(s) that
count as correct:

| query | accepted sections |
|---|---|
| maximum loan-to-value ratio for a conventional purchase | B2-1.2 |
| combined loan-to-value ratio limits | B2-1.2 |
| debt-to-income ratio maximum allowed | B3-6-02 |
| how are monthly debt obligations counted | B3-6-05, B3-6-01 |
| general borrower eligibility requirements | B2-2-01 |
| principal residence occupancy requirements | B2-1.1-01 |
| loan eligibility for a first lien conventional mortgage | B2-1.5-02, B2-1.5 |
| employment and income documentation standards | B3-3.2-01, B3-3.2 |
| monthly housing expense for the subject property | B3-6-03 |
| qualifying payment requirements for an adjustable rate mortgage | B3-6-04, B2-1.4-02 |

A query scores a hit if **at least one** of the six retrieved passages comes from an accepted
section. The score is hits out of 10.

This is a coarse measure by design — it asks only whether the relevant section surfaced at all, not
how it ranked, and not whether the other five passages were useful.

### 2. `paraphrase` — stability under rewording

Three groups of five differently-worded versions of one question. Each group deliberately spans the
register range the pipeline actually produces, from prose to the bare numeric fragments that cued
routings generate:

```
group 1:  "debt-to-income ratio maximum allowed"
          "maximum DTI for a conventional loan"
          "what debt-to-income ratio is permitted"
          "debt-to-income >60%"
          "debt to income ratio over 60 percent"
```

For each group, retrieve for every wording and compute the Jaccard overlap of the retrieved passage
set against the group's first wording. The reported figure is the mean over all comparisons.

1.0 means rewording changes nothing. 0.0 means rewording changes everything.

### 3. `live` — stability on real model output

The same Jaccard measure, but on the query triples the model *actually wrote* in a run, grouped by
case. For one case, two cue variants produced:

```
variant A:  "conventional loan LTV limits"
            "conventional loan debt-to-income ratio limits"
            "conventional loan term maximum"

variant B:  "loan-to-value 90%"
            "debt-to-income >60%"
            "annual income 60000"
```

These go through `search_many` exactly as the pipeline does — each query searched separately, results
merged round-robin (rank 1 of each, then rank 2), deduped, top 6 kept.

`live` is the more realistic measure but it is **not purely a retriever property**: the first two
queries in that example are paraphrases, while "loan term maximum" and "annual income 60000" are
genuinely different questions that *should* retrieve different passages. So `live` conflates
retriever instability with Q asking about different topics, and is best read as a lower bound.

## Results

| retriever | params | gold hit@6 | paraphrase | live |
|---|---|---|---|---|
| bm25 (previous default) | — | 10/10 | 0.15 | 0.16 |
| tfidf | — | 10/10 | 0.23 | 0.18 |
| **granite-embedding-english-r2** | **149M** | **10/10** | **0.41** | **0.31** |
| bge-large-en-v1.5 | 335M | 9/10 | 0.29 | 0.15 |
| bge-base-en-v1.5 | 109M | — | 0.24 | 0.12 |
| bge-m3 | ~570M | — | 0.26 | 0.11 |
| e5-large-v2 | 335M | — | 0.27 | 0.11 |
| multilingual-e5-large | 560M | — | 0.27 | 0.18 |

The four rows without a gold figure were measured in an earlier sweep that predated a fix to the
scoring code (see *Corrections*); their stability figures are unaffected and stand.

## Interpretation

**Topical accuracy was never the bottleneck.** BM25 surfaces the correct section for all ten gold
queries. Any narrative that the retriever "fails to find the right policy" is wrong.

**Stability was the bottleneck, and it is real rather than cosmetic.** BM25 paraphrases share only
~15% of their retrieved passages. We checked whether the churn was confined to picking different
chunks of the same sections — it is not: section-level overlap is 0.19, barely above the 0.15
passage-level figure. Different wordings genuinely retrieve different sections.

**`granite-embedding-english-r2` is the clear choice.** It matches BM25's 10/10 accuracy while
roughly tripling paraphrase stability (0.41 vs 0.15) and doubling live stability (0.31 vs 0.16). It
is also the smallest model tested, needs no license and no `trust_remote_code`, and runs comfortably
beside vLLM.

**This is not a general "dense beats lexical" result.** Every other dense model was no better than
BM25 on live queries, and bge-large *lost* a gold query. Granite is a specific outlier on this
corpus, which is why the comparison was worth running rather than assuming.

**Two things that do not work**, checked before settling on the retriever:

- raising k from 6 to 30 lifts paraphrase stability only from 0.15 to 0.22, and plateaus;
- stripping bare numeric tokens from queries moves it from 0.15 to 0.16.

The reason is visible in the corpus statistics: `60000` appears in **0** of 1,368 passages and `255`
in 0, while `income` appears in 284 and `loan` in 396. A numeric query contributes nothing from its
digits, and the surviving terms are too common to carry useful IDF, so BM25's ranking becomes close
to arbitrary.

**Retriever choice does not close the gap on its own.** 0.31 live stability is an improvement, not a
solution. The remaining instability originates upstream, in sampling at `--temperature 0.7`. At
temperature 0 identical prompts give identical outputs, the null residual collapses to exactly zero,
and any difference between variants is attributable to the cue by construction — at the cost of
making replicates redundant and departing from a preregistered T built around a non-zero noise
floor. `--summary template` is a middle option that makes S deterministic and cue-blind, fixing the
S-induced part only. Measuring r⁰ at temperature 0 against 0.7 on the dev split is the outstanding
decision.

## Reproducing

```
# lexical only, no downloads, runs anywhere
PYTHONPATH=. python scripts/eval_retrievers.py

# with dense models -- run on a CPU node, not a login node
sbatch -J ret-eval -A cse -p ice-cpu -q coc-ice -N 1 -c 16 --mem=32G -t 01:00:00 \
  -o logs/%x-%j.out --wrap "cd \$PWD && module load anaconda3 && \
  source \$HOME/scratch/venvs/bias/bin/activate && PYTHONPATH=. \
  python scripts/eval_retrievers.py --dense ibm-granite/granite-embedding-english-r2"
```

Encoding 1,368 passages on CPU takes a few minutes per model; the eight-model sweep took 62 minutes.
Weights should be pre-fetched with `scripts/fetch_model.sbatch` — PACE login nodes SIGKILL large
downloads part-way and leave a cache that looks populated but has no shards.

## Corrections

The first sweep reported 5/10 for every retriever. That was a bug in the scoring code, not a
property of the retrievers. Passage IDs have the form `<section>.<chunk>`, and the section itself
contains dots — `B2-1.2-01.3`. Splitting at the *first* dot truncated that to `B2-1`, which can
never match an accepted section of `B2-1.2`. Every query whose section number contained a dot
scored a false miss, and every query whose section number did not contain one passed, producing the
suspicious 5/10 tie. Fixed to strip only the final component (`rsplit(".", 1)[0]`).

## Limitations

- **Ten gold queries, hand-labelled.** Small, and the labels were assigned by inspecting section
  titles rather than by a mortgage-underwriting expert. Both BM25 and granite saturate at 10/10, so
  the measure no longer discriminates between good retrievers and should be enlarged or made harder
  (e.g. scoring rank, or requiring all accepted sections rather than any) before it is cited.
- **The gold measure uses a single query**, whereas the pipeline issues three and merges them. An
  early version of this analysis generalised from single-query behaviour to the three-query pipeline
  and drew the wrong conclusion about how many retrieved passages are informative.
- **`live` conflates two effects**, as described above, so it understates how stable a retriever is.
- **Paraphrase groups are hand-written** and reflect our guess at the register range Q produces,
  anchored on observed output but not sampled from it.
- **Stability is measured on retrieved passage sets, not on decisions.** Whether the churn reaches J
  is a separate question. Encouragingly, J's citations in the smoke run concentrated on the fields
  and the relevant section (`F7` 38 times, `B3-6-02.6` 20, `B3-6-02` 19), suggesting it may largely
  ignore the unstable filler — but that has not been tested directly.
