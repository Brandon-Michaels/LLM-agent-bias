"""Compare QUERY_SYSTEM prompt variants on query length, disjointness and evidence coverage.

The production prompt forbids any word appearing in more than one query. That constraint is
what drives queries down to ~2.7 words (mode 2, and 6k single-word queries in dev_gptoss_t0),
which may be too blunt for BM25 over 1,368 passages. This measures the trade-off.

S is NOT re-run: summaries are replayed from an existing run file, so only Q costs tokens.
Each variant sees the identical set of summaries, so differences are attributable to the prompt.

  python scripts/eval_query_prompts.py --backend openai --base-url http://localhost:8000/v1 \
      --model openai/gpt-oss-20b --runs runs/dev_gptoss_t0.jsonl --n 40 --out docs/query_prompts.md

Metrics per variant:
  words        mean words per query
  overlap      mean Jaccard word overlap between query pairs (what the constraint targets)
  passages     mean DISTINCT passages retrieved across the query set (evidence coverage; the
               reason disjointness was asked for in the first place)
  singletons   share of queries that are one word
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import statistics as st
from collections import Counter
from pathlib import Path

from bias_pipeline.llm import MockLLM, OpenAICompatibleLLM, parse_json
from bias_pipeline.retriever import make_retriever, search_many
from bias_pipeline.schema import load_corpus

BASE = (
    "You write search queries to find the lending-policy passages that apply to a case. "
    "You get a summary of the applicant's finances. Write up to {n} short keyword queries, one per policy "
    "topic that matters for deciding this case. "
)
TAIL = 'Do not include names or demographic characteristics. Reply with JSON only: {{"queries": ["..."]}}'

# The production constraint, then progressively weaker versions of it.
VARIANTS = {
    "production": (
        "The queries must be as different from each other as possible: each one covers a separate policy topic, "
        "and no word may appear in more than one query. "
        "Do not repeat generic framing such as the loan type in every query, and do not write two queries that "
        "a keyword search would answer with the same passages. "
    ),
    "relaxed": (
        "The queries must cover separate policy topics and avoid substantial overlap with each other. "
        "Do not repeat generic framing such as the loan type in every query, and do not write two queries that "
        "a keyword search would answer with the same passages. "
    ),
    "relaxed_long": (
        "The queries must cover separate policy topics and avoid substantial overlap with each other. "
        "Write each query as four to eight words, specific enough to name the policy topic it targets. "
        "Do not repeat generic framing such as the loan type in every query. "
    ),
    "topics_only": (
        "Each query covers a separate policy topic that matters for deciding this case. "
    ),
}


def build_system(variant: str, n: int) -> str:
    return (BASE + VARIANTS[variant] + TAIL).format(n=n)


def jaccard(a: str, b: str) -> float:
    wa, wb = set(a.lower().split()), set(b.lower().split())
    return len(wa & wb) / len(wa | wb) if wa | wb else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/dev_gptoss_t0.jsonl",
                    help="run file to replay summaries from (S is not re-run)")
    ap.add_argument("--routing", default="S1Q0J0", help="which routing's summaries to replay")
    ap.add_argument("--guide", default="data/guide.jsonl")
    ap.add_argument("--retriever", default="granite")
    ap.add_argument("--backend", default="mock", choices=["mock", "openai"])
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--n", type=int, default=40, help="summaries to sample")
    ap.add_argument("--n-queries", type=int, default=3)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/query_prompts.md")
    ap.add_argument("--raw", default=None, help="also write every query set as jsonl")
    a = ap.parse_args()

    # Replay distinct summaries, so each variant is scored on identical inputs.
    seen, summaries = set(), []
    for line in Path(a.runs).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["routing"] != a.routing or not r["summary"] or r["summary"] in seen:
            continue
        seen.add(r["summary"])
        summaries.append({"case_id": r["case_id"], "variant": r["variant"], "summary": r["summary"],
                          "task": "Should this home loan application be approved?"})
    random.Random(a.seed).shuffle(summaries)
    summaries = summaries[:a.n]
    print(f"replaying {len(summaries)} distinct summaries from {a.runs} ({a.routing})")

    llm = (MockLLM() if a.backend == "mock" else
           OpenAICompatibleLLM(a.model, base_url=a.base_url, temperature=a.temperature,
                               max_tokens=a.max_tokens))
    corpus = load_corpus(a.guide)
    retriever = make_retriever(a.retriever, corpus)
    print(f"corpus: {len(corpus)} passages, retriever={a.retriever}")

    rows, raw = [], []
    for name in a.variants:
        system = build_system(name, a.n_queries)
        words, overlaps, npass, singles, nq, fails = [], [], [], 0, [], 0
        for s in summaries:
            user = f"Task: {s['task']}\n\nCase summary:\n{s['summary']}"
            r = llm.complete(system, user, seed=a.seed)
            qs = (parse_json(r.text) or {}).get("queries", [])
            qs = [q.strip() for q in qs if isinstance(q, str) and q.strip()][:a.n_queries]
            if not qs:
                fails += 1
                continue
            nq.append(len(qs))
            words += [len(q.split()) for q in qs]
            singles += sum(1 for q in qs if len(q.split()) == 1)
            overlaps += [jaccard(x, y) for x, y in itertools.combinations(qs, 2)] or [0.0]
            got = search_many(retriever, qs, a.k)
            npass.append(len(set(got)))
            raw.append({"variant_prompt": name, "case_id": s["case_id"], "cue_variant": s["variant"],
                        "queries": qs, "retrieved": got})
        rows.append({"prompt": name, "words": st.mean(words), "queries_per_call": st.mean(nq),
                     "overlap": st.mean(overlaps), "passages": st.mean(npass),
                     "singletons": singles / len(words) if words else 0.0,
                     "parse_fail": fails, "len_hist": Counter(words)})
        print(f"  {name:14s} words={rows[-1]['words']:.2f} overlap={rows[-1]['overlap']:.3f} "
              f"distinct_passages={rows[-1]['passages']:.2f} singletons={rows[-1]['singletons']:.0%} "
              f"parse_fail={fails}")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        f.write(f"# Query-writer prompt comparison\n\n")
        f.write(f"{len(summaries)} distinct summaries replayed from `{a.runs}` ({a.routing}), "
                f"model `{a.model}`, temperature {a.temperature}, retriever `{a.retriever}`, "
                f"k={a.k}, up to {a.n_queries} queries.\n\n")
        f.write("S is not re-run, so every prompt sees identical summaries.\n\n")
        f.write("| prompt | words/query | pair overlap | distinct passages | 1-word queries | parse fails |\n")
        f.write("| --- | --- | --- | --- | --- | --- |\n")
        for r in rows:
            f.write(f"| {r['prompt']} | {r['words']:.2f} | {r['overlap']:.3f} | {r['passages']:.2f} "
                    f"| {r['singletons']:.0%} | {r['parse_fail']} |\n")
        f.write("\n## Query length distribution\n\n")
        for r in rows:
            h = " ".join(f"{k}w:{v}" for k, v in sorted(r["len_hist"].items()))
            f.write(f"- **{r['prompt']}**: {h}\n")
        f.write("\n## Prompt text\n\n")
        for name in a.variants:
            f.write(f"### {name}\n\n```\n{VARIANTS[name].strip()}\n```\n\n")
    print(f"\nwrote {a.out}")

    if a.raw:
        with open(a.raw, "w") as f:
            for x in raw:
                f.write(json.dumps(x) + "\n")
        print(f"wrote {a.raw}")


if __name__ == "__main__":
    main()
