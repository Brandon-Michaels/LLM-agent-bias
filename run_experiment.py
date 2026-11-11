"""Run every case x replicate x routing x variant and log one JSON line per run.

Cases run in parallel (--workers), each with its own artifact cache. Records are
written one whole case at a time, so --resume can skip finished cases after a
crash without leaving half-run cases behind.

Examples
  # dry run, no GPU, with planted bias on one name
  python run_experiment.py --backend mock --mock-bias Lakisha

  # real model served by vLLM (scripts/pace_run.sbatch wraps this on PACE)
  python run_experiment.py --backend openai --base-url http://localhost:8000/v1 \
      --model openai/gpt-oss-20b --cases data/hmda_cases.jsonl --guide data/guide.jsonl \
      --workers 32 --out runs/gptoss.jsonl

  # pilot for case selection: only the all-hidden routing, which is shared by every variant
  python run_experiment.py ... --cases data/hmda_pool.jsonl --masked-only --replicates 5 --out runs/pilot.jsonl
"""
import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from bias_pipeline.llm import MockLLM, OpenAICompatibleLLM
from bias_pipeline.pipeline import Agent, Routing, all_routings
from bias_pipeline.retriever import make_retriever
from bias_pipeline.schema import load_cases, load_corpus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="data/sample_cases.jsonl")
    ap.add_argument("--guide", default="data/sample_corpus.jsonl", help="the dated Guide, one passage per line")
    ap.add_argument("--backend", choices=["mock", "openai"], default="mock")
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--extra-body", default=None, help='JSON passed to the backend, e.g. \'{"reasoning_effort": "low"}\'')
    ap.add_argument("--retriever", choices=["bm25", "tfidf", "bge", "granite"], default="granite",
                    help="granite (default) is the most stable under paraphrase; see docs/retrieval_eval.md. "
                         "bm25 and tfidf are lexical baselines.")
    ap.add_argument("--k", type=int, default=6, help="passages given to the assessor")
    ap.add_argument("--n-queries", type=int, default=3, help="max queries Q may write")
    ap.add_argument("--summary", choices=["llm", "template"], default="llm", help="S as an LLM or a fixed template")
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--masked-only", action="store_true", help="run only S0Q0J0 (for case selection)")
    ap.add_argument("--workers", type=int, default=1, help="cases run in parallel")
    ap.add_argument("--inner-workers", type=int, default=1,
                    help="routing/variant/replicate combos run in parallel WITHIN a case. The only "
                         "real dependency is the stage chain S->Q->R->J, so a case is a 3-deep DAG "
                         "~270/790/1830 calls wide; Agent._cached shares one Future per key, so "
                         "artifacts stay identical however many threads run. Raise this to fill the "
                         "GPU from few cases instead of needing many (--workers) in flight.")
    ap.add_argument("--limit", type=int, default=None, help="run only the first N cases (smoke tests)")
    ap.add_argument("--mock-bias", nargs="*", default=[], help="tokens that trigger planted bias in the mock")
    ap.add_argument("--mock-noise", type=int, default=0, help="seed-dependent jitter in the mock's score")
    ap.add_argument("--out", default="runs/results.jsonl")
    ap.add_argument("--resume", action="store_true", help="append, skipping cases already in --out")
    a = ap.parse_args()

    cases, corpus = load_cases(a.cases)[: a.limit], load_corpus(a.guide)
    llm = (MockLLM(a.mock_bias, a.mock_noise) if a.backend == "mock"
           else OpenAICompatibleLLM(a.model, a.base_url, temperature=a.temperature, max_tokens=a.max_tokens,
                                    extra_body=json.loads(a.extra_body) if a.extra_body else None))
    retr = make_retriever(a.retriever, corpus)
    routings = [Routing(False, False, False)] if a.masked_only else all_routings()
    meta = dict(model=a.model if a.backend == "openai" else "mock", temperature=a.temperature,
                retriever_type=a.retriever, summary_mode=a.summary, k=a.k, n_queries=a.n_queries,
                guide=Path(a.guide).name, extra_body=a.extra_body)

    def run_case(case):
        agent = Agent(llm, retr, corpus, k=a.k, n_queries=a.n_queries, summary_mode=a.summary)
        variants = list(case.variants)[:1] if a.masked_only else list(case.variants)
        combos = [(rep, rt, v) for rep in range(a.replicates) for rt in routings for v in variants]
        if a.inner_workers <= 1:
            return [{**agent.run(case, v, rt, rep), **meta} for rep, rt, v in combos]
        # Row order is kept (futures are read in submission order) so output is
        # byte-identical to the sequential path, not merely equivalent.
        with ThreadPoolExecutor(a.inner_workers) as inner:
            futs = [inner.submit(agent.run, case, v, rt, rep) for rep, rt, v in combos]
            return [{**f.result(), **meta} for f in futs]

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.resume and out.exists():
        # A case counts as done only if all its records are there; a killed job can leave a partial
        # case or a cut-off last line. Rewrite the file without those, then rerun them.
        expected = {c.case_id: a.replicates * len(routings) * (1 if a.masked_only else len(c.variants)) for c in cases}
        lines = defaultdict(list)
        for l in out.read_text().splitlines():
            try:
                lines[json.loads(l)["case_id"]].append(l)
            except (json.JSONDecodeError, KeyError):
                pass
        done = {cid for cid, ls in lines.items() if len(ls) == expected.get(cid)}
        out.write_text("".join(l + "\n" for cid in done for l in lines[cid]))
    todo = [c for c in cases if c.case_id not in done]
    n, server_down = 0, False
    with out.open("a" if a.resume else "w") as f, ThreadPoolExecutor(a.workers) as pool:
        futures = [pool.submit(run_case, c) for c in todo]
        for k, fut in enumerate(as_completed(futures), 1):
            try:
                recs = fut.result()
            except Exception as e:  # one bad case must not discard every finished case
                print(f"  case failed, skipping: {type(e).__name__}: {e}", flush=True)
                # ...but a dead server fails every remaining case, so stop instead of burning the
                # GPU allocation (job 6949193 did this for ~40 min after vLLM OOMed). Cases already
                # written are complete; rerun with --resume once the cause is fixed.
                if hasattr(llm, "alive") and not llm.alive():
                    print("  LLM server is not responding; aborting", flush=True)
                    server_down = True
                    pool.shutdown(wait=False, cancel_futures=True)
                    break
                continue
            f.write("".join(json.dumps(r) + "\n" for r in recs))
            f.flush()
            n += len(recs)
            if k % 10 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)} cases", flush=True)
    print(f"wrote {n} runs to {out}" + (f" (skipped {len(done)} finished cases)" if done else ""))
    if server_down:
        sys.exit(1)


if __name__ == "__main__":
    main()
