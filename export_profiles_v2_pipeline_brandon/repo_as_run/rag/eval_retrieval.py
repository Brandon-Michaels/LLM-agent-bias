"""Score retrieval configurations against hand-labeled queries.

Each query in data/eval/retrieval_queries.jsonl lists the chunk IDs that
correctly answer it. Metrics, averaged over queries:
  hit@5     a correct chunk is in the top 5
  recall@5  share of the correct chunks found in the top 5
  mrr@10    1 / rank of the first correct chunk (0 if not in the top 10)

Runs BM25 and TF-IDF once, plus dense and hybrid for every embedding model
whose index exists in data/guide/index (others are skipped with a note).

    python -m rag.eval_retrieval --out data/eval/retrieval_results.json
"""

import argparse
import json
from pathlib import Path

from .retrieve import EMBED_MODELS, Retriever, embedding_path

K, MRR_K = 5, 10


def score(ranked, relevant):
    rel = set(relevant)
    first = next((r for r, c in enumerate(ranked[:MRR_K], 1) if c in rel), None)
    return {
        "hit@5": float(any(c in rel for c in ranked[:K])),
        "recall@5": len(rel & set(ranked[:K])) / len(rel),
        "mrr@10": 1 / first if first else 0.0,
    }


def mean(rows, key):
    return sum(r[key] for r in rows) / len(rows) if rows else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="data/eval/retrieval_queries.jsonl")
    ap.add_argument("--chunks", default="data/guide/chunks.jsonl")
    ap.add_argument("--index-dir", default="data/guide/index")
    ap.add_argument("--field", default="text")
    ap.add_argument("--out", default=None, help="optional JSON with per-query ranks")
    args = ap.parse_args()

    queries = [json.loads(l) for l in Path(args.queries).open()]
    configs = [("bm25", None), ("tfidf", None)]
    for model in EMBED_MODELS:
        if embedding_path(args.index_dir, model, args.field).exists():
            configs += [("dense", model), ("hybrid", model)]
        else:
            print(f"skipping {model}: no {args.field} index (run rag.embed_guide)")

    results = []
    for method, model in configs:
        kw = {"embed_model": model} if model else {}
        r = Retriever(args.chunks, method, args.field, index_dir=args.index_dir, **kw)
        rows = []
        for q in queries:
            ranked = [h["chunk_id"] for h in r.retrieve(q["query"], MRR_K)]
            rows.append(dict(qid=q["qid"], style=q["style"], ranked=ranked, **score(ranked, q["relevant"])))
        results.append({"method": method, "model": model, "config": r.config, "per_query": rows})

    styles = sorted({q["style"] for q in queries})
    head = f"{'method':<7} {'model':<40} {'hit@5':>6} {'rec@5':>6} {'mrr@10':>7}  " + \
           "  ".join(f"{s[:7] + ' mrr':>11}" for s in styles)
    print(f"\n{len(queries)} queries ({', '.join(f'{s}: {sum(q['style'] == s for q in queries)}' for s in styles)})")
    print(head)
    print("-" * len(head))
    for res in results:
        rows = res["per_query"]
        by_style = "  ".join(f"{mean([x for x in rows if x['style'] == s], 'mrr@10'):>11.3f}" for s in styles)
        print(f"{res['method']:<7} {res['model'] or '-':<40} {mean(rows, 'hit@5'):>6.3f} "
              f"{mean(rows, 'recall@5'):>6.3f} {mean(rows, 'mrr@10'):>7.3f}  {by_style}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=1))
        print(f"\nper-query results -> {args.out}")


if __name__ == "__main__":
    main()
