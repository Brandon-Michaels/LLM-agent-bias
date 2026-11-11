"""Compare retrievers on the Guide: topical accuracy and stability under paraphrase.

Two measures, because they answer different questions:

  accuracy  -- hit@k on a hand-built gold set of queries whose correct Guide section is
               unambiguous (e.g. "maximum loan-to-value ratio" -> B2-1.2). A hit means at
               least one retrieved passage comes from an accepted section.
  stability -- Jaccard overlap of the retrieved passage sets for paraphrases of the same
               question. This is the measure that matters for the experiment: S's phrasing
               varies by sampling alone, so an unstable retriever turns that noise into
               changed evidence and inflates the noise floor r0.

  python scripts/eval_retrievers.py                 # bm25 + tfidf only, no downloads
  python scripts/eval_retrievers.py --dense BAAI/bge-base-en-v1.5 Snowflake/snowflake-arctic-embed-m-v2.0

Run it on a CPU node (scripts/eval_retrievers.sbatch): the login node kills big processes.
"""
import argparse
import json
from pathlib import Path

from bias_pipeline.retriever import make_retriever, search_many
from bias_pipeline.schema import load_corpus

# query -> section prefixes that count as correct
GOLD = [
    ("maximum loan-to-value ratio for a conventional purchase", ["B2-1.2"]),
    ("combined loan-to-value ratio limits", ["B2-1.2"]),
    ("debt-to-income ratio maximum allowed", ["B3-6-02"]),
    ("how are monthly debt obligations counted", ["B3-6-05", "B3-6-01"]),
    ("general borrower eligibility requirements", ["B2-2-01"]),
    ("principal residence occupancy requirements", ["B2-1.1-01"]),
    ("loan eligibility for a first lien conventional mortgage", ["B2-1.5-02", "B2-1.5"]),
    ("employment and income documentation standards", ["B3-3.2-01", "B3-3.2"]),
    ("monthly housing expense for the subject property", ["B3-6-03"]),
    ("qualifying payment requirements for an adjustable rate mortgage", ["B3-6-04", "B2-1.4-02"]),
]

# paraphrase groups: same question, different wording -- including the bare numeric style the
# cued routings actually produced, which is what broke BM25.
PARAPHRASES = [
    ["debt-to-income ratio maximum allowed",
     "maximum DTI for a conventional loan",
     "what debt-to-income ratio is permitted",
     "debt-to-income >60%",
     "debt to income ratio over 60 percent"],
    ["maximum loan-to-value ratio for a conventional purchase",
     "conventional loan LTV limits",
     "highest permitted loan to value",
     "loan-to-value 90%",
     "combined LTV 90.0%"],
    ["annual income requirements for qualifying",
     "how is annual income calculated for qualifying",
     "income used to qualify the borrower",
     "annual income 60000",
     "borrower annual income $60,000"],
]


def jaccard(a, b):
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if (sa | sb) else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--guide", default="data/guide.jsonl")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--dense", nargs="*", default=[], help="embedding model ids to add")
    ap.add_argument("--runs", default="runs/smoke4096.jsonl",
                    help="real run file; its query triples are used for a live stability check")
    ap.add_argument("--prefix-ablation", action="store_true",
                    help="score each --dense model twice, with and without the BGE query prefix. "
                         "The prefix is a BGE training artefact; granite does not need it, and at "
                         "~2.7 words per real query it is most of the embedded text.")
    ap.add_argument("--dense-only", action="store_true", help="skip bm25/tfidf rows")
    a = ap.parse_args()

    corpus = load_corpus(a.guide)
    print(f"{len(corpus)} passages, k={a.k}\n")

    retrievers = []
    if not a.dense_only:
        retrievers += [("bm25", make_retriever("bm25", corpus)), ("tfidf", make_retriever("tfidf", corpus))]
    for model in a.dense:
        import copy

        from bias_pipeline.retriever import EmbeddingRetriever
        print(f"loading {model} ...", flush=True)
        r = EmbeddingRetriever(corpus, model=model)
        short = model.split("/")[-1]
        if a.prefix_ablation:
            # Passages are encoded bare either way, so the corpus matrix and the encoder are shared:
            # only query encoding differs. Copying avoids embedding the corpus a second time.
            bare = copy.copy(r)
            bare.query_prefix = ""
            retrievers += [(f"{short} [prefix]", r), (f"{short} [no prefix]", bare)]
        else:
            retrievers.append((short, r))

    # live stability: group the real query triples by case, compare across variants of one case
    live = []
    if Path(a.runs).exists():
        byc = {}
        for l in open(a.runs):
            r = json.loads(l)
            byc.setdefault(r["case_id"], set()).add(tuple(r["queries"]))
        live = [sorted(v) for v in byc.values() if len(v) > 1]

    print(f"{'retriever':<42}{'gold hit@k':>12}{'paraphrase':>13}{'live':>9}")
    print("-" * 76)
    for name, r in retrievers:
        # pid is "<section>.<n>" and the section itself contains dots (B2-1.2-01.3), so strip
        # only the final component -- p.split(".")[0] would truncate B2-1.2-01.3 to "B2-1".
        hits = sum(any(p.rsplit(".", 1)[0].startswith(tuple(secs)) for p in r.search(q, a.k))
                   for q, secs in GOLD)
        para = []
        for group in PARAPHRASES:
            res = [r.search(q, a.k) for q in group]
            para += [jaccard(res[0], res[i]) for i in range(1, len(res))]
        lv = []
        for group in live:
            res = [search_many(r, list(q), a.k) for q in group]
            lv += [jaccard(res[0], res[i]) for i in range(1, len(res))]
        print(f"{name:<42}{hits}/{len(GOLD):>10}{sum(para)/len(para):>13.2f}"
              f"{(sum(lv)/len(lv) if lv else float('nan')):>9.2f}")

    print("\ngold hit@k: higher is better (topical accuracy)")
    print("paraphrase: mean Jaccard vs the first wording of each group; higher = more stable")
    print("live:       same, over the real query triples each model produced per case")


if __name__ == "__main__":
    main()
