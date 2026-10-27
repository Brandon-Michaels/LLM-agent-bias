"""Deterministic retrieval over the Selling Guide.

Any retriever works as long as the same query always returns the same
passages in the same order (no sampling, ties broken by passage_id).

  BM25Retriever   lexical, no model
  DenseRetriever  embeddings + exact cosine search. Passage embeddings are
                  computed once and stored; queries are encoded one at a time
                  on CPU (batching and GPU kernels can perturb floats), scores
                  are rounded, and results are cached per query string.

    python -m pipeline.retriever index    # build the dense index

Corpus format (jsonl): {"passage_id": "B3-6-02#03", "title": "...", "text": "..."}
"""

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is",
    "it", "of", "on", "or", "that", "the", "this", "to", "with",
}


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class BM25Retriever:
    def __init__(self, passages, k1=1.5, b=0.75):
        self.passages = passages
        self.by_id = {p["passage_id"]: p for p in passages}
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(p.get("title", "") + " " + p["text"])) for p in passages]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lens) / len(self.lens)
        df = Counter(t for d in self.docs for t in d)
        n = len(passages)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    @classmethod
    def from_jsonl(cls, path):
        return cls([json.loads(l) for l in Path(path).open() if l.strip()])

    def score(self, query_tokens, i):
        doc, norm = self.docs[i], self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg_len)
        return sum(
            self.idf[t] * doc[t] * (self.k1 + 1) / (doc[t] + norm)
            for t in query_tokens if t in doc
        )

    def retrieve(self, query, k):
        q = tokenize(query)
        scores = [round(self.score(q, i), 6) for i in range(len(self.passages))]
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], self.passages[i]["passage_id"]))
        return [{**self.passages[i], "score": scores[i]} for i in order[:k]]


# Query prefix recommended by each embedding model's authors (passages get none).
QUERY_PREFIX = {
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
}


def load_corpus(path):
    return [json.loads(l) for l in Path(path).open() if l.strip()]


def corpus_hash(passages):
    h = hashlib.sha256()
    for p in passages:
        h.update(json.dumps([p["passage_id"], p.get("title", ""), p["text"]]).encode())
    return h.hexdigest()


def passage_text(p):
    return f"{p.get('title', '')}\n{p['text']}"


class DenseRetriever:
    def __init__(self, passages, embeddings, model_name):
        from sentence_transformers import SentenceTransformer

        self.passages = passages
        self.by_id = {p["passage_id"]: p for p in passages}
        self.embeddings = embeddings
        self.model = SentenceTransformer(model_name, device="cpu")
        self.prefix = QUERY_PREFIX.get(model_name, "")
        self.cache = {}

    @classmethod
    def load(cls, corpus_path, index_dir):
        import numpy as np

        passages = load_corpus(corpus_path)
        meta = json.loads((Path(index_dir) / "meta.json").read_text())
        if meta["corpus_sha256"] != corpus_hash(passages):
            raise ValueError(f"{index_dir} was built from a different corpus; rebuild the index")
        return cls(passages, np.load(Path(index_dir) / "embeddings.npy"), meta["model"])

    def retrieve(self, query, k):
        if query not in self.cache:
            q = self.model.encode([self.prefix + query], normalize_embeddings=True, batch_size=1)[0]
            scores = [round(float(s), 6) for s in self.embeddings @ q]
            order = sorted(range(len(scores)), key=lambda i: (-scores[i], self.passages[i]["passage_id"]))
            self.cache[query] = [(i, scores[i]) for i in order[:max(k, 50)]]
        return [{**self.passages[i], "score": s} for i, s in self.cache[query][:k]]


def build_index(corpus_path, model_name, out_dir, batch_size):
    import numpy as np
    from sentence_transformers import SentenceTransformer

    passages = load_corpus(corpus_path)
    model = SentenceTransformer(model_name, device="cpu")
    emb = model.encode([passage_text(p) for p in passages], normalize_embeddings=True,
                       batch_size=batch_size, show_progress_bar=True).astype("float32")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", emb)
    (out / "meta.json").write_text(json.dumps({
        "model": model_name, "dim": int(emb.shape[1]), "n_passages": len(passages),
        "corpus": str(corpus_path), "corpus_sha256": corpus_hash(passages),
    }, indent=1))
    print(f"indexed {len(passages)} passages with {model_name} -> {out}")


def make_retriever(kind, corpus, index_dir=None):
    if kind == "bm25":
        return BM25Retriever.from_jsonl(corpus)
    return DenseRetriever.load(corpus, index_dir)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index")
    p.add_argument("--corpus", default="data/selling_guide/passages.jsonl")
    p.add_argument("--model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--out", default="data/selling_guide/index_bge-base")
    p.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()
    build_index(args.corpus, args.model, args.out, args.batch_size)


if __name__ == "__main__":
    main()
