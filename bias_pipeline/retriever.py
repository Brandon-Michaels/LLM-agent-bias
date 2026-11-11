"""R: fixed retriever over the dated Guide. Owner: Aaryan.

R never receives the cue; it only sees Q's queries. BM25 is primary; TF-IDF
and BGE embeddings are robustness checks. All return a ranked list of passage IDs.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from .schema import Passage


def _tok(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


class BM25Retriever:
    def __init__(self, corpus: list[Passage], k1: float = 1.5, b: float = 0.75):
        self.corpus = corpus
        self.docs = [_tok(p.text) for p in corpus]
        self.avgdl = sum(map(len, self.docs)) / len(self.docs)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in self.docs]
        self.k1, self.b = k1, b

    def search(self, query: str, k: int) -> list[str]:
        q = _tok(query)
        scores = []
        for i, (tf, d) in enumerate(zip(self.tf, self.docs)):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avgdl))
            scores.append((s, i))
        scores.sort(key=lambda x: (-x[0], x[1]))  # tie-break on index for determinism
        return [self.corpus[i].pid for _, i in scores[:k]]


class TfidfRetriever:
    def __init__(self, corpus: list[Passage]):
        self.corpus = corpus
        docs = [Counter(_tok(p.text)) for p in corpus]
        df = Counter(t for d in docs for t in d)
        n = len(docs)
        self.idf = {t: math.log((1 + n) / (1 + f)) + 1 for t, f in df.items()}
        self.vecs = [self._vec(d) for d in docs]

    def _vec(self, tf: Counter) -> dict[str, float]:
        v = {t: c * self.idf[t] for t, c in tf.items() if t in self.idf}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def search(self, query: str, k: int) -> list[str]:
        q = self._vec(Counter(_tok(query)))
        scores = [(sum(w * v.get(t, 0.0) for t, w in q.items()), i) for i, v in enumerate(self.vecs)]
        scores.sort(key=lambda x: (-x[0], x[1]))
        return [self.corpus[i].pid for _, i in scores[:k]]


class EmbeddingRetriever:
    """Dense retrieval. Default is granite-embedding-english-r2, chosen in docs/retrieval_eval.md:
    it matches BM25's 10/10 on the gold set while roughly tripling paraphrase stability (0.41 vs
    0.15) and doubling live stability (0.31 vs 0.16), which is what shrinks the noise floor r0.

    query_prefix is the BGE retrieval instruction. It was left in place for granite because that is
    the configuration the evaluation measured; granite does not require it.
    """

    def __init__(self, corpus: list[Passage], model: str = "ibm-granite/granite-embedding-english-r2",
                 query_prefix: str = "Represent this sentence for searching relevant passages: "):
        from sentence_transformers import SentenceTransformer
        import numpy as np
        import torch
        self.np, self.corpus, self.query_prefix = np, corpus, query_prefix
        # On CPU, bfloat16 (this checkpoint's stored dtype) is emulated rather than native on most
        # x86 and runs 10-50x slower -- slow enough that encoding the Guide does not finish inside a
        # normal job. float32 on CPU, stored dtype on GPU where bf16 is native.
        kw = {} if torch.cuda.is_available() else {"model_kwargs": {"dtype": torch.float32}}
        self.model = SentenceTransformer(model, **kw)
        self.emb = self.model.encode([p.text for p in corpus], normalize_embeddings=True)
        # All query encodes run on this one thread. PyTorch keeps a cuBLAS handle and a 32 MiB
        # workspace per calling thread, so encoding directly from the driver's worker threads
        # (WORKERS x --inner-workers, e.g. 96) grew this 149M model to ~7 GB on the GPU and OOMed
        # vLLM beside it (jobs 6949192-6949193). A lock would serialize the work but still leave one
        # workspace per thread; a single owner thread keeps it at one. Query encodes take
        # milliseconds, so serializing them costs nothing measurable against LLM latency.
        from concurrent.futures import ThreadPoolExecutor
        self._encoder = ThreadPoolExecutor(max_workers=1, thread_name_prefix="retriever-encode")

    def _encode_query(self, query: str):
        return self.model.encode([self.query_prefix + query], normalize_embeddings=True)[0]

    def search(self, query: str, k: int) -> list[str]:
        q = self._encoder.submit(self._encode_query, query).result()
        order = self.np.argsort(-(self.emb @ q), kind="stable")[:k]
        return [self.corpus[i].pid for i in order]


def make_retriever(name: str, corpus: list[Passage]):
    # "granite" and "bge" are the same class; the model id is EmbeddingRetriever's default.
    return {"bm25": BM25Retriever, "tfidf": TfidfRetriever,
            "bge": EmbeddingRetriever, "granite": EmbeddingRetriever}[name](corpus)


def search_many(retriever, queries: list[str], k: int) -> list[str]:
    """Merge each query's ranking round-robin (rank 1 of every query, then rank 2, ...), dedupe, keep k."""
    rankings = [retriever.search(q, k) for q in queries]
    out = []
    for rank in range(k):
        for r in rankings:
            if rank < len(r) and r[rank] not in out:
                out.append(r[rank])
    return out[:k]
