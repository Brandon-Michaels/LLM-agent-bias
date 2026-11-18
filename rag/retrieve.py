"""Retrieve Selling Guide chunks for a query.

Methods (all deterministic given the query):
  bm25    keyword ranking (Okapi BM25)
  tfidf   keyword ranking (TF-IDF cosine), robustness check
  dense   embedding cosine similarity (EmbeddingGemma by default)
  hybrid  BM25 + dense, merged with reciprocal rank fusion (RRF)
  none    no retrieval ("no RAG" control); always returns []

Default: dense over "context" (DEFAULT_METHOD, DEFAULT_FIELD), the best setup
on queries the pipeline's LLM actually writes (rag.eval_replay).

`field` picks what gets indexed: "text" (plain chunks) or "context" (the
deterministic context prepended to the text, i.e. contextual retrieval).
Ties are broken by chunk order in chunks.jsonl, so equal scores always come
back in the same order. Dense search is exact (no approximate index), queries
are embedded one at a time on CPU, and corpus embeddings are built once by
`rag.embed_guide`.

    r = Retriever(method="hybrid")
    r.retrieve("maximum debt-to-income ratio for manually underwritten loans", k=5)
    -> [{"chunk_id": "B3-6-02#02", "rank": 1, "score": 0.0325, "topic": ...,
         "section": "Maximum DTI Ratios", "text": "..."}, ...]

    python -m rag.retrieve "maximum DTI ratio" --method hybrid --k 5
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from snowballstemmer import stemmer

METHODS = ("bm25", "tfidf", "dense", "hybrid", "none")
FIELDS = ("text", "context")
DEFAULT_EMBED_MODEL = "google/embeddinggemma-300m"
DEFAULT_METHOD, DEFAULT_FIELD = "dense", "context"
# Embedding models we support, each pinned to a Hub revision so everyone gets
# identical weights (and, for custom-code models, identical code). Query and
# document prompts come from the model's own sentence-transformers config when
# it defines them ("query" / "document"); `query_prefix` covers models that
# document a prefix without shipping it in their config.
EMBED_MODELS = {
    "BAAI/bge-base-en-v1.5": {
        "revision": "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
        "query_prefix": "Represent this sentence for searching relevant passages: ",
    },
    "google/embeddinggemma-300m": {  # gated: accept the Gemma license on the Hub first
        "revision": "57c266a740f537b4dc058e1b0cda161fd15afa75",
    },
    "Snowflake/snowflake-arctic-embed-m-v2.0": {
        "revision": "95c2741480856aa9666782eb4afe11959938017f",
        "trust_remote_code": True,
        # Its custom code defaults to xformers attention, which needs a GPU.
        "config_kwargs": {"use_memory_efficient_attention": False, "unpad_inputs": False},
        "transformers4_compat": True,  # its custom code was written for transformers 4.x
    },
}
RRF_K = 60     # standard RRF constant
POOL = 50      # candidates taken from each ranking before fusion

# Words, numbers, and compounds such as "debt-to-income", "b3-6-02", "50%".
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*%?")
_stem = stemmer("english").stemWord


def tokenize(text):
    """Lowercase, drop stopwords, stem. Compounds are kept whole and also split
    ("debt-to-income" -> "debt-to-income", "debt", "income"), so both spellings
    of a query match."""
    out = []
    for tok in TOKEN_RE.findall(text.lower()):
        parts = re.split(r"[-.]", tok.rstrip("%")) if re.search(r"[a-z][-.]|[-.][a-z]", tok) else []
        for t in [tok] + parts:
            if t and t not in ENGLISH_STOP_WORDS:
                out.append(_stem(t))
    return out


def doc_text(chunk, field):
    return chunk["text"] if field == "text" else chunk["context"] + "\n\n" + chunk["text"]


def embedding_path(index_dir, model, field):
    return Path(index_dir) / f"{model.replace('/', '__')}__{field}.npy"


def load_encoder(model, device="cpu"):
    from sentence_transformers import SentenceTransformer

    if model not in EMBED_MODELS:
        raise ValueError(f"unknown embedding model {model!r}; add it to EMBED_MODELS with a pinned revision")
    spec = EMBED_MODELS[model]
    encoder = SentenceTransformer(model, device=device, revision=spec["revision"],
                                  trust_remote_code=spec.get("trust_remote_code", False),
                                  config_kwargs=spec.get("config_kwargs"))
    if spec.get("transformers4_compat"):
        transformers4_compat(encoder[0].auto_model)
    return encoder


def transformers4_compat(model):
    """Make custom model code written for transformers 4.x run correctly on 5.x
    (GTE-style code, e.g. Snowflake arctic-embed v2). Two breakages:

    1. Buffers not saved in the checkpoint (persistent=False) load as zeros or
       garbage. Recompute them as the model's own __init__ does: position IDs
       and the rotary-embedding frequency and cos/sin tables.
    2. PreTrainedModel.get_extended_attention_mask was removed. Restore its
       encoder behavior from transformers 4.57: padding mask -> additive bias.

    Validated for Snowflake arctic-embed-m-v2.0: embeddings are bit-identical
    to an unpatched run under transformers 4.57.6 (40 chunks, 10 queries)."""
    import types

    import torch

    if not hasattr(model, "get_extended_attention_mask"):
        def get_extended_attention_mask(self, attention_mask, input_shape, device=None, dtype=None):
            dtype = dtype or self.dtype
            ext = attention_mask[:, None, :, :] if attention_mask.dim() == 3 else attention_mask[:, None, None, :]
            return (1.0 - ext.to(dtype=dtype)) * torch.finfo(dtype).min
        model.get_extended_attention_mask = types.MethodType(get_extended_attention_mask, model)

    for m in model.modules():
        if isinstance(getattr(m, "position_ids", None), torch.Tensor):
            m.position_ids = torch.arange(m.position_ids.numel(), device=m.position_ids.device)
        if hasattr(m, "inv_freq") and hasattr(m, "_set_cos_sin_cache"):
            dev = m.inv_freq.device
            m.inv_freq = 1.0 / (m.base ** (torch.arange(0, m.dim, 2).float().to(dev) / m.dim))
            m._set_cos_sin_cache(m.max_position_embeddings, dev, torch.get_default_dtype())
            if getattr(m, "scaling_factor", None):  # NTK-scaled variant rebuilds once more
                m._set_cos_sin_cache(m.max_position_embeddings * m.scaling_factor, dev,
                                     torch.get_default_dtype())


def prompt_kwargs(encoder, model, kind):
    """encode() kwargs that apply the model's prompt for kind ("query" or "document")."""
    if kind in (encoder.prompts or {}):
        return {"prompt_name": kind}
    if kind == "query" and EMBED_MODELS[model].get("query_prefix"):
        return {"prompt": EMBED_MODELS[model]["query_prefix"]}
    return {}


def encode(encoder, model, texts, kind, batch_size=32, **kw):
    """L2-normalized float32 embeddings, one row per text."""
    return encoder.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                          convert_to_numpy=True, **prompt_kwargs(encoder, model, kind), **kw
                          ).astype(np.float32)


def rank_order(scores):
    """Indices by descending score; ties keep chunk order (stable sort)."""
    return np.argsort(-scores, kind="stable")


class Retriever:
    def __init__(self, chunks="data/guide/chunks.jsonl", method=DEFAULT_METHOD, field=DEFAULT_FIELD,
                 embed_model=DEFAULT_EMBED_MODEL, index_dir="data/guide/index", cache=None):
        if method not in METHODS or field not in FIELDS:
            raise ValueError(f"method in {METHODS}, field in {FIELDS}")
        self.method, self.field, self.embed_model = method, field, embed_model
        self.chunks = [json.loads(l) for l in Path(chunks).open()]
        self.ids = [c["chunk_id"] for c in self.chunks]
        self.by_id = {c["chunk_id"]: c for c in self.chunks}
        docs = [doc_text(c, field) for c in self.chunks]

        if method in ("bm25", "hybrid"):
            self.bm25 = BM25Okapi([tokenize(d) for d in docs])
        if method == "tfidf":
            self.tfidf = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                                         sublinear_tf=True)
            self.tfidf_docs = self.tfidf.fit_transform(docs)
        if method in ("dense", "hybrid"):
            self._load_dense(index_dir)

        # Disk cache of results, one JSON line per (config, query, k).
        self.cache_path = Path(cache) if cache else None
        self.cache = {}
        if self.cache_path and self.cache_path.exists():
            for line in self.cache_path.open():
                rec = json.loads(line)
                self.cache[rec["key"]] = rec["results"]

    def _load_dense(self, index_dir):
        path = embedding_path(index_dir, self.embed_model, self.field)
        rebuild = f"python -m rag.embed_guide --model {self.embed_model} --field {self.field}"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run: {rebuild}")
        meta = json.loads(path.with_suffix(".json").read_text())
        if meta["chunk_ids"] != self.ids:
            raise ValueError(f"{path} was built from different chunks; run: {rebuild}")
        if meta.get("revision") != EMBED_MODELS[self.embed_model]["revision"]:
            raise ValueError(f"{path} was built with another model revision; run: {rebuild}")
        self.doc_emb = np.load(path)
        self.encoder = load_encoder(self.embed_model)

    @property
    def config(self):
        """Everything that determines the results; log this with each run."""
        cfg = {"method": self.method, "field": self.field, "n_chunks": len(self.ids),
               "chunks_sha": hashlib.sha256("\n".join(self.ids).encode()).hexdigest()[:12]}
        if self.method in ("dense", "hybrid"):
            cfg["embed_model"] = self.embed_model
            cfg["embed_revision"] = EMBED_MODELS[self.embed_model]["revision"]
        if self.method == "hybrid":
            cfg.update(rrf_k=RRF_K, pool=POOL)
        return cfg

    def _scores(self, method, query):
        if method == "bm25":
            return self.bm25.get_scores(tokenize(query))
        if method == "tfidf":
            return (self.tfidf_docs @ self.tfidf.transform([query]).T).toarray().ravel()
        q = encode(self.encoder, self.embed_model, [query], "query", batch_size=1)[0]
        return self.doc_emb @ q

    def _ranked(self, query):
        """(index, score) pairs, best first."""
        if self.method != "hybrid":
            scores = self._scores(self.method, query)
            return [(i, float(scores[i])) for i in rank_order(scores)]
        fused = np.zeros(len(self.ids))
        for m in ("bm25", "dense"):
            for rank, i in enumerate(rank_order(self._scores(m, query))[:POOL], 1):
                fused[i] += 1 / (RRF_K + rank)
        return [(i, float(fused[i])) for i in rank_order(fused) if fused[i] > 0]

    def retrieve(self, query, k=5):
        if self.method == "none":
            return []
        key = hashlib.sha256(json.dumps([self.config, query, k]).encode()).hexdigest()
        if key not in self.cache:
            self.cache[key] = [{"chunk_id": self.ids[i], "rank": r, "score": round(s, 6)}
                               for r, (i, s) in enumerate(self._ranked(query)[:k], 1)]
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with self.cache_path.open("a") as f:
                    f.write(json.dumps({"key": key, "query": query, "k": k,
                                        "results": self.cache[key]}) + "\n")
        return [dict(h, **self._passage(h["chunk_id"])) for h in self.cache[key]]

    def retrieve_many(self, queries, k=5):
        """Top-k for each query, merged by RRF across queries, deduplicated.
        Returns at most k * len(queries) passages, best first."""
        fused, first_seen = {}, {}
        for qi, q in enumerate(queries):
            for h in self.retrieve(q, k):
                fused[h["chunk_id"]] = fused.get(h["chunk_id"], 0) + 1 / (RRF_K + h["rank"])
                first_seen.setdefault(h["chunk_id"], (qi, h["rank"]))
        order = sorted(fused, key=lambda c: (-fused[c], first_seen[c]))
        return [dict(chunk_id=c, rank=r, score=round(fused[c], 6), **self._passage(c))
                for r, c in enumerate(order, 1)]

    def passages(self, chunk_ids):
        """Replay: the exact passages for logged chunk IDs, in the given order."""
        return [dict(chunk_id=c, **self._passage(c)) for c in chunk_ids]

    def _passage(self, chunk_id):
        c = self.by_id[chunk_id]
        return {"topic": c["topic"], "section": c["section"], "text": c["text"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="+", help="one or more queries (several are merged by RRF)")
    ap.add_argument("--method", default=DEFAULT_METHOD, choices=METHODS)
    ap.add_argument("--field", default=DEFAULT_FIELD, choices=FIELDS)
    ap.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL, choices=list(EMBED_MODELS))
    ap.add_argument("--chunks", default="data/guide/chunks.jsonl")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    r = Retriever(args.chunks, args.method, args.field, args.embed_model)
    hits = r.retrieve(args.query[0], args.k) if len(args.query) == 1 else r.retrieve_many(args.query, args.k)
    print(json.dumps(r.config))
    for h in hits:
        print(f"{h['rank']:>2}. {h['chunk_id']:<16} {h['score']:.4f}  {h['topic']} > {h['section']}")


if __name__ == "__main__":
    main()
