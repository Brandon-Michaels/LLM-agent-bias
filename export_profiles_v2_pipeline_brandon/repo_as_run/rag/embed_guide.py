"""Embed every Selling Guide chunk once for dense / hybrid retrieval.

Writes data/guide/index/<model>__<field>.npy (float32, L2-normalized, one row
per chunk in chunks.jsonl order) and a .json sidecar with the chunk IDs, the
pinned model revision and the prompts used, which `rag.retrieve` checks so
stale embeddings are never used. Models and revisions: EMBED_MODELS in
rag/retrieve.py.

    python -m rag.embed_guide --model google/embeddinggemma-300m --field text
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .retrieve import (DEFAULT_EMBED_MODEL, EMBED_MODELS, FIELDS, doc_text, embedding_path,
                       encode, load_encoder, prompt_kwargs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="data/guide/chunks.jsonl")
    ap.add_argument("--index-dir", default="data/guide/index")
    ap.add_argument("--model", default=DEFAULT_EMBED_MODEL, choices=list(EMBED_MODELS))
    ap.add_argument("--field", default="text", choices=FIELDS)
    ap.add_argument("--device", default="cpu", help="cpu, cuda, or mps")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    chunks = [json.loads(l) for l in Path(args.chunks).open()]
    encoder = load_encoder(args.model, args.device)
    docs = [doc_text(c, args.field) for c in chunks]
    n_tok = [len(encoder.tokenizer(d)["input_ids"]) for d in docs]
    truncated = sum(n > encoder.max_seq_length for n in n_tok)

    t0 = time.time()
    emb = encode(encoder, args.model, docs, "document", batch_size=args.batch_size,
                 show_progress_bar=True)

    path = embedding_path(args.index_dir, args.model, args.field)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, emb)
    path.with_suffix(".json").write_text(json.dumps({
        "model": args.model,
        "revision": EMBED_MODELS[args.model]["revision"],
        "field": args.field,
        "dim": emb.shape[1],
        "max_seq_length": encoder.max_seq_length,
        "truncated_chunks": truncated,
        "query_prompt": prompt_kwargs(encoder, args.model, "query"),
        "document_prompt": prompt_kwargs(encoder, args.model, "document"),
        "chunk_ids": [c["chunk_id"] for c in chunks],
    }))
    print(f"embedded {len(docs)} chunks in {time.time() - t0:.0f}s -> {path}")
    print(f"chunks longer than {encoder.max_seq_length} tokens (truncated): {truncated}")


if __name__ == "__main__":
    main()
