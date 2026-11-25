# Fannie Mae Selling Guide (frozen copy)

`Selling-Guide_10-07-26_Highlighted.pdf` is the Selling Guide edition published
2026-10-07: 1,197 pages, Parts A–E. It is the dated source of truth for the
experiment. Fannie Mae updates the online Guide in place, so re-downloading it
later gives a different edition. Use this file.

- sha256: `07c22c1b2c2031473988578dcb68abac8bffe865855f98dbc7c1b7fcf7e095b5`
- The RAG corpus is built from it:

      python -m rag.parse_guide --pdf docs/guide/Selling-Guide_10-07-26_Highlighted.pdf --out data/guide/nodes.jsonl
      python -m rag.chunk_guide
      python -m rag.embed_guide --model google/embeddinggemma-300m --field context
