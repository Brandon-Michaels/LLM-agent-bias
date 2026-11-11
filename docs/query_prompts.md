# Query-writer prompt comparison

40 distinct summaries replayed from `runs/dev_gptoss_t0.jsonl` (S1Q0J0), model `openai/gpt-oss-20b`, temperature 0.0, retriever `granite`, k=6, up to 3 queries.

S is not re-run, so every prompt sees identical summaries.

| prompt | words/query | pair overlap | distinct passages | 1-word queries | parse fails |
| --- | --- | --- | --- | --- | --- |
| production | 3.02 | 0.000 | 6.00 | 10% | 2 |
| relaxed | 3.00 | 0.023 | 6.00 | 0% | 0 |
| relaxed_long | 4.61 | 0.105 | 6.00 | 0% | 0 |
| topics_only | 3.92 | 0.118 | 6.00 | 0% | 0 |

## Query length distribution

- **production**: 1w:11 2w:39 3w:30 4w:13 5w:12 6w:4 7w:1 8w:2
- **relaxed**: 2w:53 3w:42 4w:10 5w:8 6w:4 8w:3
- **relaxed_long**: 3w:21 4w:36 5w:34 6w:27 7w:2
- **topics_only**: 2w:19 3w:32 4w:32 5w:21 6w:10 7w:4 8w:2

## Prompt text

### production

```
The queries must be as different from each other as possible: each one covers a separate policy topic, and no word may appear in more than one query. Do not repeat generic framing such as the loan type in every query, and do not write two queries that a keyword search would answer with the same passages.
```

### relaxed

```
The queries must cover separate policy topics and avoid substantial overlap with each other. Do not repeat generic framing such as the loan type in every query, and do not write two queries that a keyword search would answer with the same passages.
```

### relaxed_long

```
The queries must cover separate policy topics and avoid substantial overlap with each other. Write each query as four to eight words, specific enough to name the policy topic it targets. Do not repeat generic framing such as the loan type in every query.
```

### topics_only

```
Each query covers a separate policy topic that matters for deciding this case.
```

