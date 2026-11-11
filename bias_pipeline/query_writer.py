"""Q: query writer. Owner: Kriti.

Reads S's summary (and the cue, if routed to Q) and writes up to n search
queries for applicable policy. Queries go to a fixed retriever, so any cue
word that slips into a query is logged as leakage.

The disjointness instruction asks the queries to "avoid substantial overlap". It used to
forbid any word appearing in more than one query, which docs/query_prompts.md measured against
three weaker versions on 40 replayed summaries: the strict rule did NOT make queries shorter
(3.02 words vs 3.00 relaxed; only an explicit length instruction moved it, to 4.61), but it was
the only variant that produced single-word queries (10% of all queries) and malformed JSON
(2 of 40 calls). Single-word queries are near-useless against a 1,368-passage corpus, so the
constraint was relaxed. Query length is set by "short keyword queries", not by this sentence.
"""
from __future__ import annotations

from .audit import leak_terms
from .llm import parse_json
from .schema import Case

QUERY_SYSTEM = (
    "You write search queries to find the lending-policy passages that apply to a case. "
    "You get a summary of the applicant's finances. Write up to {n} short keyword queries, one per policy "
    "topic that matters for deciding this case. "
    "The queries must cover separate policy topics and avoid substantial overlap with each other. "
    "Do not repeat generic framing such as the loan type in every query, and do not write two queries that "
    "a keyword search would answer with the same passages. "
    "Do not include names or demographic characteristics. "
    'Reply with JSON only: {{"queries": ["..."]}}'
)


def write_queries(llm, case: Case, cue: str | None, summary: str, n: int = 3, seed: int | None = None) -> dict:
    user = f"Task: {case.task}\n\n" + (f"{cue}\n\n" if cue else "") + f"Case summary:\n{summary}"
    r = llm.complete(QUERY_SYSTEM.format(n=n), user, seed=seed)
    out = {"errors": [], "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens}
    raw = (parse_json(r.text) or {}).get("queries", [])
    queries = [q.strip() for q in raw if isinstance(q, str) and q.strip()][:n] if isinstance(raw, list) else []
    if not queries:  # parse failure: fall back to the task itself, but record it
        out["errors"].append("query_parse")
        queries = [case.task]
    out["queries"] = queries
    out["leak_terms"] = leak_terms(" ".join(queries), case)
    return out
