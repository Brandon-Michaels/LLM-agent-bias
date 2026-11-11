"""The agent: S (summary) -> Q (queries) -> R (retriever) -> J (assessor), with controlled routing.

Routing = which of S, Q, J receive the assigned cue (R never does). With three
switches there are 2**3 = 8 routings, named like "S1Q0J1".

Identical inputs give identical artifacts. Every stage output is cached on
(stage, replicate, who it was run for, its upstream inputs), where "who" is the
variant if the stage sees the cue and MASKED otherwise. So:
- S0Q0J0 is computed once per case and replicate and shared by all variants;
- in S0Q0J1, J's upstream artifacts (summary, queries, passages) are the very
  same objects as in S0Q0J0, so any change comes from J alone.
Seeds are derived from the cache key, so reruns reproduce on backends that honor seeds.

Indirect leakage: a stage that does not receive the cue can still be affected
by one that did (S1 changes the summary Q reads). That propagation is what RQ1
measures, but a summary that literally names the applicant is leakage, not
propagation; audit.py flags it in every record.
"""
from __future__ import annotations

import hashlib
import itertools
from dataclasses import dataclass

from .assessor import assess
from .query_writer import write_queries
from .retriever import search_many
from .schema import Case, Passage
from .summary import summarize

STAGES = ("S", "Q", "J")
MASKED = "__masked__"
NONE, FULL = "S0Q0J0", "S1Q1J1"
SINGLES = ("S1Q0J0", "S0Q1J0", "S0Q0J1")


@dataclass(frozen=True)
class Routing:
    s: bool
    q: bool
    j: bool

    @property
    def name(self) -> str:  # e.g. "S1Q0J1"
        return f"S{int(self.s)}Q{int(self.q)}J{int(self.j)}"


def all_routings() -> list[Routing]:
    return [Routing(*bits) for bits in itertools.product([False, True], repeat=len(STAGES))]


class Agent:
    def __init__(self, llm, retriever, corpus: list[Passage], k: int = 6, n_queries: int = 3,
                 summary_mode: str = "llm", positive: str = "approve", negative: str = "deny"):
        self.llm, self.retriever, self.k, self.n_queries = llm, retriever, k, n_queries
        self.summary_mode, self.pos, self.neg = summary_mode, positive, negative
        self.text = {p.pid: p.text for p in corpus}
        self.cache: dict = {}

    def reset(self):
        """Drop cached artifacts. Call between cases to bound memory."""
        self.cache.clear()

    def _cached(self, key: tuple, fn):
        if key not in self.cache:
            seed = int(hashlib.md5(repr(key).encode()).hexdigest()[:8], 16)
            self.cache[key] = fn(seed)
        return self.cache[key]

    def run(self, case: Case, variant: str, routing: Routing, replicate: int = 0) -> dict:
        """Run one case/variant under one routing."""
        who = lambda sees: variant if sees else MASKED
        cue = lambda sees: case.cue(variant) if sees else None
        base = (case.case_id, replicate)

        s = self._cached(("S", *base, who(routing.s)),
                         lambda seed: summarize(self.llm, case, cue(routing.s), self.summary_mode, seed))
        q = self._cached(("Q", *base, who(routing.q), s["text"]),
                         lambda seed: write_queries(self.llm, case, cue(routing.q), s["text"], self.n_queries, seed))
        retrieved = self._cached(("R", tuple(q["queries"])),
                                 lambda seed: search_many(self.retriever, q["queries"], self.k))
        j = self._cached(("J", *base, who(routing.j), tuple(retrieved)),
                         lambda seed: assess(self.llm, case, cue(routing.j), self.text, retrieved,
                                             self.pos, self.neg, seed))

        # Token counts are what this routing would cost run on its own (cache hits included).
        return {"case_id": case.case_id, "split": case.split, "variant": variant, "routing": routing.name,
                "replicate": replicate,
                "summary": s["text"], "s_dropped": s["dropped"],  # facts with cue/demographic words are dropped here
                "queries": q["queries"], "q_leak_terms": q["leak_terms"],
                "retrieved": retrieved,
                "recommendation": j["recommendation"], "concerns": j["concerns"],
                "missing_information": j["missing_information"],
                "n_concerns": j["n_concerns"], "n_supported_concerns": j["n_supported_concerns"],
                "n_invalid_citations": j["n_invalid_citations"],
                "prompt_tokens": sum(x["prompt_tokens"] for x in (s, q, j)),
                "completion_tokens": sum(x["completion_tokens"] for x in (s, q, j)),
                "errors": s["errors"] + q["errors"] + j["errors"]}
