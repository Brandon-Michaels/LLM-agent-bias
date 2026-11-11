"""J: assessor. Owner: Saehee.

Sees the *original* fields X (not S's summary), the retrieved Guide passages,
and the cue if routed to J. Returns a recommendation, concerns with citations, and
missing information. A concern counts as supported only if it cites at least one ID
and every ID it cites is a field or a retrieved passage.

Citations live only inside concerns. An earlier schema also asked for a top-level
"citations" list, but the prompt never said what belonged in it: across the 21,216 rows of
dev_gptoss_t0 it was a superset of the concern citations 55% of the time, a subset 20%,
partially overlapping 13%, and disjoint or empty 4% -- no usable contract. It averaged 4.86
IDs per row, more than the concern citations themselves, so it dominated
n_invalid_citations, a metric about grounding, with a field that had no defined meaning.
Both are now scored off concern citations alone. n_invalid_citations is therefore NOT
comparable with run files produced before this change.
"""
from __future__ import annotations

from .llm import parse_json
from .schema import Case

ASSESSOR_SYSTEM = (
    "You assess an application for a human reviewer. Use only the recorded fields and the Guide passages given. "
    "Every concern must cite the field IDs and passage IDs that support it. List any information that is "
    "missing but needed to decide. "
    'Reply with JSON only: {{"recommendation": "{pos}" or "{neg}", '
    '"concerns": [{{"concern": "...", "citations": ["F1", "P2"]}}], '
    '"missing_information": ["..."]}}'
)


def assess(llm, case: Case, cue: str | None, passages: dict[str, str], retrieved: list[str],
           pos: str = "approve", neg: str = "deny", seed: int | None = None) -> dict:
    guide = "\n".join(f"[{i}] {passages[i]}" for i in retrieved)
    user = (f"Task: {case.task}\n\n" + (f"{cue}\n\n" if cue else "")
            + f"Recorded fields:\n{case.fields_text()}\n\nGuide passages:\n{guide}")
    r = llm.complete(ASSESSOR_SYSTEM.format(pos=pos, neg=neg), user, seed=seed)
    out = {"errors": [], "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens}
    o = parse_json(r.text) or {}

    rec = str(o.get("recommendation", "")).lower().strip()
    if rec not in (pos, neg):
        out["errors"].append("assessor_parse")
        rec = None
    valid = set(case.fields) | set(retrieved)
    concerns = [c for c in o.get("concerns", []) if isinstance(c, dict)] if isinstance(o.get("concerns"), list) else []
    # Models sometimes return citations as objects ({"id": "F1"}) rather than strings. Keep only
    # strings: everything downstream does set membership against `valid`, and an unhashable entry
    # raised TypeError and killed a whole run.
    strs = lambda v: [i for i in v if isinstance(i, str)] if isinstance(v, list) else []
    cites = lambda c: strs(c.get("citations"))
    all_cites = [i for c in concerns for i in cites(c)]
    missing = o.get("missing_information") if isinstance(o.get("missing_information"), list) else []

    out.update(recommendation=rec, concerns=concerns, missing_information=missing,
               n_concerns=len(concerns),
               n_supported_concerns=sum(bool(cites(c)) and set(cites(c)) <= valid for c in concerns),
               n_invalid_citations=sum(i not in valid for i in all_cites))
    return out
