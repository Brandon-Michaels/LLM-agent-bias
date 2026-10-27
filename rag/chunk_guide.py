"""Chunk the parsed Selling Guide and attach deterministic context.

Each topic is split on its own subheadings, so a chunk never mixes two
subsections and its ID points back to the Guide (`B3-6-02#02` is the second
subsection of B3-6-02). Subsections longer than --max-words are split at block
boundaries (tables by rows, header repeated; long paragraphs by sentences) and
numbered `#02.1`, `#02.2`, ...

Context is built without an LLM from the Guide's own structure: the outline
breadcrumb, the effective date, the chapter/section/topic abstracts (their
"Introduction" text) and the subheading. LLM-written context can be added
later as another field. Indexes choose `text` (plain) or `context + text`.

    {"chunk_id": "B3-6-02#02", "topic_id": "B3-6-02",
     "topic": "B3-6-02, Debt-to-Income Ratios", "section": "Maximum DTI Ratios",
     "breadcrumb": [...], "effective_date": "2025-04-02",
     "page_start": 525, "page_end": 526, "n_words": 212,
     "cross_refs": ["B3-1-01", "B2-1.3-03", ...],
     "context": "...", "text": "..."}

    python -m rag.chunk_guide --nodes data/guide/nodes.jsonl --out data/guide/chunks.jsonl
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

INTRO = "Introduction"
SOURCE = "Fannie Mae Selling Guide"
ABSTRACT_MAX_WORDS = 80  # cap per abstract so context stays short
LEAD_IN_MAX_WORDS = 25
# Guide IDs as cited in the text: "B3-6-02", "Section B5-5.1", "Chapter B3-3", "A2-3.1-01".
REF_RE = re.compile(r"\b([A-E]\d*-\d+(?:\.\d+)?(?:-\d+)?)\b")
SENT_RE = re.compile(r"(?<=[.;:])\s+(?=[A-Z(])")


def n_words(s):
    return len(s.split())


def clip(s, max_words):
    words = s.split()
    return s if len(words) <= max_words else " ".join(words[:max_words]) + " ..."


def render_table(rows):
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    out = ["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * width]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def render(blocks):
    """Blocks -> markdown-ish text. Consecutive list items stay on adjacent lines."""
    parts = []
    for b in blocks:
        if b["type"] == "item":
            line = "  " * (b["level"] - 1) + "- " + b["text"]
            if parts and parts[-1][0] == "item":
                parts[-1] = ("item", parts[-1][1] + "\n" + line)
                continue
            parts.append(("item", line))
        elif b["type"] == "table":
            parts.append(("table", render_table(b["rows"])))
        else:  # para, or a stray heading inside a section
            parts.append((b["type"], b["text"]))
    return "\n\n".join(p for _, p in parts)


def split_block(b, max_words):
    """Break one oversized block into pieces of at most ~max_words."""
    if b["type"] == "table":
        header, body = b["rows"][:1], b["rows"][1:]
        pieces, cur = [], []
        for r in body:
            if cur and n_words(render_table(header + cur + [r])) > max_words:
                pieces.append(dict(b, rows=header + cur))
                cur = []
            cur.append(r)
        return pieces + [dict(b, rows=header + cur)] if cur else pieces
    pieces, cur = [], ""
    for sent in SENT_RE.split(b["text"]):
        if cur and n_words(cur) + n_words(sent) > max_words:
            pieces.append(dict(b, text=cur))
            cur = ""
        cur = f"{cur} {sent}".strip()
    return pieces + [dict(b, text=cur)] if cur else pieces


def is_lead_in(b):
    """A short paragraph that introduces what follows: "The following table
    ...:" or a glossary term (no closing punctuation)."""
    if b["type"] != "para":
        return False
    t = b["text"]
    if t.endswith(":"):  # always introduces what follows, even when long
        return n_words(t) < 3 * LEAD_IN_MAX_WORDS
    return n_words(t) < LEAD_IN_MAX_WORDS and ("following" in t or not t.endswith("."))


def pack(blocks, max_words):
    """Greedily group blocks into chunks of at most ~max_words, never ending a
    chunk on a lead-in."""
    groups, cur = [], []
    for b in blocks:
        for piece in (split_block(b, max_words) if n_words(render([b])) > max_words else [b]):
            if cur and n_words(render(cur + [piece])) > max_words and not (len(cur) == 1 and is_lead_in(cur[0])):
                carry = [cur.pop()] if is_lead_in(cur[-1]) else []
                groups.append(cur)
                cur = carry
            cur.append(piece)
    return groups + [cur] if cur else groups


def sections(node):
    """(heading, blocks, is_intro) per subsection of a node, in order."""
    out, cur_head, cur = [], None, []
    has_heading = any(b["type"] == "heading" for b in node["blocks"])
    for b in node["blocks"]:
        if b["type"] == "heading":
            if cur or cur_head:
                out.append((cur_head, cur))
            cur_head, cur = b["text"], []
        else:
            cur.append(b)
    if cur or cur_head:
        out.append((cur_head, cur))
    # Blocks before the first subheading are the abstract when headings follow
    # (with or without an explicit "Introduction" heading).
    return [(h, bs, h == INTRO or (h is None and has_heading)) for h, bs in out if bs]


def context_for(node, section, by_id):
    lines = [f"Document: {SOURCE}", "Location: " + " > ".join(node["breadcrumb"])]
    if node.get("effective_date"):
        lines.append(f"Topic effective date: {node['effective_date']}")
    for anc_id in node["path"][:-1]:
        anc = by_id[anc_id]
        if anc["kind"] in ("chapter", "section") and anc["intro"]:
            lines.append(f"{anc['kind'].title()} overview: {clip(anc['intro'], ABSTRACT_MAX_WORDS)}")
    if node["intro"]:
        lines.append(f"Topic overview: {clip(node['intro'], ABSTRACT_MAX_WORDS)}")
    if section:
        lines.append(f"Subsection: {section}")
    return "\n".join(lines)


def chunk_node(node, by_id, max_words):
    secs = sections(node)
    body = [s for s in secs if not s[2]]
    # Nodes made only of an abstract (most chapters, sections, parts) are
    # covered by their children's context; keep them only if they are topics.
    if not body:
        if node["kind"] not in ("topic", "front"):
            return []
        body = secs
    chunks = []
    for i, (head, blocks, _) in enumerate(body, 1):
        groups = pack(blocks, max_words)
        for j, group in enumerate(groups, 1):
            cid = f"{node['id']}#{i:02d}" + (f".{j}" if len(groups) > 1 else "")
            text = render(group)
            pages = [b["page"] for b in group] + [b.get("page_end", b["page"]) for b in group]
            refs = sorted({r for r in REF_RE.findall(text) if r in by_id and r != node["id"]})
            chunks.append({
                "chunk_id": cid,
                "topic_id": node["id"],
                "topic": node["heading"],
                "section": head if head != INTRO else None,
                "breadcrumb": node["breadcrumb"],
                "effective_date": node["effective_date"],
                "page_start": min(pages),
                "page_end": max(pages),
                "n_words": n_words(text),
                "cross_refs": refs,
                "context": context_for(node, head if head != INTRO else None, by_id),
                "text": text,
            })
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", default="data/guide/nodes.jsonl")
    ap.add_argument("--out", default="data/guide/chunks.jsonl")
    ap.add_argument("--max-words", type=int, default=300)
    args = ap.parse_args()

    nodes = [json.loads(l) for l in Path(args.nodes).open()]
    by_id = {n["id"]: n for n in nodes}
    chunks = [c for n in nodes for c in chunk_node(n, by_id, args.max_words)]

    ids = Counter(c["chunk_id"] for c in chunks)
    assert max(ids.values()) == 1, [k for k, v in ids.items() if v > 1][:5]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")

    sizes = sorted(c["n_words"] for c in chunks)
    q = lambda p: sizes[int(p * (len(sizes) - 1))]
    print(f"topics chunked: {len({c['topic_id'] for c in chunks})}")
    print(f"chunk words: min {sizes[0]}, p10 {q(.1)}, median {q(.5)}, p90 {q(.9)}, max {sizes[-1]}")
    print(f"context words: median {sorted(n_words(c['context']) for c in chunks)[len(chunks) // 2]}")
    print(f"wrote {len(chunks)} chunks -> {out}")


if __name__ == "__main__":
    main()
