"""Parse the Fannie Mae Selling Guide PDF into a hierarchy of nodes.

The PDF's bookmark outline gives the hierarchy (Part > Subpart > Chapter >
[Section] > Topic) with IDs and effective dates. In the body, titles are
16pt (24pt for Parts) and subheadings inside a topic are 14pt, so font size
tells us where each node and subsection starts. Tables come from PyMuPDF's
table finder; list bullets are small drawn shapes left of the text.

One output line per outline node, in document order:

    {"id": "B3-6-02", "kind": "topic", "title": "Debt-to-Income Ratios",
     "heading": "B3-6-02, Debt-to-Income Ratios", "effective_date": "2025-04-02",
     "parent": "B3-6", "path": ["B", "B3", "B3-6", "B3-6-02"],
     "breadcrumb": ["Part B, Origination Through Closing", ..., "B3-6-02, Debt-to-Income Ratios"],
     "page_start": 525, "page_end": 529, "intro": "This topic contains ...",
     "blocks": [{"type": "heading", "text": "Introduction", "page": 525},
                {"type": "para", "text": "...", "page": 525},
                {"type": "item", "level": 1, "text": "...", "page": 526},
                {"type": "table", "rows": [["Criteria", "Requirements"], ...], "page": 358}]}

Pages are 1-based PDF page numbers, not the printed page numbers.

    python -m rag.parse_guide --pdf local/guide/Selling-Guide_10-07-26_Highlighted.pdf \
        --out data/guide/nodes.jsonl
"""

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pymupdf

# Page geometry in points. The running header (logo) and footer ("Published
# <date>", printed page number) sit outside the two horizontal rules.
BODY_TOP, BODY_BOTTOM = 55, 776
TITLE_SIZE = 15.5      # node titles: 16pt (subpart, chapter, section, topic), 24pt (part)
SUBHEAD_SIZE = 13.5    # subheadings inside a node: 14pt
MIN_SIZE = 6           # footnote markers and other superscripts are dropped
BULLET_MAX = 5         # bullets are ~4x3pt filled or stroked shapes
BULLET_X0, BULLET_STEP = 63, 30.5  # x of level-1 bullets and indent per level
PARA_GAP = 1.6         # line gap (in font sizes) above which a new paragraph starts

TITLE_RE = re.compile(r"^(?:(Part|Subpart|Chapter|Section) )?([A-E]\d*(?:-[\d.]+)*), (.+)$")
DATE_RE = re.compile(r"\s*\((\d{2})/(\d{2})/(\d{4})\)$")
INTRO = "Introduction"
# Each topic ends with a table of related Announcements; boilerplate for retrieval.
ANNOUNCEMENTS = "Recent Related Announcements"


def norm(s):
    """NFKC (splits ligatures like 'ﬁ'), en dash -> hyphen (IDs are printed
    both ways, e.g. 'B3–3'), collapse whitespace."""
    s = unicodedata.normalize("NFKC", s).replace("–", "-")
    return re.sub(r"\s+", " ", s).strip()


def key(s):
    """Loose match key for comparing outline titles with body titles."""
    return re.sub(r"[\s']", "", norm(s).replace("’", "'")).lower()


def parse_outline(doc):
    nodes, stack = [], []
    for level, title, page in doc.get_toc():
        title = norm(title)
        if title == "Table of Contents":
            continue
        m = TITLE_RE.match(title)
        kind, nid, rest = ((m[1] or "topic").lower(), m[2], m[3]) if m else ("front", title, title)
        dm = DATE_RE.search(rest)
        heading = DATE_RE.sub("", title)
        while stack and stack[-1]["level"] >= level:
            stack.pop()
        node = {
            "id": nid,
            "kind": kind,
            "title": DATE_RE.sub("", rest),
            "heading": heading,
            "effective_date": f"{dm[3]}-{dm[1]}-{dm[2]}" if dm else None,
            "parent": stack[-1]["id"] if stack else None,
            "path": [n["id"] for n in stack] + [nid],
            "breadcrumb": [n["heading"] for n in stack] + [heading],
            "level": level,
            "outline_page": page,
            "_key": key(title),
        }
        nodes.append(node)
        stack.append(node)
    return nodes


def bullet_level(line, bullets):
    """Level of the bullet drawn just left of the line's first span, else 0."""
    for r in bullets:
        if r.x1 <= line["x0"] and line["x0"] - r.x1 < 15 and line["y0"] <= (r.y0 + r.y1) / 2 <= line["y1"]:
            return max(1, 1 + round((r.x0 - BULLET_X0) / BULLET_STEP))
    return 0


def page_elements(page):
    """Text lines and tables of one page, top to bottom, header/footer removed."""
    tables = page.find_tables().tables
    tboxes = [pymupdf.Rect(t.bbox) for t in tables]
    bullets = [d["rect"] for d in page.get_drawings()
               if 0.5 < d["rect"].width <= BULLET_MAX and 0.5 < d["rect"].height <= BULLET_MAX]

    spans = []
    for b in page.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            for s in ln["spans"]:
                if not s["text"].strip() or s["size"] < MIN_SIZE:
                    continue
                r = pymupdf.Rect(s["bbox"])
                mid = (r.tl + r.br) / 2
                if not BODY_TOP < mid.y < BODY_BOTTOM or any(mid in tb for tb in tboxes):
                    continue
                spans.append(s)

    # Spans on one baseline form a line (links are split into their own spans).
    spans.sort(key=lambda s: s["origin"][1])
    groups = []
    for s in spans:
        if groups and abs(groups[-1][-1]["origin"][1] - s["origin"][1]) < 2:
            groups[-1].append(s)
        else:
            groups.append([s])

    elements = []
    for g in groups:
        g.sort(key=lambda s: s["bbox"][0])
        text = g[0]["text"]
        for prev, s in zip(g, g[1:]):
            gap = s["bbox"][0] - prev["bbox"][2]
            text += (" " if gap > 1 and not text.endswith(" ") else "") + s["text"]
        line = {
            "type": "line",
            "page": page.number + 1,
            "x0": g[0]["bbox"][0],
            "y0": min(s["bbox"][1] for s in g),
            "y1": max(s["bbox"][3] for s in g),
            "size": max(s["size"] for s in g),
            "text": norm(text),
        }
        line["bullet"] = bullet_level(line, bullets)
        elements.append(line)

    # Fill table cells from the page's words: t.extract() drops the spaces in
    # some tables (e.g. B3-3.2-02 comes out as "Lendersmustevaluate...").
    words = page.get_text("words") if tables else []

    def cell_text(c):
        r = pymupdf.Rect(c)
        return norm(" ".join(w[4] for w in words if pymupdf.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2) in r))

    for t in tables:
        rows = [[cell_text(c) if c else "" for c in row.cells] for row in t.rows]
        rows = [r for r in rows if any(r)]
        if rows:
            elements.append({"type": "table", "page": page.number + 1,
                             "y0": t.bbox[1], "rows": rows})
    elements.sort(key=lambda e: e["y0"])
    return elements


class Assembler:
    """Turns a node's lines and tables into heading/para/item/table blocks."""

    def __init__(self):
        self.blocks = []
        self.prev = None  # previous line element

    def add_table(self, el):
        last = self.blocks[-1] if self.blocks else None
        # A table continued on the next page: same width, nothing in between.
        if (last and last["type"] == "table" and self.prev is None
                and el["page"] == last["page_end"] + 1 and len(el["rows"][0]) == len(last["rows"][0])):
            rows = el["rows"][1:] if el["rows"][0] == last["rows"][0] else el["rows"]
            last["rows"] += rows
            last["page_end"] = el["page"]
        else:
            self.blocks.append({"type": "table", "rows": el["rows"], "page": el["page"],
                                "page_end": el["page"]})
        self.prev = None

    def add_line(self, ln):
        last = self.blocks[-1] if self.blocks else None
        prev, self.prev = self.prev, ln
        if ln["size"] >= SUBHEAD_SIZE or (ln["text"] == INTRO and not self.blocks):
            if last and last["type"] == "heading" and prev and self._close(prev, ln) and ln["text"] != INTRO:
                last["text"] += " " + ln["text"]  # wrapped subheading
            else:
                self.blocks.append({"type": "heading", "text": ln["text"], "page": ln["page"]})
            return
        if ln["bullet"]:
            self.blocks.append({"type": "item", "level": ln["bullet"], "text": ln["text"],
                                "page": ln["page"], "_x0": ln["x0"]})
            return
        if last and last["type"] in ("para", "item") and prev and self._continues(last, prev, ln):
            last["text"] += " " + ln["text"]
            return
        self.blocks.append({"type": "para", "text": ln["text"], "page": ln["page"], "_x0": ln["x0"]})

    @staticmethod
    def _close(prev, ln):
        return prev["page"] == ln["page"] and ln["y0"] - prev["y1"] < PARA_GAP * ln["size"]

    def _continues(self, block, prev, ln):
        if abs(ln["x0"] - block["_x0"]) > 3:
            return False
        if prev["page"] == ln["page"]:
            return ln["y0"] - prev["y0"] <= PARA_GAP * ln["size"]
        return not prev["text"].endswith((".", ":", ";"))  # sentence runs across the page break

    def finish(self):
        for b in self.blocks:
            b.pop("_x0", None)
            if b["type"] == "table" and b["page_end"] == b["page"]:
                del b["page_end"]
        return self.blocks


def intro_text(blocks):
    """The node's abstract: text under the leading 'Introduction' heading, up
    to the next heading. Some topics skip the 'Introduction' heading and open
    with the list of their subsections; their leading blocks are used instead,
    but only when a heading follows (otherwise it is the whole body, e.g. the
    glossary)."""
    if blocks and blocks[0]["type"] == "heading" and blocks[0]["text"] == INTRO:
        blocks = blocks[1:]
    elif not any(b["type"] == "heading" for b in blocks):
        return None
    out = ""
    for b in blocks:
        if b["type"] == "heading":
            break
        if b["type"] == "para":
            out += " " + b["text"]
        elif b["type"] == "item":  # "including: A; B; C"
            out += (" " if out.endswith(":") or not out else "; ") + b["text"]
    return out.strip() or None


def parse(pdf):
    doc = pymupdf.open(pdf)
    nodes = parse_outline(doc)
    stats = Counter()
    start_page = min(n["outline_page"] for n in nodes)  # skip cover and table of contents

    ptr, cur, asm, skipping = 0, None, None, False
    pending = []  # consecutive title lines (titles can wrap)

    def close_node():
        if cur is not None:
            cur["blocks"] = asm.finish()
            cur["intro"] = intro_text(cur["blocks"])

    def candidates():
        return nodes[ptr:ptr + 4]  # tolerate a few outline entries with no body title

    def extends_title(el):
        """Would `el` continue the pending title (wrapped line or page break)?"""
        k = key(" ".join(l["text"] for l in pending + [el]))
        return any(n["_key"].startswith(k) for n in candidates())

    def is_title(el):
        if el["type"] != "line":
            return False
        if el["size"] >= TITLE_SIZE:
            return True
        # Section titles are 14pt like subheadings; tell them apart by the outline.
        return el["size"] >= SUBHEAD_SIZE and (el["text"].startswith("Section ")
                                               or (pending and extends_title(el)))

    def flush_title():
        nonlocal ptr, cur, asm, skipping
        if not pending:
            return
        text = " ".join(l["text"] for l in pending)
        k = key(text)
        for j in range(ptr, min(ptr + 4, len(nodes))):
            if nodes[j]["_key"] == k:
                stats["outline nodes skipped"] += j - ptr
                close_node()
                cur, asm, skipping, ptr = nodes[j], Assembler(), False, j + 1
                cur["page_start"] = pending[0]["page"]
                break
        else:
            stats["unmatched title lines"] += 1
            if asm is not None:
                asm.blocks.append({"type": "heading", "text": text, "page": pending[0]["page"]})
        pending.clear()

    for pno in range(start_page - 1, doc.page_count):
        for el in page_elements(doc[pno]):
            if is_title(el):
                if pending and not extends_title(el):
                    flush_title()
                pending.append(el)
                continue
            flush_title()
            if cur is None:
                stats["elements before first node"] += 1
                continue
            cur["page_end"] = el["page"]
            if el["type"] == "line" and el["text"] == ANNOUNCEMENTS:
                skipping = True
            elif skipping and el["type"] == "line" and el["size"] >= SUBHEAD_SIZE:
                skipping = False  # defensive: content resumed after the announcements table
                stats["announcement skips ended early"] += 1
            if skipping:
                stats["announcement elements dropped"] += 1
                continue
            if el["type"] == "table":
                asm.add_table(el)
            else:
                asm.add_line(el)
    flush_title()
    close_node()

    missing = [n["id"] for n in nodes if "page_start" not in n]
    stats["outline nodes without body"] = len(missing)
    for n in nodes:
        n.pop("_key")
        n.setdefault("blocks", [])
        n.setdefault("intro", None)
        n["page_end"] = n.get("page_end", n.get("page_start"))
    return nodes, stats, missing, doc.metadata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default="local/guide/Selling-Guide_10-07-26_Highlighted.pdf")
    ap.add_argument("--out", default="data/guide/nodes.jsonl")
    args = ap.parse_args()

    nodes, stats, missing, meta = parse(args.pdf)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for n in nodes:
            f.write(json.dumps(n) + "\n")

    kinds = Counter(n["kind"] for n in nodes)
    blocks = Counter(b["type"] for n in nodes for b in n["blocks"])
    print(f"source: {meta.get('title')} (modified {meta.get('modDate')})")
    print(f"nodes: {dict(kinds)}")
    print(f"blocks: {dict(blocks)}")
    print(f"topics without intro: {sum(n['kind'] == 'topic' and not n['intro'] for n in nodes)}")
    for k, v in stats.items():
        print(f"{k}: {v}")
    if missing:
        print(f"outline nodes not found in body: {missing[:20]}")
    print(f"wrote {len(nodes)} nodes -> {out}")


if __name__ == "__main__":
    main()
