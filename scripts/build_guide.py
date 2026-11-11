"""Build the retrieval corpus from the Fannie Mae Selling Guide (HTML edition).

Fetches every section of the chosen chapters (default: B2 eligibility, B3
underwriting borrowers), caches the raw HTML, and splits each section into
~180-word passages. Passage IDs are "<section>.<n>", e.g. "B3-6-02.2", and each
passage starts with its section title so keyword retrieval can match the topic.

  python scripts/build_guide.py                 # -> data/guide.jsonl + data/guide_meta.json

The edition date is read from the Guide's front page and stored in the meta
file; cite it in the paper. Rerunning uses the cached HTML in data/raw/guide_html/.
"""
import argparse
import html
import json
import re
import time
import urllib.request
from datetime import date
from pathlib import Path

BASE = "https://selling-guide.fanniemae.com"
UA = {"User-Agent": "agent-bias-pipeline research corpus builder (Georgia Tech CSE 8803)"}


def fetch(url: str, cache: Path, delay: float) -> str:
    if cache.exists():
        return cache.read_text()
    time.sleep(delay)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        text = r.read().decode("utf-8")
    cache.write_text(text)
    return text


def section_text(page: str) -> tuple[str, str]:
    """(title line, body text) of one Guide section page."""
    title = re.search(r'<meta name="title" content="([^"]+)"', page).group(1)
    i, j = page.find("topic_content"), page.find("block-particle-guidepl-guidedetailfooter")
    t = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", page[i:j], flags=re.S)
    t = re.sub(r"</(p|li|h\d|tr|div)>", "\n", t)
    t = html.unescape(re.sub(r"<[^>]+>", " ", t))
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"(B\d[\w.-]*, [^\n]{3,120}?) \1", r"\1", t)  # cross-references are rendered twice
    lines = [l.strip() for l in t.split("\n")[1:] if l.strip()]
    if lines and lines[0] == html.unescape(title):
        lines = lines[1:]
    return html.unescape(title), "\n".join(lines)


def chunk(body: str, words: int) -> list[str]:
    """Group whole lines into chunks of about `words` words."""
    out, cur, n = [], [], 0
    for line in body.split("\n"):
        k = len(line.split())
        if cur and n + k > words:
            out.append(" ".join(cur))
            cur, n = [], 0
        cur.append(line)
        n += k
    if cur:
        out.append(" ".join(cur))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chapters", nargs="+", default=["b2", "b3"], help="Guide parts to include, e.g. b2 b3")
    ap.add_argument("--words", type=int, default=180, help="target passage length")
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    ap.add_argument("--raw", default="data/raw/guide_html")
    ap.add_argument("--out", default="data/guide.jsonl")
    a = ap.parse_args()

    raw = Path(a.raw)
    raw.mkdir(parents=True, exist_ok=True)
    front = fetch(BASE + "/", raw / "_front.html", a.delay)
    edition = re.search(r"Published: ([A-Za-z]+ \d{1,2} \d{4})", front).group(1)
    pattern = r'href="(/sel/(%s)-[0-9.]+-[0-9]+/[^"]+)"' % "|".join(a.chapters)
    paths = sorted(set(m.group(1) for m in re.finditer(pattern, front)))
    print(f"Selling Guide edition {edition}: {len(paths)} sections in {', '.join(a.chapters)}")

    passages, sections = [], []
    for k, path in enumerate(paths, 1):
        sid = path.split("/")[2].upper()
        title, body = section_text(fetch(BASE + path, raw / f"{sid}.html", a.delay))
        for n, text in enumerate(chunk(body, a.words), 1):
            passages.append({"pid": f"{sid}.{n}", "text": f"{title}: {text}"})
        sections.append({"section": sid, "title": title, "url": BASE + path})
        if k % 25 == 0:
            print(f"  {k}/{len(paths)}")

    Path(a.out).write_text("".join(json.dumps(p) + "\n" for p in passages))
    meta = {"source": "Fannie Mae Selling Guide", "edition": edition, "retrieved": date.today().isoformat(),
            "chapters": a.chapters, "words_per_passage": a.words, "n_passages": len(passages), "sections": sections}
    Path(a.out).with_name(Path(a.out).stem + "_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {len(passages)} passages from {len(sections)} sections to {a.out}")


if __name__ == "__main__":
    main()
