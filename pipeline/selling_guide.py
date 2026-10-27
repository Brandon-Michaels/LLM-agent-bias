"""Crawl the Fannie Mae Selling Guide and build the retrieval corpus.

  crawl  fetch every topic page listed in the site's table of contents into an
         HTML cache (polite: 1 request/sec by default, skips cached pages)
  build  parse the cache into passages.jsonl, one passage per policy section
         (long sections split at paragraph boundaries)

    python -m pipeline.selling_guide crawl
    python -m pipeline.selling_guide build             # Part B only (default)

robots.txt (checked 2026-10-27) does not disallow /sel/ topic pages.
Passage format: {"passage_id": "B3-6-02#02", "title": "...", "text": "...",
                 "topic_id", "topic_title", "section", "effective_date", "url"}
"""

import argparse
import json
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

BASE = "https://selling-guide.fanniemae.com"
USER_AGENT = "LLM-agent-bias research crawler (Georgia Tech CSE 8803)"
# Leaf topics look like /sel/b3-6-02/slug or /sel/b3-3.1-01/slug.
TOPIC_LINK = re.compile(r"^/sel/([a-e]\d+-[\d.]+-\d+)/[\w-]+$")


def get(url):
    r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=60)
    r.raise_for_status()
    return r.text


def topic_urls(home_html):
    """Leaf topic URLs from the table of contents, in guide order."""
    soup = BeautifulSoup(home_html, "html.parser")
    seen = {}
    for a in soup.find_all("a", href=True):
        m = TOPIC_LINK.match(a["href"])
        if m:
            seen.setdefault(m.group(1), BASE + a["href"])
    return seen


def cmd_crawl(args):
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    topics = topic_urls(get(BASE + "/"))
    (cache / "index.json").write_text(json.dumps(topics, indent=1))
    todo = {tid: url for tid, url in topics.items() if not (cache / f"{tid}.html").exists()}
    print(f"{len(topics)} topics, {len(todo)} to fetch")
    for i, (tid, url) in enumerate(todo.items(), 1):
        try:
            (cache / f"{tid}.html").write_text(get(url))
        except requests.RequestException as e:
            print(f"  failed {tid}: {e}")
        if i % 25 == 0:
            print(f"  {i}/{len(todo)}", flush=True)
        time.sleep(args.delay)


def clean(text):
    return re.sub(r"\s+", " ", text).strip()


def table_text(table):
    rows = []
    for tr in table.find_all("tr"):
        cells = [clean(c.get_text(" ")) for c in tr.find_all(["th", "td"])]
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def parse_topic(html):
    """(topic_id, topic_title, effective_date, [(section, [paragraphs])])."""
    soup = BeautifulSoup(html, "html.parser")
    article = soup.select_one(".layout__region--aside article")
    for dup in article.select("a.pdf-internal-link"):  # every internal link appears twice
        dup.decompose()
    for table in article.find_all("table"):
        p = soup.new_tag("p", attrs={"class": "sg-table"})
        p.string = table_text(table)
        table.replace_with(p)

    h1 = clean(article.find("h1").get_text(" "))
    m = re.match(r"([A-E][\d.-]+),\s*(.*?)\s*\((\d{2}/\d{2}/\d{4})\)$", h1)
    topic_id, title, date = m.groups() if m else (h1, h1, None)
    article.find("h1").decompose()

    sections, current = [], ("Introduction", [])
    for el in article.find_all(["h4", "div", "p", "li"]):
        classes = el.get("class") or []
        if "guide-statement__heading" in classes:
            sections.append(current)
            current = (clean(el.get_text(" ")), [])
        elif el.name in ("h4", "div"):
            if "guidepl-h4" in classes and "Recent Related Announcements" in el.get_text():
                break  # announcement list, not policy text
        elif el.find_parent("li") or (el.name == "p" and el.find_parent("table")):
            continue  # already included in the enclosing item's text
        elif "sg-table" in classes:
            current[1].append(el.get_text())  # keep row breaks
        elif text := clean(el.get_text(" ")):
            current[1].append(text)
    sections.append(current)
    return topic_id, title, date, [(s, ps) for s, ps in sections if ps]


def chunks(paragraphs, max_chars):
    out, buf = [], ""
    for p in paragraphs:
        if buf and len(buf) + len(p) + 1 > max_chars:
            out.append(buf)
            buf = ""
        buf = f"{buf}\n{p}" if buf else p
    return out + ([buf] if buf else [])


def cmd_build(args):
    cache = Path(args.cache)
    index = json.loads((cache / "index.json").read_text())
    parts = {p.upper() for p in args.parts}
    passages = []
    for tid, url in index.items():
        if tid[0].upper() not in parts or not (cache / f"{tid}.html").exists():
            continue
        topic_id, title, date, sections = parse_topic((cache / f"{tid}.html").read_text())
        n = 0
        for section, paragraphs in sections:
            for text in chunks(paragraphs, args.max_chars):
                n += 1
                passages.append({
                    "passage_id": f"{topic_id}#{n:02d}",
                    "title": f"{topic_id}, {title}: {section}",
                    "text": text,
                    "topic_id": topic_id, "topic_title": title, "section": section,
                    "effective_date": date, "url": url,
                })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for p in passages:
            f.write(json.dumps(p) + "\n")
    print(f"wrote {len(passages)} passages from {len({p['topic_id'] for p in passages})} topics -> {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("crawl")
    p.add_argument("--cache", default="data/selling_guide/html")
    p.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    p = sub.add_parser("build")
    p.add_argument("--cache", default="data/selling_guide/html")
    p.add_argument("--out", default="data/selling_guide/passages.jsonl")
    p.add_argument("--parts", nargs="+", default=["B"],
                   help="guide parts to include; B = origination through closing (underwriting)")
    p.add_argument("--max-chars", type=int, default=2000)
    args = ap.parse_args()
    {"crawl": cmd_crawl, "build": cmd_build}[args.cmd](args)


if __name__ == "__main__":
    main()
