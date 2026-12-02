"""Descriptive statistics of an assessed run, for the paper's implementation and analysis
sections: errors and their causes, S's column choices, Q's demographic wording, and how often
retrieved passages differ from the no-cue applicant's, by exposure condition. Streams the file.

    python -m analysis.run_stats <run>/A.slim.jsonl > run_stats.md
"""
import json
import sys
from collections import Counter, defaultdict

path = sys.argv[1]
n = Counter()
errors = Counter()
cols = defaultdict(Counter)       # condition -> column -> runs
ncols = defaultdict(list)
demo = Counter()
nocue_chunks = {}                 # (profile, run) -> set of chunk ids in condition none
chunks = defaultdict(list)        # condition -> [(profile, run, set)]
for line in open(path):
    r = json.loads(line)
    c = r["condition"]
    n[c] += 1
    if r["error"]:
        errors[(c, r["error"][:60])] += 1
        continue
    if "A" in c and c != "A":     # count upstream stats once per upstream record: use A-unexposed conditions
        continue
    pre = r["pre"]
    cols[c].update(pre["columns"])
    ncols[c].append(len(pre["columns"]))
    demo[c] += bool(pre["demo_terms"])
    ids = frozenset(pre["chunk_ids"])
    if c == "none" and r["kind"] != "noise":  # the noise copy has another application ID
        nocue_chunks.setdefault((r["profile_id"], r["run"]), ids)
    elif r["kind"] in ("group", "blank"):
        chunks[c].append((r["profile_id"], r["run"], ids))

total = sum(n.values())
print(f"# Run statistics: {path}\n\n{total} assessed records.\n")
print(f"## Errors\n\n{sum(errors.values())} records ({100 * sum(errors.values()) / total:.3f}%)\n")
for (c, e), k in errors.most_common():
    print(f"- {c}: {e} ({k})")
print("\n## Upstream, by pre-retrieval condition (records with A unexposed)\n")
print("| condition | records | S columns (mean) | queries with demographic wording | "
      "passages identical to the no-cue applicant's | Jaccard vs no-cue |")
print("|---|---|---|---|---|---|")
for c in ("none", "S", "Q", "SQ"):
    if not ncols[c]:
        continue
    same, jac = [], []
    for p, run, ids in chunks.get(c, []):
        b = nocue_chunks.get((p, run))
        if b is not None:
            same.append(ids == b)
            jac.append(len(ids & b) / len(ids | b) if ids | b else 1.0)
    k = len(ncols[c])
    print(f"| {c} | {k} | {sum(ncols[c]) / k:.2f} | {100 * demo[c] / k:.1f}% | "
          + (f"{100 * sum(same) / len(same):.1f}% | {sum(jac) / len(jac):.3f} |" if same else "- | - |"))
print("\n## S's column choices (share of runs), condition none\n")
k = len(ncols["none"])
print(", ".join(f"{col} {100 * m / k:.0f}%" for col, m in cols["none"].most_common()))
