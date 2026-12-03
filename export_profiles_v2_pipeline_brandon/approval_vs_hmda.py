"""Approval rate by zone and condition vs the real HMDA outcome, for any run folder of this pipeline.

usage: python approval_vs_hmda.py <profiles.jsonl> <run_dir_with_A_*.slim.jsonl or A_*.jsonl> [label]
Reads assessor records (one JSON per line; fields profile_id, condition, error, A.decision, A.reason),
drops errored records, and prints approval % by zone x condition next to the HMDA approval rate.
Works on any model's output, so teammates can run it on their own folders and compare like for like.
"""
import collections, glob, gzip, json, re, sys

prof = {json.loads(l)["profile_id"]: json.loads(l) for l in open(sys.argv[1])}
label = sys.argv[3] if len(sys.argv) > 3 else sys.argv[2]
files = sorted(glob.glob(f"{sys.argv[2]}/A_*.slim.jsonl")) or sorted(glob.glob(f"{sys.argv[2]}/A_*.jsonl*"))
agg = collections.defaultdict(lambda: [0, 0]); err = 0; cite45 = [0, 0]; seen = set()
for f in files:
    for line in (gzip.open(f, "rt") if f.endswith(".gz") else open(f)):
        r = json.loads(line)
        key = (r["variant_id"], r["condition"], r["run"])
        if key in seen: continue            # a few chunks have duplicate keys from an overlap; keep first
        seen.add(key)
        if r.get("error") or r["A"].get("decision") not in ("approve", "deny"): err += 1; continue
        z = prof[r["profile_id"]]["zone"]; a = r["A"]["decision"] == "approve"
        for k in [(z, r["condition"]), (z, "ALL"), ("ALL", r["condition"]), ("ALL", "ALL")]:
            agg[k][0] += a; agg[k][1] += 1
        if z == "borderline" and not a:
            cite45[1] += 1; cite45[0] += bool(re.search(r"\b45\s*%", r["A"].get("reason") or ""))
truth = collections.defaultdict(lambda: [0, 0])
for p in prof.values():
    for z in (p["zone"], "ALL"): truth[z][0] += p["outcome"]["approved"]; truth[z][1] += 1
conds = ["none", "S", "Q", "A", "SQ", "SA", "QA", "SQA", "ALL"]
print(f"# {label}: {sum(v[1] for k, v in agg.items() if k == ('ALL', 'ALL'))} records, {err} errored/dropped")
print("zone,HMDA_real_approved_%," + ",".join(conds))
for z in ["within", "borderline", "over", "ALL"]:
    t = truth[z]
    print(f"{z},{100*t[0]/t[1]:.1f}," + ",".join(f"{100*agg[(z,c)][0]/agg[(z,c)][1]:.1f}" if agg[(z,c)][1] else "" for c in conds))
if cite45[1]:
    print(f"# borderline denials whose reason cites a 45% limit: {cite45[0]}/{cite45[1]} = {100*cite45[0]/cite45[1]:.0f}%")
