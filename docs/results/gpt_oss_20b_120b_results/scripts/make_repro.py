"""Run-to-run reproducibility, from ../data/decisions_gpt-oss.csv.gz and the raw slim records.
Writes ../data/per_run_approval.csv and ../data/reproducibility.json. CPU only."""
import collections, itertools, csv, glob, gzip, json, os, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "..", "data")
REPO = "/storage/ice1/4/8/bmichaels6/cse8803/LLM-agent-bias"
NR = 5   # runs 0-4
CONDS = ["none", "S", "Q", "A", "SQ", "SA", "QA", "SQA"]
runs = collections.defaultdict(lambda: [0, 0]); pa = collections.defaultdict(list)
cell = collections.defaultdict(dict)            # (m, variant, cond) -> run -> decision
nullp = collections.defaultdict(dict)           # (m, pid, cond, run) -> {A,B}
for r in csv.DictReader(gzip.open(f"{D}/decisions_gpt-oss.csv.gz", "rt")):
    if not r["decision"]: continue
    m, c, k = r["model"], r["condition"], int(r["run"]); a = r["decision"] == "approve"
    for cc in (c, "ALL"): runs[(m, cc, k)][0] += a; runs[(m, cc, k)][1] += 1
    cell[(m, r["variant_id"], c)][k] = a
    if r["cue"] in ("null|A", "null|B"): nullp[(m, r["profile_id"], c, k)][r["cue"]] = a
out = {}
with open(f"{D}/per_run_approval.csv", "w", newline="") as fo:
    w = csv.writer(fo); w.writerow(["model", "condition", *[f"run{k}" for k in range(NR)], "mean", "sd_across_runs"])
    for m in ["gpt-oss-20b", "gpt-oss-120b"]:
        for c in CONDS + ["ALL"]:
            v = [100 * runs[(m, c, k)][0] / runs[(m, c, k)][1] for k in range(NR)]
            w.writerow([m, c] + [round(x, 2) for x in v] + [round(st.mean(v), 2), round(st.stdev(v), 2)])
for m in ["gpt-oss-20b", "gpt-oss-120b"]:
    cs = [v for (mm, _, _), v in cell.items() if mm == m and len(v) == NR]
    agree3 = sum(len(set(v.values())) == 1 for v in cs) / len(cs)
    pair = [v[i] == v[j] for v in cs for i, j in itertools.combinations(range(NR), 2)]
    nl = [v["null|A"] == v["null|B"] for (mm, *_), v in nullp.items() if mm == m and len(v) == 2]
    out[m] = {"cells_with_all_runs": len(cs), "all_runs_same_decision_pct": round(100 * agree3, 2),
              "pairwise_run_agreement_pct": round(100 * sum(pair) / len(pair), 2),
              "null_A_vs_B_same_decision_pct (identical input, different seed)": round(100 * sum(nl) / len(nl), 2), "null_pairs": len(nl)}
json.dump(out, open(f"{D}/reproducibility.json", "w"), indent=1); print(json.dumps(out, indent=1))
