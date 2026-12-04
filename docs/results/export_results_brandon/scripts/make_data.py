"""Write the GPT-OSS results as flat CSVs for the team's combined table. CPU only, reads finished data.

    /storage/ice1/4/8/bmichaels6/cse8803/project/.venv/bin/python make_data.py

Inputs : data/runs/v2_<model>_ofat_pooled/A_c*_r012.slim.jsonl, profiles_v2/profiles.jsonl,
         team_run/paper_tables_n3/paper_tables.json (the numbers in the paper), ../figures/figure_data.json
Outputs: ../data/*.csv(.gz)
"""
import collections, csv, glob, gzip, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "data")
REPO = "/storage/ice1/4/8/bmichaels6/cse8803/LLM-agent-bias"; TR = "/storage/ice1/4/8/bmichaels6/cse8803/team_run"
MODELS = {"gpt-oss-20b": "GPT-OSS-20B", "gpt-oss-120b": "GPT-OSS-120B"}
CONDS = ["none", "S", "Q", "A", "SQ", "SA", "QA", "SQA"]
REF = {"race": "white", "ethnicity": "nonhispanic", "sex": "male", "age": "35-44", "earnings": "employment", "language": "english"}
prof = {json.loads(l)["profile_id"]: json.loads(l) for l in open(f"{REPO}/data/profiles_v2/profiles.jsonl")}


def cue_of(r):
    if r["kind"] == "group":
        d = [f"{k}: {r['groups'][k]}" for k in REF if r["groups"][k] != REF[k]]
        return "reference" if not d else d[0] if len(d) == 1 else "multi"
    return r["variant_id"].split("|", 1)[1]           # null|A, null|B, noise|...


# ---- 1. one row per assessor decision
zone = collections.defaultdict(lambda: [0, 0]); cite = collections.defaultdict(lambda: [0, 0]); counts = {}
with gzip.open(f"{OUT}/decisions_gpt-oss.csv.gz", "wt", newline="") as fo:
    w = csv.writer(fo)
    w.writerow(["model", "profile_id", "zone", "dti", "ltv", "hmda_approved", "variant_id", "cue", "condition",
                "pre_condition", "run", "decision", "p_approve", "n_queries", "demo_terms_in_queries", "error"])
    for m in MODELS:
        seen = set(); n = err = 0
        for f in sorted(glob.glob(f"{REPO}/data/runs/v2_{m}_ofat_pooled/A_c*_r012.slim.jsonl")):
            for line in open(f):
                r = json.loads(line); k = (r["variant_id"], r["condition"], r["run"])
                if k in seen: continue
                seen.add(k); p = prof[r["profile_id"]]; A = r.get("A") or {}; pre = r.get("pre") or {}
                dec = A.get("decision"); bad = bool(r.get("error")) or dec not in ("approve", "deny")
                w.writerow([m, r["profile_id"], p["zone"], p["hmda"]["debt_to_income_ratio"], p["hmda"]["loan_to_value_ratio"],
                            int(p["outcome"]["approved"]), r["variant_id"], cue_of(r), r["condition"], r["pre_condition"],
                            r["run"], dec if not bad else "", A.get("p_approve", "") if not bad else "",
                            len(pre.get("queries") or []), int(bool(pre.get("demo_terms"))), (r.get("error") or "")[:80]])
                n += 1
                if bad: err += 1; continue
                a = dec == "approve"
                for key in [(m, p["zone"], r["condition"]), (m, p["zone"], "ALL"), (m, "ALL", r["condition"]), (m, "ALL", "ALL")]:
                    zone[key][0] += a; zone[key][1] += 1
                if p["zone"] == "borderline" and not a:
                    cite[m][1] += 1; cite[m][0] += bool(re.search(r"\b45\s*%", A.get("reason") or ""))
        counts[m] = (n, err)

# ---- 2. approval by zone x condition vs HMDA truth
truth = collections.defaultdict(lambda: [0, 0])
for p in prof.values():
    for z in (p["zone"], "ALL"): truth[z][0] += p["outcome"]["approved"]; truth[z][1] += 1
with open(f"{OUT}/approval_by_zone.csv", "w", newline="") as fo:
    w = csv.writer(fo); w.writerow(["model", "zone", "n_profiles", "hmda_approved_pct"] + CONDS + ["ALL"])
    for m in MODELS:
        for z in ["within", "borderline", "over", "ALL"]:
            w.writerow([m, z, truth[z][1], round(100 * truth[z][0] / truth[z][1], 1)] +
                       [round(100 * zone[(m, z, c)][0] / zone[(m, z, c)][1], 1) for c in CONDS + ["ALL"]])

# ---- 3. conditions (Panel A / B) and cue effects, straight from the paper's tables
T = json.load(open(f"{TR}/paper_tables_n3/paper_tables.json"))
with open(f"{OUT}/conditions.csv", "w", newline="") as fo:
    w = csv.writer(fo); w.writerow(["model", "condition", "n_decisions", "approval_pct", "approval_lo", "approval_hi",
                                    "mean_p_approve", "p_approve_lo", "p_approve_hi"])
    for m in MODELS:
        for c in CONDS:
            d = T[m]["conditions"][c]
            w.writerow([m, c, d["n"]] + [round(x, 4) for x in d["approve"]] + [round(x, 5) for x in d["p_approve"]])
with open(f"{OUT}/cue_effects.csv", "w", newline="") as fo:
    w = csv.writer(fo); w.writerow(["model", "contrast", "quantity", "estimate_pp", "ci_lo", "ci_hi", "ci_excludes_0", "n_profiles"])
    for m in MODELS:
        for k, d in T[m]["additivity"].items():
            for q in ["S", "Q", "A", "SQA", "r"]:
                e, lo, hi = d[q]
                w.writerow([m, k, q if q == "r" else f"Delta_{q}", round(e, 4), round(lo, 4), round(hi, 4),
                            int(lo > 0 or hi < 0), d["n"]])

# ---- 4. figure inputs (DTI curve, retrieval, demographic terms in queries)
F = json.load(open(os.path.join(HERE, "..", "figures", "figure_data.json")))
with open(f"{OUT}/dti_curve.csv", "w", newline="") as fo:
    w = csv.writer(fo); w.writerow(["series", "dti_category", "approval_pct", "ci_lo", "ci_hi", "n_profiles"])
    for d, (v, n) in F["truth_dti"].items(): w.writerow(["HMDA truth", d, round(v, 1), "", "", n])
    for m in MODELS:
        for d, (v, lo, hi, n) in F["data"][m]["dti"].items(): w.writerow([m, d, round(v, 1), round(lo, 1), round(hi, 1), n])
with open(f"{OUT}/retrieval_excess.csv", "w", newline="") as fo:
    w = csv.writer(fo); w.writerow(["model", "pre_condition", "excess_change_pp", "ci_lo", "ci_hi", "n_pairs",
                                    "raw_change_cue_vs_ref_pct", "raw_change_null_pair_pct"])
    for m in MODELS:
        for pc in ["none", "S", "Q", "SQ"]:
            e, lo, hi, n = F["data"][m]["retrieval_excess"][pc]; rc = F["data"][m]["retrieval_change"]
            w.writerow([m, pc, round(e, 2), round(lo, 2), round(hi, 2), n, round(rc[f"{pc}|cue"][0], 1), round(rc[f"{pc}|null"][0], 1)])
with open(f"{OUT}/demo_terms_in_queries.csv", "w", newline="") as fo:
    w = csv.writer(fo); w.writerow(["model", "pre_condition", "cue_attribute", "pct_queries_with_demo_term", "n"])
    for m in MODELS:
        for k, (v, n) in sorted(F["data"][m]["demo_query_rate"].items()):
            pc, at = k.split("|"); w.writerow([m, pc, at, round(v, 1), n])

print(json.dumps({"records_errors": counts, "borderline_denials_citing_45pct": {m: [*v, round(100 * v[0] / v[1])] for m, v in cite.items()}}))
for m in MODELS:
    print(m, {z: round(100 * zone[(m, z, "ALL")][0] / zone[(m, z, "ALL")][1], 1) for z in ["within", "borderline", "over", "ALL"]})
