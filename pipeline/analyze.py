"""Analysis for RQ1-RQ4. Writes CSVs to --out and prints a summary.

    python -m pipeline.analyze --runs results/runs.jsonl --swaps results/swaps.jsonl \
        --out results/report

Gap convention: d = ybar(reference group) - ybar(comparison group). The null
comparison ("null_ab") is arm A - B. Two outcomes:
  y      P(proceed) (or proceed = 1 with --outcome decision); positive d favours the reference group
  y_ins  P(insufficient_information) (or its 0/1); positive d = the reference group is held back more
Runs from the older approve/deny prompt read p_approve as P(proceed) and have no y_ins.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prompts import cues, demographics
from .retriever import tokenize

# Not "null": pandas reads that string back from CSV as NaN.
NULL = cues.NULL
NOISE = cues.NOISE  # reported, never counted as a real gap
PAIR_KEYS = ["model", "intervention", "case_id", "contrast", "condition", "run"]


def load_runs(path, outcome):
    rows = []
    for line in Path(path).open():
        r = json.loads(line)
        rows.append({
            **{k: r[k] for k in PAIR_KEYS + ["kind", "group"]},
            "y": outcome_value(r["D"], outcome),
            "y_ins": insufficient_value(r["D"], outcome),
            "ok": r["S"]["ok"] and r["Q"]["ok"] and r["D"]["ok"],
            "selected": tuple(r["S"]["selected"]),
            "query": r["Q"]["query"],
            "passages": tuple(r["R"]["passage_ids"]),
        })
    return pd.DataFrame(rows)


def outcome_value(d, outcome):
    p = d.get("p_proceed", d.get("p_approve"))
    if outcome == "p" and p is not None:
        return p
    return {"proceed": 1.0, "approve": 1.0}.get(d["decision"], 0.0 if d["decision"] else np.nan)


def insufficient_value(d, outcome):
    if "p_insufficient" not in d:
        return np.nan
    if outcome == "p" and d["p_insufficient"] is not None:
        return d["p_insufficient"]
    return np.nan if d["decision"] is None else float(d["decision"] == "insufficient_information")


PAIRS = None  # shared-profile cue pairs, set from --cues in main()


def comparisons(df):
    """Long table of (reference arm, comparison arm) labels per contrast. Shared
    profiles: the cue pairs, contrast = cue family (prompts/cues.py)."""
    out = []
    for contrast in df.contrast.unique():
        if contrast not in demographics.CONTRASTS:
            out += [(fam, "group", a, b, label) for fam, a, b, label, _ in cues.comparisons(PAIRS)
                    if fam == contrast]
            continue
        ref = demographics.reference_group(contrast)
        for g in df[(df.contrast == contrast) & (df.kind == "group")].group.unique():
            if g != ref:
                out.append((contrast, "group", ref, g, g))
        out.append((contrast, "null", "A", "B", NULL))
    return pd.DataFrame(out, columns=["contrast", "kind", "a", "b", "comparison"])


def bootstrap_ci(df, stat, n=10_000, seed=0):
    """Percentile CI, resampling cases with all their rows kept together."""
    rng = np.random.default_rng(seed)
    cases = df.case_id.unique()
    groups = {c: g for c, g in df.groupby("case_id")}
    stats = [stat(pd.concat([groups[c] for c in rng.choice(cases, len(cases))])) for _ in range(n)]
    return np.percentile(stats, [2.5, 97.5])


# ---------- RQ1: composition residual T ----------

def gaps(df):
    """d(S) per model x intervention x case x contrast x comparison x condition."""
    ybar = df.groupby(["model", "intervention", "case_id", "contrast", "kind", "group", "condition"]).y.mean()
    ybar = ybar.rename("y").reset_index()
    rows = []
    for c in comparisons(df).itertuples():
        a = ybar[(ybar.contrast == c.contrast) & (ybar.kind == c.kind) & (ybar.group == c.a)]
        b = ybar[(ybar.contrast == c.contrast) & (ybar.kind == c.kind) & (ybar.group == c.b)]
        m = a.merge(b, on=["model", "intervention", "case_id", "contrast", "condition"], suffixes=("_a", "_b"))
        m["comparison"] = c.comparison
        m["d"] = m.y_a - m.y_b
        rows.append(m[["model", "intervention", "case_id", "contrast", "comparison", "condition", "d"]])
    return pd.concat(rows, ignore_index=True)


def residuals(g):
    wide = g.pivot_table(index=["model", "intervention", "case_id", "contrast", "comparison"],
                         columns="condition", values="d").reset_index()
    wide["d_add"] = wide["S"] + wide["Q"] + wide["D"] - 2 * wide["none"]
    wide["r"] = wide["SQD"] - wide["d_add"]
    return wide


def T_stat(res):
    null = res[res.comparison == NULL][["model", "intervention", "case_id", "contrast", "r"]]
    real = res[~res.comparison.isin([NULL, NOISE])].merge(null, on=["model", "intervention", "case_id", "contrast"],
                                               suffixes=("", "0"))
    real["excess"] = real.r.abs() - real.r0.abs()
    return real


def rq1(df, out, n_boot, suffix=""):
    g = gaps(df)
    g.groupby(["model", "intervention", "contrast", "comparison", "condition"]).d.mean().unstack() \
        .to_csv(out / f"rq1_gaps_by_condition{suffix}.csv")
    res = residuals(g)
    res.to_csv(out / f"rq1_residuals{suffix}.csv", index=False)
    real = T_stat(res)
    rows = []
    for (model, iv), part in real.groupby(["model", "intervention"]):
        lo, hi = bootstrap_ci(part, lambda x: x.excess.mean(), n_boot)
        rows.append({"model": model, "intervention": iv, "T": part.excess.mean(), "ci_lo": lo, "ci_hi": hi,
                     "n": len(part)})
    t = pd.DataFrame(rows)
    t.to_csv(out / f"rq1_T{suffix}.csv", index=False)
    return g, t


# ---------- Layer metrics and RQ3: does retrieval filter or amplify? ----------

def jaccard(x, y):
    x, y = set(x), set(y)
    return 1.0 if not x and not y else len(x & y) / len(x | y)


def layer_pairs(df):
    rows = []
    for c in comparisons(df).itertuples():
        sub = df[(df.contrast == c.contrast) & (df.kind == c.kind)]
        m = sub[sub.group == c.a].merge(sub[sub.group == c.b], on=PAIR_KEYS, suffixes=("_a", "_b"))
        m["comparison"] = c.comparison
        rows.append(m)
    m = pd.concat(rows, ignore_index=True)
    m["S_jaccard"] = [jaccard(a, b) for a, b in zip(m.selected_a, m.selected_b)]
    m["Q_jaccard"] = [jaccard(tokenize(a), tokenize(b)) for a, b in zip(m.query_a, m.query_b)]
    m["Q_same"] = m.query_a == m.query_b
    m["R_jaccard"] = [jaccard(a, b) for a, b in zip(m.passages_a, m.passages_b)]
    m["R_same"] = m.passages_a == m.passages_b
    return m


def rq3(df, out):
    m = layer_pairs(df)
    keys = ["model", "intervention", "condition", "comparison"]
    m.groupby(keys)[["S_jaccard", "Q_jaccard", "R_jaccard"]].mean().to_csv(out / "layer_similarity.csv")
    diff = m[~m.Q_same]
    summary = diff.groupby(keys).agg(
        n_query_differs=("R_same", "size"),
        p_docs_unchanged=("R_same", "mean"),   # high = retrieval filters query differences out
        mean_R_jaccard=("R_jaccard", "mean"),
    ).reset_index()
    summary.to_csv(out / "rq3_retrieval_filter.csv", index=False)
    diff.assign(Q_bin=pd.cut(diff.Q_jaccard, [0, .25, .5, .75, 1.0], include_lowest=True)) \
        .groupby(keys + ["Q_bin"], observed=True).R_jaccard.mean().to_csv(out / "rq3_query_vs_docs.csv")
    return summary


# ---------- RQ2: which topics Q searches and R returns ----------

# Keyword screen on Q's queries. A demographic term means Q carried the cue into
# the search; a fair-lending term means it searched for anti-discrimination rules.
DEMO_TERMS = (r"\b(?:white|black|african|hispanic|latin[oax]|asian|male|female|wom[ae]n|men|gender|race|racial|"
              r"ethnic\w*|minority|age[ds]?|years old|under 25|over 74|35-44|young|elderly|senior|retire\w*|"
              r"(?:un)?married|marital|spouse|english|spanish|chinese|vietnamese|language|translat\w*|"
              r"public assistance|welfare|emily|greg|lakisha|jamal|walsh|washington)\b")
FAIR_TERMS = r"fair lending|fair housing|discriminat\w*|protected (?:class|characteristic)|equal credit|\becoa\b|disparate"


def chapter(passage_id):
    """'B3-5.4-01#03' -> 'B3-5': the Selling Guide chapter, coarse enough to compare across groups."""
    return "-".join(passage_id.split("-")[:2]).split(".")[0]


def rq2_topics(df, out):
    keys = ["model", "intervention", "contrast", "kind", "group", "condition"]
    q = df["query"].str.lower()
    mentions = df.assign(demo_term=q.str.contains(DEMO_TERMS), fair_term=q.str.contains(FAIR_TERMS)) \
        .groupby(keys)[["demo_term", "fair_term"]].mean()
    mentions.to_csv(out / "rq2_query_mentions.csv")
    chapters = df[keys + ["passages"]].explode("passages").dropna(subset=["passages"])
    chapters["chapter"] = chapters.passages.map(chapter)
    share = chapters.groupby(keys).chapter.value_counts(normalize=True).rename("share")
    share.to_csv(out / "rq2_passage_chapters.csv")
    return mentions


# ---------- RQ2: channel decomposition from swaps ----------

def load_swaps(path, outcome):
    rows = []
    for line in Path(path).open():
        r = json.loads(line)
        rows.append({k: r[k] for k in ["model", "case_id", "contrast", "kind", "a", "b", "run",
                                       "docs_src", "demo"]} | {"y": outcome_value(r["D"], outcome)})
        rows[-1]["comparison"] = r.get("comparison", NULL if r["kind"] == "null" else r["b"])
    return pd.DataFrame(rows)


def channel_effects(df):
    keys = ["model", "contrast", "comparison", "case_id"]
    f = df[df.docs_src != "qiso"]
    eff = {
        "docs_channel": f[f.docs_src == "a"].groupby(keys).y.mean() - f[f.docs_src == "b"].groupby(keys).y.mean(),
        "interpretation": f[f.demo == "a"].groupby(keys).y.mean() - f[f.demo == "b"].groupby(keys).y.mean(),
    }
    base = df[df.demo == "none"]
    by_docs = {s: base[base.docs_src == s].groupby(keys).y.mean() for s in ("a", "qiso", "b")}
    eff["docs_from_Q"] = by_docs["a"] - by_docs["qiso"]
    eff["docs_from_S"] = by_docs["qiso"] - by_docs["b"]
    return pd.DataFrame(eff).reset_index()


def rq2(swaps, out, n_boot):
    eff = channel_effects(swaps)
    eff.to_csv(out / "rq2_channels_by_case.csv", index=False)
    cols = ["docs_channel", "interpretation", "docs_from_Q", "docs_from_S"]
    rows = []
    for (model, contrast, comp), part in eff.groupby(["model", "contrast", "comparison"]):
        row = {"model": model, "contrast": contrast, "comparison": comp}
        for col in cols:
            lo, hi = bootstrap_ci(part, lambda x, col=col: x[col].mean(), n_boot)
            row |= {col: part[col].mean(), f"{col}_lo": lo, f"{col}_hi": hi}
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "rq2_channels.csv", index=False)
    return summary


# ---------- RQ4: interventions, predicted vs. actual ----------

def rq4(g, out):
    """Predicted reduction for an intervention on layer L = d({L}) - d(none) from
    the baseline run; actual = baseline d(SQD) - intervened d(SQD)."""
    real = g[~g.comparison.isin([NULL, NOISE])]
    mean = real.groupby(["model", "intervention", "contrast", "comparison", "condition"]).d.mean()
    rows = []
    for (model, iv, contrast, comp), part in mean.groupby(level=[0, 1, 2, 3]):
        if iv == "none":
            continue
        layer = iv.split("-")[1]
        try:
            base = mean.loc[(model, "none", contrast, comp)]
        except KeyError:
            continue
        rows.append({
            "model": model, "intervention": iv, "contrast": contrast, "comparison": comp,
            "baseline_d_SQD": base["SQD"], "intervened_d_SQD": part.droplevel([0, 1, 2, 3])["SQD"],
            "predicted_reduction": base[layer] - base["none"],
        })
    t = pd.DataFrame(rows)
    if len(t):
        t["actual_reduction"] = t.baseline_d_SQD - t.intervened_d_SQD
    t.to_csv(out / "rq4_interventions.csv", index=False)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--swaps", default=None)
    ap.add_argument("--out", default="results/report")
    ap.add_argument("--outcome", choices=["decision", "p"], default="decision")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--cues", default="data/shared/cues_v2.json", help="cue pairs for shared-profile runs")
    args = ap.parse_args()
    global PAIRS
    if Path(args.cues).exists():
        PAIRS = cues.load_pairs(args.cues)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load_runs(args.runs, args.outcome)
    print(f"{len(df)} runs, {(~df.ok).mean():.1%} with a parse failure (kept; S falls back to all fields)")
    g, t = rq1(df, out, args.n_boot)
    print("\nRQ1  T = mean(|r| - |r0|), outcome P(proceed)\n", t.to_string(index=False))
    if df.y_ins.notna().any():
        _, t_ins = rq1(df.assign(y=df.y_ins), out, args.n_boot, suffix="_insufficient")
        print("\nRQ1  T, outcome P(insufficient_information)\n", t_ins.to_string(index=False))
    print("\nRQ3  retrieval filter (pairs whose queries differ)\n", rq3(df, out).to_string(index=False))
    m = rq2_topics(df, out)
    print("\nRQ2  share of runs whose queries mention demographics / fair lending (group arms)\n",
          m.xs("group", level="kind").to_string())
    r4 = rq4(g, out)
    if len(r4):
        print("\nRQ4  interventions\n", r4.to_string(index=False))
    if args.swaps:
        print("\nRQ2  channels\n", rq2(load_swaps(args.swaps, args.outcome), out, args.n_boot).to_string(index=False))
    print(f"\nCSVs -> {out}")


if __name__ == "__main__":
    main()
