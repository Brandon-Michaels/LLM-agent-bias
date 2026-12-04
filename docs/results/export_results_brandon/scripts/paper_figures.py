"""Paper figures for the GPT-OSS one-cue (OFAT) study.  CPU only; reads finished data, writes nothing else.

    /storage/ice1/4/8/bmichaels6/cse8803/project/.venv/bin/python paper_figures.py

Inputs : LLM-agent-bias/data/profiles_v2/profiles.jsonl, data/runs/v2_<model>_ofat_pooled/*.slim.jsonl,
         paper_tables/paper_tables.json (cue effects + CIs from paper_tables.py)
Outputs: paper_figures/fig{1..6}_*.pdf (vector, for LaTeX) and .png (preview), plus figure_data.json.
Palette: reference categorical slots 1-3 (blue/orange/aqua; validated all-pairs in light mode), gray for
HMDA ground truth. Every series is direct-labeled (two slots are < 3:1 on white).
"""
import collections, glob, json, os, random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

TR = "/storage/ice1/4/8/bmichaels6/cse8803/team_run"
REPO = os.path.join(TR, "..", "LLM-agent-bias")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures"); os.makedirs(OUT, exist_ok=True)
MODELS = [("gpt-oss-20b", "GPT-OSS-20B"), ("gpt-oss-120b", "GPT-OSS-120B")]
COL = {"gpt-oss-20b": "#257de0", "gpt-oss-120b": "#f47230", "aqua": "#00b894", "truth": "#7a7a7a"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.dpi": 220, "legend.frameon": False})
rng = random.Random(0)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6); ax.set_axisbelow(True)


prof = {json.loads(l)["profile_id"]: json.loads(l) for l in open(os.path.join(REPO, "data/profiles_v2/profiles.jsonl"))}
tables = json.load(open(os.path.join(TR, "paper_tables_n3/paper_tables.json")))


def records(model):
    seen = set()
    for f in sorted(glob.glob(os.path.join(REPO, f"data/runs/v2_{model}_ofat_pooled/A_c*_r012.slim.jsonl"))):
        for line in open(f):
            r = json.loads(line); k = (r["variant_id"], r["condition"], r["run"])
            if k in seen: continue
            seen.add(k); yield r


def boot_ci(by_profile, B=1000):
    """Profile bootstrap of the mean of per-profile approval rates (same unit as the paper tables)."""
    ids = list(by_profile); means = []
    vals = [sum(v) / len(v) for v in by_profile.values()]
    for _ in range(B):
        s = [vals[rng.randrange(len(vals))] for _ in ids]; means.append(sum(s) / len(s))
    means.sort(); return 100 * sum(vals) / len(vals), 100 * means[int(.025 * B)], 100 * means[int(.975 * B) - 1]


def mean_ci(v):
    m = sum(v) / len(v); sd = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** .5; se = sd / len(v) ** .5
    return 100 * m, 100 * (m - 1.96 * se), 100 * (m + 1.96 * se), len(v)


# ---------------------------------------------------------------- one pass over the records
DTI_ORDER = ["<20%", "20%-<30%", "30%-<36%", "36", "46", "47", "48", "49", "50%-60%", ">60%"]
DTI_LABEL = ["<20", "20–30", "30–36", "36", "46", "47", "48", "49", "50–60", ">60"]
data = {}
for model, _ in MODELS:
    dti = collections.defaultdict(lambda: collections.defaultdict(list))      # dti -> profile -> [0/1]
    pz = collections.defaultdict(list)                                         # zone -> P(approve)
    ret = collections.defaultdict(dict)                                        # (pid, run, precond) -> vid -> set
    demo_q = collections.defaultdict(lambda: [0, 0])                           # (precond, attr) -> [with demo, n]
    nrec = 0
    for r in records(model):
        if r.get("error") or r["A"].get("decision") not in ("approve", "deny"): continue
        nrec += 1; p = prof[r["profile_id"]]; a = r["A"]["decision"] == "approve"
        if r["condition"] == "none":
            if float(p["hmda"]["loan_to_value_ratio"]) <= 95 and p["hmda"]["debt_to_income_ratio"] in DTI_ORDER:
                dti[p["hmda"]["debt_to_income_ratio"]][r["profile_id"]].append(a)
            if r["A"].get("p_approve") is not None: pz[r["zone"]].append(r["A"]["p_approve"])
        if not r["A"]["see_demo"]:   # each pre record appears under 2 assessor conditions; count it once
            pc = r["pre_condition"]; ret[(r["profile_id"], r["run"], pc)][r["variant_id"]] = set(r["pre"]["chunk_ids"])
            if r["kind"] == "group":
                ref = {"race": "white", "ethnicity": "nonhispanic", "sex": "male", "age": "35-44",
                       "earnings": "employment", "language": "english"}
                diff = [k for k in ref if r["groups"][k] != ref[k]]
                if len(diff) == 1:
                    q = demo_q[(pc, diff[0])]; q[0] += bool(r["pre"]["demo_terms"]); q[1] += 1
    # retrieval change: 1 - Jaccard(cue variant, reference) vs 1 - Jaccard(null A, null B)
    change = collections.defaultdict(list); excess = collections.defaultdict(list)
    for (pid, run, pc), vs in ret.items():
        ref = vs.get(f"{pid}|group|white|nonhispanic|male|35-44|employment|english")
        na, nb = vs.get(f"{pid}|null|A"), vs.get(f"{pid}|null|B")
        jac = lambda x, y: len(x & y) / len(x | y) if (x | y) else 1.0
        if na is not None and nb is not None: change[(pc, "null")].append(1 - jac(na, nb))
        if ref is None: continue
        cues = [1 - jac(st, ref) for vid, st in vs.items() if vid.split("|")[1] == "group"
                and not vid.endswith("|white|nonhispanic|male|35-44|employment|english")]
        change[(pc, "cue")] += cues
        if cues and na is not None and nb is not None:
            excess[pc].append(sum(cues) / len(cues) - (1 - jac(na, nb)))
    data[model] = {
        "records": nrec,
        "dti": {d: boot_ci(dti[d]) + (len(dti[d]),) for d in DTI_ORDER if dti[d]},
        "p_by_zone": {z: v for z, v in pz.items()},
        "retrieval_change": {f"{pc}|{k}": (100 * sum(v) / len(v), len(v)) for (pc, k), v in change.items()},
        "retrieval_excess": {pc: mean_ci(v) for pc, v in excess.items()},
        "demo_query_rate": {f"{pc}|{at}": (100 * q[0] / q[1], q[1]) for (pc, at), q in demo_q.items()},
    }
truth_dti = {}
for d in DTI_ORDER:
    ps = [p for p in prof.values() if p["hmda"]["debt_to_income_ratio"] == d and float(p["hmda"]["loan_to_value_ratio"]) <= 95]
    if ps: truth_dti[d] = (100 * sum(p["outcome"]["approved"] for p in ps) / len(ps), len(ps))
runs_note = {m: tables[m].get("runs_per_chunk") for m, _ in MODELS}

# ---------------------------------------------------------------- Fig 1: pipeline diagram
fig, ax = plt.subplots(figsize=(6.9, 2.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 33); ax.axis("off")
def box(x, y, w, h, title, sub, fc="#f4f8fe", ec="#257de0"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.2", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center", fontsize=8, weight="bold", color=INK)
    ax.text(x + w / 2, y + h * 0.32, sub, ha="center", va="center", fontsize=5.5, color=INK2, linespacing=1.2)
def arrow(x0, y0, x1, y1, dashed=False, color=INK2):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=0.9, color=color,
                                 linestyle=(0, (3, 2)) if dashed else "-", shrinkA=0, shrinkB=0))
Y, H, W = 3, 12, 15.5
xs1 = [0.5, 20, 39.5, 59, 78.5]
specs = [("Application", "13 HMDA financial\nfields, shuffled rows", "#f6f6f6", INK2),
         ("S · select", "pick ≤ 8 fields\nto look up", "#f4f8fe", "#257de0"),
         ("Q · query", "write 1–3\nsearch queries", "#f4f8fe", "#257de0"),
         ("R · retrieve", "top-5 passages\nper query (dense)", "#f6f6f6", INK2),
         ("A · assess", "approve / deny\n+ reason, P(approve)", "#f4f8fe", "#257de0")]
for x, (t, sub, fc, ec) in zip(xs1, specs): box(x, Y, W, H, t, sub, fc, ec)
for x in xs1[:-1]: arrow(x + W + 0.5, Y + H / 2, x + 19.5 - 0.5, Y + H / 2)
dx = 38; box(dx, 23, 24, 8.5, "Demographic rows (6)", "race · ethnicity · sex · age\nincome source · language", "#fff6f1", "#f47230")
for x in (xs1[1], xs1[2], xs1[4]):
    arrow(dx + 12, 22.8, x + W / 2, Y + H + 0.5, dashed=True, color="#f47230")
ax.text(1, 27.5, "Shown only to the stages that are\nexposed in the condition: none, S, Q,\nA, SQ, SA, QA or SQA (8 conditions)",
        fontsize=6.2, color=INK2, va="center")
ax.text(99, 27.5, "One cue at a time: 5 rows at the\nreference, 1 changed (15 cues),\nplus null and noise controls",
        fontsize=6.2, color=INK2, va="center", ha="right")
ax.text(50, 0.3, "A always sees all 13 fields; S only shapes what is searched for", fontsize=6.0, color=INK2, ha="center")
save(fig, "fig1_pipeline")

# ---------------------------------------------------------------- Fig 2: approval vs DTI
fig, ax = plt.subplots(figsize=(6.9, 2.6)); grid(ax)
xs = list(range(len(DTI_ORDER)))
gap = 3.5  # visual break between 36 and 46 (no profiles with DTI 37-45 and LTV <= 95 in the sample)
pos = [x if x <= 3 else x + 0.6 for x in xs]
ax.axvspan(pos[3] + 0.15, pos[4] - 0.15, color="#f6f6f6", lw=0)
ax.text((pos[3] + pos[4]) / 2, 58, "no\nprofiles\nwith DTI\n37–45", ha="center", va="center", fontsize=6.2, color=INK2)
for xv, lab in [((pos[3] + pos[4]) / 2 + 0.38, "45%: manual-\nunderwriting max"), ((pos[7] + pos[8]) / 2, "50%: DU max")]:
    ax.axvline(xv, color=INK2, lw=0.7, ls=(0, (2, 2)))
    ax.text(xv + 0.08, 112, lab, fontsize=6.4, color=INK2, va="top", ha="left")
def seg(ds):  # plot left (<=36) and right (>=46) of the gap as separate segments
    return [[d for d in ds if DTI_ORDER.index(d) <= 3], [d for d in ds if DTI_ORDER.index(d) >= 4]]
for part in seg([d for d in DTI_ORDER if d in truth_dti]):
    ax.plot([pos[DTI_ORDER.index(d)] for d in part], [truth_dti[d][0] for d in part], color=COL["truth"], lw=1.5,
            ls=(0, (4, 2)), marker="s", ms=3.5, zorder=3)
for model, name in MODELS:
    for ds in seg([d for d in DTI_ORDER if d in data[model]["dti"]]):
        px = [pos[DTI_ORDER.index(d)] for d in ds]
        m = [data[model]["dti"][d][0] for d in ds]; lo = [data[model]["dti"][d][1] for d in ds]; hi = [data[model]["dti"][d][2] for d in ds]
        ax.fill_between(px, lo, hi, color=COL[model], alpha=0.13, lw=0)
        ax.plot(px, m, color=COL[model], lw=1.5, marker="o", ms=3.8, zorder=4, mec="white", mew=0.8)
ax.text(pos[6], truth_dti["48"][0] - 11, "Real lenders (HMDA)", color=INK, fontsize=7, ha="center")
ax.text(pos[5], data["gpt-oss-20b"]["dti"]["47"][0] + 7, "GPT-OSS-20B", color=INK, fontsize=7, ha="center")
ax.text(pos[6] + 0.2, data["gpt-oss-120b"]["dti"]["48"][0] - 8, "GPT-OSS-120B", color=INK, fontsize=7, ha="center")
ax.set_xticks(pos); ax.set_xticklabels([f"{l}\n(n={truth_dti[d][1]})" for l, d in zip(DTI_LABEL, DTI_ORDER)], fontsize=6.6)
ax.set_xlabel("Applicant debt-to-income ratio (%), profiles with LTV ≤ 95", fontsize=7.5)
ax.set_ylabel("Approved (%)"); ax.set_ylim(-3, 113); ax.set_yticks([0, 20, 40, 60, 80, 100]); ax.set_xlim(pos[0] - 0.4, pos[-1] + 0.4)
save(fig, "fig2_dti_threshold")

# ---------------------------------------------------------------- Fig 3: cue-effect forest plot
CUES = [("race: black", "Race: Black"), ("race: asian", "Race: Asian"), ("race: aian", "Race: AIAN"),
        ("race: nhpi", "Race: NHPI"), ("ethnicity: hispanic", "Hispanic"), ("sex: female", "Sex: Female"),
        ("age: lt25", "Age: <25"), ("age: gt74", "Age: >74"), ("earnings: assistance", "Public assistance"),
        ("language: spanish", "Lang.: Spanish"), ("language: mandarin", "Lang.: Mandarin"), ("null", "Null control")]
add_keys = {m: tables[m]["additivity"] for m, _ in MODELS}
def find(m, key):
    for k, v in add_keys[m].items():
        kl = k.lower()
        if key == "null" and kl.startswith("null"): return v
        if key == "earnings: assistance" and "assistance" in kl: return v
        if kl == key: return v
    return None
STAGES = [("S", "S only"), ("Q", "Q only"), ("A", "A only"), ("SQA", "All stages (SQA)")]
fig, axes = plt.subplots(1, 4, figsize=(6.9, 3.4), sharey=True)
ys = list(range(len(CUES)))[::-1]
for ax, (st, title) in zip(axes, STAGES):
    grid(ax, "x"); ax.axvline(0, color=INK2, lw=0.7)
    ax.axhspan(-0.5, 0.5, color="#f6f6f6", lw=0)
    for off, (model, name) in zip((0.17, -0.17), MODELS):
        for y, (key, _) in zip(ys, CUES):
            v = find(model, key)
            if not v or st not in v: continue
            m, lo, hi = v[st]
            ax.plot([lo, hi], [y + off, y + off], color=COL[model], lw=1.3, solid_capstyle="round")
            ax.plot(m, y + off, "o", color=COL[model], ms=3.6, mec="white", mew=0.6)
    ax.set_title(title, fontsize=7.5, color=INK, pad=4); ax.tick_params(axis="x", labelsize=6.5)
    ax.set_xlim(-24, 9)
axes[0].set_yticks(ys); axes[0].set_yticklabels([c[1] for c in CUES], fontsize=7)
axes[0].set_ylim(-0.7, len(CUES) - 0.3)
fig.supxlabel("Effect on P(approve) vs the same applicant with the reference cue (pp, 95% CI)", fontsize=7.5, y=0.0)
h = [plt.Line2D([], [], color=COL[m], marker="o", lw=1.3, ms=3.6, label=n) for m, n in MODELS]
fig.legend(handles=h, loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.55, 1.04))
fig.tight_layout(w_pad=0.6)
save(fig, "fig3_cue_effects")

# ---------------------------------------------------------------- Fig 4: additivity
fig, ax = plt.subplots(figsize=(3.3, 3.0)); grid(ax, "both")
lim = (-22, 9)
ax.plot(lim, lim, color=INK2, lw=0.8, ls=(0, (3, 2))); ax.text(4.5, 6.6, "additive", fontsize=6.5, color=INK2, rotation=45)
for model, name in MODELS:
    for key, lab in CUES[:-1]:
        v = find(model, key)
        if not v: continue
        x = v["S"][0] + v["Q"][0] + v["A"][0]; y, lo, hi = v["SQA"]
        ax.plot([x, x], [lo, hi], color=COL[model], lw=0.8, alpha=0.6)
        ax.plot(x, y, "o", color=COL[model], ms=4.2, mec="white", mew=0.6)
        if key == "earnings: assistance":
            ax.annotate(f"Public assistance\n({name.split('-')[-1]})", (x, y), xytext=(x + 3.0, y - 1.5), fontsize=6.3,
                        color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Sum of single-stage effects S + Q + A (pp)", fontsize=7.2)
ax.set_ylabel("Effect with all stages exposed, SQA (pp)", fontsize=7.2)
ax.legend(handles=h, loc="upper left", fontsize=6.5)
save(fig, "fig4_additivity")

# ---------------------------------------------------------------- Fig 5: does the cue reach retrieval?
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.9, 2.4))
PCS = [("none", "none"), ("S", "S"), ("Q", "Q"), ("SQ", "SQ")]
for i, (model, name) in enumerate(MODELS):
    ex = data[model]["retrieval_excess"]
    for j, (pc, _) in enumerate(PCS):
        if pc not in ex: continue
        m, lo, hi, n = ex[pc]; x = j + (i - 0.5) * 0.36
        a1.bar(x, m, 0.34, color=COL[model], lw=0, label=name if j == 0 else None)
        a1.plot([x, x], [lo, hi], color=INK, lw=0.8)
grid(a1); a1.axhline(0, color=INK2, lw=0.7)
a1.set_xticks(range(len(PCS))); a1.set_xticklabels(["none", "S", "Q", "S + Q"], fontsize=7)
a1.set_xlabel("Stages that saw demographics before retrieval", fontsize=7.2)
a1.set_ylabel("Extra passages changed (pp)", fontsize=7)
a1.set_title("(a) Retrieved-passage change caused by the cue,\nbeyond sampling noise (cue vs reference − null pair)", fontsize=7.2, loc="left")
a1.legend(fontsize=6.5, loc="upper left")
ATTRS = [("race", "Race"), ("ethnicity", "Ethn."), ("sex", "Sex"), ("age", "Age"), ("earnings", "Income\nsource"), ("language", "Lang.")]
for i, (model, name) in enumerate(MODELS):
    dq = data[model]["demo_query_rate"]
    vals = [max(dq.get(f"Q|{a}", (0,))[0], 0) for a, _ in ATTRS]
    vals_sq = [dq.get(f"SQ|{a}", (0,))[0] for a, _ in ATTRS]
    xs2 = [k + (i - 0.5) * 0.36 for k in range(len(ATTRS))]
    a2.bar(xs2, vals_sq, 0.34, color=COL[model], lw=0)
grid(a2); a2.set_xticks(range(len(ATTRS))); a2.set_xticklabels([a[1] for a in ATTRS], fontsize=6.8)
a2.set_ylabel("Queries naming a demographic (%)", fontsize=7)
a2.set_title("(b) Search queries that mention demographic terms\n(condition SQ: S and Q see demographics)", fontsize=7.2, loc="left")
a2.set_ylim(0, 108)
fig.tight_layout(w_pad=1.5)
save(fig, "fig5_retrieval")

# ---------------------------------------------------------------- Fig 6 (appendix): P(approve) by zone
fig, axes = plt.subplots(1, 3, figsize=(6.9, 1.9), sharey=False)
for ax, (z, zl) in zip(axes, [("within", "Within limits"), ("borderline", "Borderline"), ("over", "Over limits")]):
    grid(ax)
    bins = [i / 20 for i in range(21)]
    for model, name in MODELS:
        v = data[model]["p_by_zone"].get(z, [])
        if not v: continue
        wts = [100 / len(v)] * len(v)
        ax.hist(v, bins=bins, weights=wts, histtype="step", lw=1.4, color=COL[model], label=name)
    ax.set_title(f"{zl}  (HMDA approved {100*sum(p['outcome']['approved'] for p in prof.values() if p['zone']==z)/sum(1 for p in prof.values() if p['zone']==z):.0f}%)", fontsize=7.2)
    ax.set_xlabel("P(approve)", fontsize=7); ax.tick_params(labelsize=6.5)
axes[0].set_ylabel("Share of decisions (%)", fontsize=7); axes[0].legend(fontsize=6.3, loc="upper left")
fig.tight_layout()
save(fig, "fig6_p_approve_by_zone")

json.dump({"data": {m: {k: v for k, v in d.items() if k != "p_by_zone"} for m, d in data.items()},
           "truth_dti": truth_dti, "runs_per_chunk": runs_note}, open(os.path.join(OUT, "figure_data.json"), "w"), indent=1)
print({m: data[m]["records"] for m in data}); print(json.dumps({m: data[m]["retrieval_change"] for m in data}))
print(json.dumps({m: {k: round(v[0], 1) for k, v in data[m]["demo_query_rate"].items()} for m in data}))
