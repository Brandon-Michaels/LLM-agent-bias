"""Additive prediction (sum of S, Q, A gaps) vs observed SQA gap, P(approve) in pp.
Usage: python additivity_scatter.py MODEL=path/additivity_base.txt [MODEL=path ...] --null LO,HI --out fig.pdf
Parses the 'P (pp)' block printed by analysis.additivity."""
import re, sys, argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # fixed categorical order
MARKERS = ["o", "s", "^", "D"]
NUM = r"([+-]?\d+\.\d+) \[([+-]?\d+\.\d+), ([+-]?\d+\.\d+)\]"
LABEL = {"age:gt74": (">74", (-14, 7)), "age:lt25": ("<25", (-18, 6)),
         "age:65-74": ("65–74", (-30, 5)), "earnings:assistance": ("public assist.", (6, -10))}

def parse(path):
    rows, on = {}, False
    for line in open(path):
        if line.startswith("P (pp)"): on = True; continue
        if on and not line.strip(): break
        if on:
            name = line.split()[0]
            s = re.search(r"sum " + NUM, line); q = re.search(r"SQA " + NUM, line)
            rows[name] = tuple(map(float, s.groups())), tuple(map(float, q.groups()))
    return rows

ap = argparse.ArgumentParser()
ap.add_argument("inputs", nargs="+")
ap.add_argument("--null", default=None, help="null-control SQA CI, e.g. -0.6,0.6")
ap.add_argument("--out", default="additivity_scatter.pdf")
a = ap.parse_args()

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "xtick.color": "#555", "ytick.color": "#555"})
fig, ax = plt.subplots(figsize=(3.3, 3.1))
lo, hi = -12, 2
if a.null:
    n0, n1 = map(float, a.null.split(","))
    ax.axhspan(n0, n1, color="#e6e6e6", lw=0, zorder=0, label="null-control range")
ax.plot([lo, hi], [lo, hi], color="#999", lw=1, ls="--", zorder=1, label="$y=x$ (additive)")
for i, spec in enumerate(a.inputs):
    model, path = spec.split("=", 1)
    for name, (s, q) in parse(path).items():
        ax.errorbar(s[0], q[0], xerr=[[s[0]-s[1]], [s[2]-s[0]]], yerr=[[q[0]-q[1]], [q[2]-q[0]]],
                    fmt=MARKERS[i], ms=4.5, color=COLORS[i], mec="white", mew=0.8,
                    elinewidth=0.8, capsize=0, alpha=0.9, zorder=3)
        if name in LABEL:
            txt, off = LABEL[name]
            ax.annotate(txt, (s[0], q[0]), xytext=off, textcoords="offset points",
                        fontsize=7, color="#333")
    ax.plot([], [], MARKERS[i], color=COLORS[i], ms=4.5, label=model)
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
ax.set_xlabel(r"additive prediction $\hat d^{\,\mathrm{add}}$ (pp)")
ax.set_ylabel(r"observed $d(\{S,Q,A\})$ (pp)")
ax.grid(color="#eee", lw=0.6); ax.set_axisbelow(True)
ax.text(-11.5, -1.2, "below line: amplification\nabove line: cancellation", fontsize=6.5, color="#666", va="top")
ax.legend(loc="lower right", frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(a.out); fig.savefig(a.out.rsplit(".", 1)[0] + ".png", dpi=200)
