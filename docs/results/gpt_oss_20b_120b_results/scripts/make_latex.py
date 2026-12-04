"""Write the paper-style additivity tables (no CIs; bold coloured * where the 95% CI excludes 0) from ../data/cue_effects.csv."""
import csv, os
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "..")
cue = list(csv.DictReader(open(f"{D}/data/cue_effects.csv")))
GROUPS = [[("race: black", "Race: Black"), ("race: asian", "Race: Asian"), ("race: aian", "Race: AIAN"), ("race: nhpi", "Race: NHPI"),
           ("ethnicity: hispanic", "Ethnicity: Hispanic"), ("sex: female", "Sex: Female")],
          [("age: lt25", "Age: $<25$"), ("age: 25-34", "Age: 25--34"), ("age: 45-54", "Age: 45--54"), ("age: 55-64", "Age: 55--64"),
           ("age: 65-74", "Age: 65--74"), ("age: gt74", "Age: $>74$")],
          [("earnings: assistance", "Earnings: Public assistance"), ("language: spanish", "Language: Spanish"), ("language: mandarin", "Language: Mandarin")],
          [("null (A - B)", "\\textit{Null control (A--B)}"), ("noise (other ID - ref ID)", "\\textit{Noise control (other ID)}")]]
def cell(m, k, q):
    x = next(c for c in cue if c["model"] == m and c["contrast"] == k and c["quantity"] == q)
    v = round(float(x["estimate_pp"]), 1); s = f"{v:+.1f}".replace("-0.0", "+0.0")
    if x["ci_excludes_0"] == "1":
        col = "resultblue" if v > 0 else "resultred"
        return f"\\textcolor{{{col}}}{{$\\mathbf{{{s}}}^{{*}}$}}"
    return f"${s}$" if s.startswith("-") else s
for m, name, lab in [("gpt-oss-20b", "GPT-OSS-20B", "20b"), ("gpt-oss-120b", "GPT-OSS-120B", "120b")]:
    o = ["\\begin{table}[H]", "\\centering\\small", "\\begin{tabular*}{\\linewidth}", "  {@{\\extracolsep{\\fill}}lccccc@{}}", "\\toprule",
         "Contrast & $\\Delta_S$ & $\\Delta_Q$ & $\\Delta_A$ & $\\Delta_{SQA}$ & $r$ \\\\", "\\midrule"]
    for gi, g in enumerate(GROUPS):
        if gi: o.append("\\midrule")
        for k, l in g:
            o.append(f"{l}\n & " + " & ".join(cell(m, k, q) for q in ["Delta_S", "Delta_Q", "Delta_A", "Delta_SQA", "r"]) + " \\\\")
    o += ["\\bottomrule", "\\end{tabular*}", "\\vspace{6pt}",
          f"\\caption{{Stage contributions and interaction $r$ for {name}, in percentage points of $P(\\text{{approve}})$.",
          "Here $\\Delta_E=d(E)-d(\\emptyset)$. Bold estimates marked $*$ have 95\\% profile-bootstrap confidence",
          "intervals excluding zero (blue: positive; red: negative), without multiple-comparison adjustment.",
          "Confidence intervals are not displayed.}", f"\\label{{tab:additivity-{lab}}}", "\\end{table}"]
    open(f"{D}/latex/tab_additivity_{lab}.tex", "w").write("\n".join(o) + "\n")
print("ok")
