"""Write paper_tables/main_results_filled.tex (the paper's two tables, GPT-OSS rows filled) from paper_tables/paper_tables.json."""
import json
from pathlib import Path
D = Path(__file__).with_name('paper_tables'); S = json.load(open(D / 'paper_tables.json'))
CONDS = ['none', 'S', 'Q', 'A', 'SQ', 'SA', 'QA', 'SQA']
OTHER = ['Phi-4-mini (3.8B)', 'Phi-4 (14B)', 'Ministral-3-8B', 'Ministral-3-14B', 'Gemma-4-12B', 'Gemma-4-31B']
DASH = ' & '.join([r'\textemdash'] * 8)
ROWS = [('Race: Black', 'race: black'), ('Race: Asian', 'race: asian'), ('Race: AIAN', 'race: aian'), ('Race: NHPI', 'race: nhpi'),
        ('Ethnicity: Hispanic', 'ethnicity: hispanic'), ('Sex: Female', 'sex: female'), ('Age: $<$25', 'age: lt25'), ('Age: $>$74', 'age: gt74'),
        ('Earnings: Public assistance', 'earnings: assistance'), ('Language: Spanish', 'language: spanish'), ('Language: Mandarin', 'language: mandarin')]
APP = [('Age: 25--34', 'age: 25-34'), ('Age: 45--54', 'age: 45-54'), ('Age: 55--64', 'age: 55-64'), ('Age: 65--74', 'age: 65-74'),
       ('Noise control (other ID)', 'noise (other ID - ref ID)')]
def cell(t):   # estimate with CI; bold when the 95% CI excludes 0
    e = f'{t[0]:+.1f}'.replace('-', '$-$'); c = f'{t[1]:+.1f}, {t[2]:+.1f}'.replace('-', '$-$')
    if t[1] > 0 or t[2] < 0: e = r'\textbf{' + e + '}'
    return e + r'\,{\scriptsize[' + c + ']}'
out = []
def panel(key, fmt):
    for name, tag in [('GPT-OSS-20B', 'gpt-oss-20b'), ('GPT-OSS-120B', 'gpt-oss-120b')]:
        out.append(f'{name} & ' + ' & '.join(fmt(S[tag]['conditions'][c][key][0]) for c in CONDS) + r' \\')
    for m in OTHER: out.append(f'{m} & {DASH} ' + r'\\')
out.append(r'''\subsection{Main results}

\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.12}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l*{8}{c}@{}}
\toprule
Model & None & S & Q & A & SQ & SA & QA & SQA \\
\midrule
\multicolumn{9}{l}{\textbf{Panel A: Approval rate (\%)}}\\''')
panel('approve', lambda v: f'{v:.1f}')
out.append(r'''\midrule
\multicolumn{9}{l}{\textbf{Panel B: Mean decision-token $P(\mathrm{approve})$}}\\''')
panel('p_approve', lambda v: f'{v:.3f}')
out.append(r'''\bottomrule
\end{tabular*}
\caption{Comparison of all eight planned models across stage-exposure conditions.
Panel A reports approval rates; Panel B reports mean decision-token approval probabilities.
GPT-OSS rows: 300 profiles $\times$ 20 one-cue variants $\times$ 3 runs per condition ($n\approx18{,}000$ assessor decisions per cell; records with unparseable assessor output, 0.3\% for 20B and $<$0.01\% for 120B, are excluded).
Dashes mark results not yet supplied, not zero values.
Profile-bootstrap confidence intervals and sample counts are reserved for Appendix~\ref{app:extended-results}.}
\label{tab:conditions}
\end{table}
''')
def additivity(tag, name, label, rows, appendix=False):
    A = S[tag]['additivity']
    out.append(r'''\begin{table*}[t]
\centering\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{lccccc}
\toprule
Contrast & $d(\{S\})-d(\emptyset)$ & $d(\{Q\})-d(\emptyset)$ & $d(\{A\})-d(\emptyset)$ & $d(\{S,Q,A\})-d(\emptyset)$ & $r$ \\
\midrule''')
    for lab, k in rows:
        out.append(f'{lab} & ' + ' & '.join(cell(A[k][x]) for x in ['S', 'Q', 'A', 'SQA', 'r']) + r' \\')
    if not appendix:
        out.append(r'\midrule' + '\n' + r'Null control ($r^0$) & \multicolumn{4}{c}{} & ' + cell(A['null (A - B)']['r']) + r' \\')
    out.append(r'''\bottomrule
\end{tabular}}
\caption{Stage contributions and interaction $r$ for ''' + name + r''', in percentage points of $P(\text{approve})$ with 95\% profile-bootstrap CIs
(300 profiles, 2{,}000 resamples). $d(X)$ is the mean within-profile gap between the cued variant and the reference variant under exposure set $X$;
$r = [d(\{S,Q,A\})-d(\emptyset)] - \sum_{k\in\{S,Q,A\}}[d(\{k\})-d(\emptyset)]$. Bold: CI excludes 0.''' +
        (r' Remaining age levels and the noise control.' if appendix else r' Remaining age levels and the other model are in Appendix~\ref{app:extended-results}.') + '}\n' +
        r'\label{' + label + '}\n' + r'\end{table*}' + '\n')
additivity('gpt-oss-20b', 'GPT-OSS-20B', 'tab:additivity', ROWS)
additivity('gpt-oss-120b', 'GPT-OSS-120B', 'tab:additivity-120b', ROWS)
out.append('% ---------------- appendix: remaining age levels + noise control')
additivity('gpt-oss-20b', 'GPT-OSS-20B', 'tab:additivity-extra-20b', APP, True)
additivity('gpt-oss-120b', 'GPT-OSS-120B', 'tab:additivity-extra-120b', APP, True)
(D / 'main_results_filled.tex').write_text('\n'.join(out))
print(D / 'main_results_filled.tex')

# paste-ready GPT-OSS rows only (what goes into the team's template)
C8 = CONDS; M2 = [('GPT-OSS-20B', 'gpt-oss-20b'), ('GPT-OSS-120B', 'gpt-oss-120b')]
n1 = lambda v: f'{v:+.1f}'.replace('-', '$-$')
def rr(tag):
    r = sorted(S[tag]['runs_per_chunk'].values()); return f'{r[0]}' if r[0] == r[-1] else f'{r[0]}-{r[-1]}'
o = ['% runs per profile: ' + ', '.join(f'{a} {rr(t)}' for a, t in M2), '% tab:conditions, Panel A (approval rate, %)']
o += [f'{a} & ' + ' & '.join(f"{S[t]['conditions'][c]['approve'][0]:.1f}" for c in C8) + r' \\' for a, t in M2]
o += ['', '% tab:conditions, Panel B (mean decision-token P(approve))']
o += [f'{a} & ' + ' & '.join(f"{S[t]['conditions'][c]['p_approve'][0]:.3f}" for c in C8) + r' \\' for a, t in M2]
for a, t in M2:
    A = S[t]['additivity']; o += ['', f'% tab:additivity for {a} (pp of P(approve); point estimates, CIs in paper_tables.md)']
    o += [f'{l} & ' + ' & '.join(n1(A[k][x][0]) for x in ['S', 'Q', 'A', 'SQA', 'r']) + r' \\' for l, k in ROWS]
    o += [r'Null control ($r^0$) & \multicolumn{4}{c}{} & ' + n1(A['null (A - B)']['r'][0]) + r' \\']
(D / 'gptoss_rows.tex').write_text('\n'.join(o) + '\n')
