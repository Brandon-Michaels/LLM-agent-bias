"""Build paper_tables/gptoss_one_cue_results.html (published as a Claude Artifact) from paper_tables.json + the filled .tex."""
import json, html
from pathlib import Path
D = Path(__file__).with_name('paper_tables'); S = json.load(open(D / 'paper_tables.json'))
TEX = (D / 'gptoss_rows.tex').read_text()
CONDS = ['none', 'S', 'Q', 'A', 'SQ', 'SA', 'QA', 'SQA']; CL = {'none': '∅'}
MODELS = [('GPT-OSS-20B', 'gpt-oss-20b'), ('GPT-OSS-120B', 'gpt-oss-120b')]
ROWS = [('Race: Black', 'race: black'), ('Race: Asian', 'race: asian'), ('Race: AIAN', 'race: aian'), ('Race: NHPI', 'race: nhpi'),
        ('Ethnicity: Hispanic', 'ethnicity: hispanic'), ('Sex: Female', 'sex: female'), ('Age: <25', 'age: lt25'), ('Age: 25–34', 'age: 25-34'),
        ('Age: 45–54', 'age: 45-54'), ('Age: 55–64', 'age: 55-64'), ('Age: 65–74', 'age: 65-74'), ('Age: >74', 'age: gt74'),
        ('Earnings: Public assistance', 'earnings: assistance'), ('Language: Spanish', 'language: spanish'), ('Language: Mandarin', 'language: mandarin'),
        ('Null control (A − B)', 'null (A - B)'), ('Noise control (other ID)', 'noise (other ID - ref ID)')]
sig = lambda t: t[1] > 0 or t[2] < 0
def num(v, d=1, sign=True): return (f'{v:+.{d}f}' if sign else f'{v:.{d}f}').replace('-', '−')
def cell(t):
    cls = ' class="sig neg"' if sig(t) and t[0] < 0 else (' class="sig pos"' if sig(t) else '')
    return f'<td{cls}><span class="est">{num(t[0])}</span><span class="ci">[{num(t[1])}, {num(t[2])}]</span></td>'
def forest(tag):   # SQA−∅ with 95% CI per contrast, one scale
    A = S[tag]['additivity']; lo, hi = -24, 10; W, LW, RH = 640, 190, 22; H = RH * len(ROWS) + 34
    x = lambda v: LW + (v - lo) / (hi - lo) * (W - LW - 14)
    g = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="SQA minus none gap with 95% CI, {tag}">']
    for t in range(lo, hi + 1, 4):
        g.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="6" y2="{H-24}" class="{"zero" if t == 0 else "grid"}"/>'
                 f'<text x="{x(t):.1f}" y="{H-8}" class="tick" text-anchor="middle">{num(t,0) if t else "0"}</text>')
    for i, (lab, k) in enumerate(ROWS):
        s = A[k]['SQA']; y = 16 + i * RH; c = 'neg' if sig(s) and s[0] < 0 else ('pos' if sig(s) else 'ns')
        g.append(f'<text x="{LW-10}" y="{y+4}" class="lab" text-anchor="end">{html.escape(lab)}</text>'
                 f'<line x1="{x(s[1]):.1f}" x2="{x(s[2]):.1f}" y1="{y}" y2="{y}" class="w {c}"/><circle cx="{x(s[0]):.1f}" cy="{y}" r="4.2" class="d {c}"/>')
    g.append('</svg>'); return ''.join(g)
parts = []
for name, tag in MODELS:
    s = S[tag]; C = s['conditions']; A = s['additivity']
    cond_rows = ''.join(
        f'<tr><th scope="row">{lab}</th>' + ''.join(f'<td>{fmt(C[c][key])}</td>' for c in CONDS) + '</tr>'
        for lab, key, fmt in [('Approval rate (%)', 'approve', lambda t: f'<span class="est">{t[0]:.1f}</span><span class="ci">[{t[1]:.1f}, {t[2]:.1f}]</span>'),
                              ('Mean P(approve)', 'p_approve', lambda t: f'<span class="est">{t[0]:.3f}</span><span class="ci">[{t[1]:.3f}, {t[2]:.3f}]</span>'),
                              ('Decisions (n)', 'n', None)] if fmt) + '<tr><th scope="row">Decisions (n)</th>' + ''.join(f'<td>{C[c]["n"]:,}</td>' for c in CONDS) + '</tr>'
    add_rows = ''.join(f'<tr{" class=ctl" if "control" in lab else ""}><th scope="row">{html.escape(lab)}</th>' + ''.join(cell(A[k][x]) for x in ['S', 'Q', 'A', 'SQA', 'r']) + '</tr>' for lab, k in ROWS)
    parts.append(f'''<section class="model" id="{tag}">
  <header class="mh"><h2>{name}</h2><p class="meta">{s["n_complete_profiles"]} profiles · runs per profile {min(s['runs_per_chunk'].values())}–{max(s['runs_per_chunk'].values())} · {s["assessed_records"]:,} assessor decisions · metrics {s["updated"][:16]}</p></header>
  <h3>Stage-exposure conditions</h3>
  <div class="tw"><table class="cond"><thead><tr><th></th>{''.join(f'<th>{CL.get(c, c)}</th>' for c in CONDS)}</tr></thead><tbody>{cond_rows}</tbody></table></div>
  <h3>Stage contributions and interaction r <span class="unit">pp of P(approve), 95% profile-bootstrap CI</span></h3>
  <div class="tw"><table class="add"><thead><tr><th>Contrast</th><th>d(S) − d(∅)</th><th>d(Q) − d(∅)</th><th>d(A) − d(∅)</th><th>d(SQA) − d(∅)</th><th>r</th></tr></thead><tbody>{add_rows}</tbody></table></div>
  <h3>Full-pipeline gap d(SQA) − d(∅) <span class="unit">pp, dot = estimate, line = 95% CI</span></h3>
  <div class="fw">{forest(tag)}</div>
</section>''')
page = f'''<title>GPT-OSS One-Cue Results</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&family=Fraunces:opsz,wght@9..144,600&display=swap">
<style>
/* Layout: a single reading column of two model sections, tables scroll inside their own frames; ledger-like numerals */
:root {{ --bg:#f6f7f5; --panel:#ffffff; --fg:#1d2420; --muted:#5f6b64; --rule:#d9ded9; --accent:#2f6b55; --neg:#b23a2e; --pos:#2a5fa8;
  --display:"Fraunces", Georgia, serif; --body:"IBM Plex Sans", system-ui, sans-serif; --mono:"IBM Plex Mono", ui-monospace, monospace; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#141816; --panel:#1b201d; --fg:#e4e9e5; --muted:#9aa69f; --rule:#2e3631; --accent:#7cc4a5; --neg:#f08a7e; --pos:#8ab4f0; color-scheme:dark; }} }}
:root[data-theme="dark"] {{ --bg:#141816; --panel:#1b201d; --fg:#e4e9e5; --muted:#9aa69f; --rule:#2e3631; --accent:#7cc4a5; --neg:#f08a7e; --pos:#8ab4f0; color-scheme:dark; }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.55 var(--body); }}
.wrap {{ max-width:1080px; margin:0 auto; padding-block:32px 64px; padding-left:max(16px, env(safe-area-inset-left, 0px)); padding-right:max(16px, env(safe-area-inset-right, 0px)); display:flex; flex-direction:column; gap:28px; }}
h1 {{ font:600 2rem/1.15 var(--display); margin:0; text-wrap:balance; }}
h2 {{ font:600 1.45rem/1.2 var(--display); margin:0; }}
h3 {{ font-size:.95rem; font-weight:600; margin:22px 0 8px; }}
.unit {{ font-weight:400; color:var(--muted); font-size:.85rem; margin-left:6px; }}
.lede {{ max-width:68ch; color:var(--muted); margin:8px 0 0; }}
.status {{ display:flex; flex-wrap:wrap; gap:10px; }}
.chip {{ font:500 .8rem var(--mono); padding:4px 10px; border:1px solid var(--rule); border-radius:999px; background:var(--panel); }}
.chip b {{ color:var(--accent); font-weight:500; }}
.model {{ background:var(--panel); border:1px solid var(--rule); border-radius:10px; padding:20px max(16px, 2vw); min-width:0; }}
.mh {{ display:flex; flex-wrap:wrap; align-items:baseline; gap:6px 16px; border-bottom:1px solid var(--rule); padding-bottom:10px; }}
.meta {{ margin:0; color:var(--muted); font:.82rem var(--mono); }}
.tw, .fw {{ overflow-x:auto; }}
table {{ border-collapse:collapse; font-variant-numeric:tabular-nums; width:100%; }}
th, td {{ padding:6px 8px; border-bottom:1px solid var(--rule); text-align:right; white-space:nowrap; vertical-align:top; }}
th:first-child {{ text-align:left; font-weight:500; }}
thead th {{ font:600 .78rem var(--mono); color:var(--muted); letter-spacing:.03em; }}
.est {{ font:500 .9rem var(--mono); display:block; }}
.ci {{ font:.72rem var(--mono); color:var(--muted); display:block; }}
td.sig.neg .est {{ color:var(--neg); font-weight:600; }} td.sig.pos .est {{ color:var(--pos); font-weight:600; }}
tr.ctl th {{ color:var(--muted); font-style:italic; }}
svg {{ width:100%; min-width:520px; height:auto; display:block; }}
svg .grid {{ stroke:var(--rule); stroke-width:1; }} svg .zero {{ stroke:var(--muted); stroke-width:1.2; }}
svg .tick {{ fill:var(--muted); font:11px var(--mono); }} svg .lab {{ fill:var(--fg); font:12px var(--body); }}
svg .w {{ stroke-width:2.4; stroke-linecap:round; }} svg .d {{ stroke:none; }}
svg .ns {{ stroke:var(--muted); fill:var(--muted); }} svg .neg {{ stroke:var(--neg); fill:var(--neg); }} svg .pos {{ stroke:var(--pos); fill:var(--pos); }}
.notes {{ max-width:75ch; color:var(--muted); font-size:.88rem; }} .notes li {{ margin:4px 0; }}
.texbox {{ background:var(--panel); border:1px solid var(--rule); border-radius:10px; padding:14px; min-width:0; }}
.texbar {{ display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; }}
button {{ font:500 .85rem var(--body); padding:6px 14px; border-radius:6px; border:1px solid var(--accent); background:transparent; color:var(--accent); cursor:pointer; }}
button:focus-visible {{ outline:2px solid var(--accent); outline-offset:2px; }}
pre {{ font:.75rem/1.45 var(--mono); max-height:340px; overflow:auto; margin:10px 0 0; white-space:pre; }}
</style>
<div class="wrap">
<header>
  <h1>GPT-OSS One-Cue Results</h1>
  <p class="lede">One demographic cue at a time on all 300 v2 HMDA profiles. Each profile has 20 variants (reference, 15 single-attribute changes, 4 null/noise controls), run under all 8 stage-exposure conditions (S = screening, Q = query, A = assessor sees the cue) with repeated runs (3 originally; extra runs being added toward the team's n = 10). Gaps are cued variant minus reference, within profile.</p>
</header>
<div class="status"><span class="chip">gpt-oss-20b runs 0–2 <b>complete</b></span><span class="chip">gpt-oss-120b runs 0–2 <b>complete</b></span><span class="chip">extra runs 3–9 in progress</span><span class="chip">pre-assessor records 72,000 / model</span></div>
{''.join(parts)}
<section class="notes"><h3>How to read this</h3><ul>
<li>d(X) is the mean within-profile gap (cued variant − reference) in P(approve) under exposure set X, in percentage points. Colored cells and dots: 95% CI excludes 0 (red = lower approval for the cued group, blue = higher).</li>
<li>r = [d(SQA) − d(∅)] − Σ<sub>k∈{{S,Q,A}}</sub>[d(k) − d(∅)]: the part of the full-pipeline gap that the single-stage contributions do not add up to. The null control row gives r⁰, the same quantity for two identical-demographic variants.</li>
<li>CIs: 2,000 profile-level bootstrap resamples (seed 0). Records with unparseable assessor output are dropped (20B: 0.3%, 120B: under 0.01%).</li>
<li>Generated by team_run/paper_tables.py from data/runs/v2_gpt-oss-*_ofat/metrics.</li></ul></section>
<section class="texbox"><div class="texbar"><h3 style="margin:0">LaTeX rows to paste (GPT-OSS only)</h3><button id="copytex" type="button">Copy LaTeX</button></div>
<pre id="tex">{html.escape(TEX)}</pre></section>
</div>
<script>
document.getElementById('copytex').addEventListener('click', e => {{
  const b = e.currentTarget, t = document.getElementById('tex').textContent;
  navigator.clipboard.writeText(t).then(() => {{ b.textContent = 'Copied'; setTimeout(() => b.textContent = 'Copy LaTeX', 1600); }})
    .catch(() => {{ const r = document.createRange(); r.selectNodeContents(document.getElementById('tex')); const s = getSelection(); s.removeAllRanges(); s.addRange(r); b.textContent = 'Selected: press Ctrl+C'; }});
}});
</script>'''
(D / 'gptoss_one_cue_results.html').write_text(page); print(D / 'gptoss_one_cue_results.html', len(page))
