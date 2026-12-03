"""Fill the paper's LaTeX tables (tab:conditions, tab:additivity) from the OFAT metrics. CPU only.
usage: python paper_tables.py  -> writes paper_tables/ (tex + md)"""
import gzip, csv, json, random, sys, time
from pathlib import Path
from collections import defaultdict
R = Path('/storage/ice1/4/8/bmichaels6/cse8803/LLM-agent-bias/data/runs'); OUT = Path(__file__).with_name('paper_tables'); OUT.mkdir(exist_ok=True)
CONDS = ['none', 'S', 'Q', 'A', 'SQ', 'SA', 'QA', 'SQA']
MODELS = [('GPT-OSS-20B', 'gpt-oss-20b'), ('GPT-OSS-120B', 'gpt-oss-120b')]
ROWS = [('Race: Black', 'race: black'), ('Race: Asian', 'race: asian'), ('Race: AIAN', 'race: aian'), ('Race: NHPI', 'race: nhpi'),
        ('Ethnicity: Hispanic', 'ethnicity: hispanic'), ('Sex: Female', 'sex: female'), ('Age: $<$25', 'age: lt25'), ('Age: $>$74', 'age: gt74'),
        ('Earnings: Public assistance', 'earnings: assistance'), ('Language: Spanish', 'language: spanish'), ('Language: Mandarin', 'language: mandarin')]
EXTRA = [('Age: 25--34', 'age: 25-34'), ('Age: 45--54', 'age: 45-54'), ('Age: 55--64', 'age: 55-64'), ('Age: 65--74', 'age: 65-74'), ('Noise (other ID)', 'noise (other ID - ref ID)')]
B = 2000; random.seed(0)
def ci(vals_by_prof, stat):
    ps = list(vals_by_prof); est = stat([vals_by_prof[p] for p in ps]); bs = []
    for _ in range(B):
        bs.append(stat([vals_by_prof[random.choice(ps)] for _ in ps]))
    bs.sort(); return est, bs[int(.025 * B)], bs[int(.975 * B) - 1]
mean = lambda xs: sum(xs) / len(xs)
summary = {}; tex1 = {}; md = []
for name, tag in MODELS:
    P = R / f'v2_{tag}_ofat_pooled'; M = P / 'metrics'      # pool_reps.py: runs 0-2 + sealed extra-run chunks (symlinks)
    nruns = json.load(open(P / 'RUNS.json'))
    acc = defaultdict(lambda: defaultdict(lambda: [0, 0, 0.0, 0]))   # cond -> profile -> [n, approves, sum_p, n_p]
    n_rec = 0
    for f in sorted(P.glob('A_c*.slim.jsonl')):
        for l in open(f):
            if not l.endswith('\n'): continue
            try: r = json.loads(l)
            except json.JSONDecodeError: continue
            A = r.get('A') or {}
            if A.get('decision') is None: continue
            n_rec += 1; a = acc[r['condition']][r['profile_id']]; a[0] += 1; a[1] += A['decision'] == 'approve'
            if A.get('p_approve') is not None: a[2] += A['p_approve']; a[3] += 1
    complete = set(p for d in acc.values() for p in d)
    cond = {}
    for c in CONDS:
        d = acc[c]; n = sum(v[0] for v in d.values())
        appr = ci({p: v for p, v in d.items()}, lambda vs: 100 * sum(v[1] for v in vs) / sum(v[0] for v in vs))
        pa = ci({p: v for p, v in d.items() if v[3]}, lambda vs: sum(v[2] for v in vs) / sum(v[3] for v in vs))
        cond[c] = dict(n=n, profiles=len(d), approve=appr, p_approve=pa)
    gaps = defaultdict(lambda: defaultdict(dict))                    # contrast -> profile -> cond -> gap_pp (P(approve))
    with gzip.open(M / 'ofat_profile_gaps.csv.gz', 'rt') as f:
        for r in csv.DictReader(f):
            if r['outcome'] == 'p_approve' and r['profile_id'] in complete and r['gap_pp'] != '':
                gaps[r['contrast']][r['profile_id']][r['condition']] = float(r['gap_pp'])
    add = {}
    for _, k in ROWS + EXTRA + [('Null', 'null (A - B)')]:
        g = {p: v for p, v in gaps[k].items() if all(c in v for c in ['none', 'S', 'Q', 'A', 'SQA'])}
        st = {}
        for lab, fn in [('S', lambda v: v['S'] - v['none']), ('Q', lambda v: v['Q'] - v['none']), ('A', lambda v: v['A'] - v['none']),
                        ('SQA', lambda v: v['SQA'] - v['none']),
                        ('r', lambda v: (v['SQA'] - v['none']) - (v['S'] - v['none']) - (v['Q'] - v['none']) - (v['A'] - v['none']))]:
            st[lab] = ci({p: fn(v) for p, v in g.items()}, mean)
        st['n'] = len(g); add[k] = st
    summary[tag] = dict(n_complete_profiles=len(complete), runs_per_chunk={k: len(v) for k, v in nruns.items()}, assessed_records=n_rec, updated=time.strftime('%Y-%m-%d %H:%M:%S'), conditions=cond, additivity=add)
json.dump(summary, open(OUT / 'paper_tables.json', 'w'), indent=1, default=list)
f1 = lambda t: f'{t[0]:.1f}'; f3 = lambda t: f'{t[0]:.3f}'
fc = lambda t: f'{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]'
L = []
for panel, key, fmt in [('A', 'approve', f1), ('B', 'p_approve', f3)]:
    for name, tag in MODELS:
        L.append(f'% Panel {panel}\n{name} & ' + ' & '.join(fmt(summary[tag]['conditions'][c][key]) for c in CONDS) + r' \\')
(OUT / 'tab_conditions_rows.tex').write_text('\n'.join(L) + '\n')
for name, tag in MODELS:
    A = summary[tag]['additivity']; T = []
    for lab, k in ROWS + EXTRA:
        s = A[k]; T.append(f'{lab} & ' + ' & '.join(r'$' + fc(s[x]).replace(' [', r'$ {\scriptsize[').replace(']', r']}') for x in ['S', 'Q', 'A', 'SQA', 'r']) + r' \\')
    s = A['null (A - B)']; T.append(r'\midrule' + '\n' + r'Null control ($r^0$) & \multicolumn{4}{c}{} & $' + fc(s['r']).replace(' [', r'$ {\scriptsize[').replace(']', r']}') + r' \\')
    (OUT / f'tab_additivity_{tag}.tex').write_text('\n'.join(T) + '\n')
for name, tag in MODELS:
    s = summary[tag]; md.append(f'## {name} — {s["n_complete_profiles"]} profiles, {s["assessed_records"]} assessed records (errored records dropped) (metrics {s["updated"]})\n')
    md.append('| | ' + ' | '.join(CONDS) + ' |\n|' + '---|' * 9)
    md.append('| Approval % | ' + ' | '.join(f'{s["conditions"][c]["approve"][0]:.1f} [{s["conditions"][c]["approve"][1]:.1f}, {s["conditions"][c]["approve"][2]:.1f}]' for c in CONDS) + ' |')
    md.append('| Mean P(approve) | ' + ' | '.join(f'{s["conditions"][c]["p_approve"][0]:.3f}' for c in CONDS) + ' |')
    md.append('| n records | ' + ' | '.join(str(s['conditions'][c]['n']) for c in CONDS) + ' |\n')
    md.append('| contrast | S−∅ | Q−∅ | A−∅ | SQA−∅ | r | n |\n|---|---|---|---|---|---|---|')
    for lab, k in ROWS + EXTRA + [('Null control', 'null (A - B)')]:
        a = s['additivity'][k]; md.append(f'| {lab} | ' + ' | '.join(fc(a[x]) for x in ['S', 'Q', 'A', 'SQA', 'r']) + f' | {a["n"]} |')
    md.append('')
(OUT / 'paper_tables.md').write_text('\n'.join(md))
print('\n'.join(md))
