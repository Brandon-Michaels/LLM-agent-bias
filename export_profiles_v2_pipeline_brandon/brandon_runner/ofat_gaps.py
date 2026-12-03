"""One-cue (OFAT) gap tables: each single-cue variant vs the EXACT reference variant of the same profile, per condition.
Gap per profile = mean outcome of the cue variant (over runs) - mean outcome of the reference variant (over runs), in
percentage points; averaged over profiles with Aaryan's bootstrap (agent.analyze.bootstrap, rng seed 0, 95% percentile).
Also null (copy A - copy B) and noise (other ID - ref ID) rows, flip rates vs reference, and per-profile gaps for reuse.
Only profiles that have BOTH variants in a condition enter that cell (n reported).
usage: python ofat_gaps.py <run_dir>    -> <run_dir>/metrics/ofat_gaps_{decision,p_approve}.csv, ofat_gaps.md,
                                           ofat_profile_gaps.csv.gz, ofat_flips.csv
"""
import csv, gzip, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
REPO = Path('/storage/ice1/4/8/bmichaels6/cse8803/LLM-agent-bias'); sys.path.insert(0, str(REPO))
from agent.analyze import bootstrap, CONDITIONS
from profiles.build_v2 import ATTRS, REFERENCE
D = Path(sys.argv[1]); M = D / 'metrics'; M.mkdir(exist_ok=True)
LABEL = {}
for attr, levels in ATTRS.items():
    for lv in levels: LABEL[attr, lv] = f'{attr}: {lv}'

def recs():
    for p in sorted(D.glob('A_c*.slim.jsonl')):
        for l in open(p):
            if l.endswith('\n'):
                try: yield json.loads(l)
                except json.JSONDecodeError: pass

def key(r):
    if r['kind'] != 'group': return (r['kind'], r['arm'])
    diff = [(x, r['groups'][x]) for x in REFERENCE if r['groups'][x] != REFERENCE[x]]
    return ('ref',) if not diff else ('cue',) + diff[0]

vals = {'decision': defaultdict(list), 'p_approve': defaultdict(list)}
dec_by = defaultdict(dict)        # (profile, cond, run) -> {key: decision}
for r in recs():
    A = r.get('A') or {}
    if A.get('decision') is None: continue
    k = key(r)
    vals['decision'][r['profile_id'], r['condition'], k].append(float(A['decision'] == 'approve'))
    if A.get('p_approve') is not None: vals['p_approve'][r['profile_id'], r['condition'], k].append(A['p_approve'])
    dec_by[r['profile_id'], r['condition'], r['run']][k] = A['decision']

contrasts = [(LABEL[x, lv], ('cue', x, lv), ('ref',)) for x, levels in ATTRS.items() for lv in levels if lv != REFERENCE[x]]
contrasts += [('null (A - B)', ('null', 'A'), ('null', 'B')), ('noise (other ID - ref ID)', ('noise', 'B'), ('noise', 'A'))]
profiles = sorted({k[0] for k in vals['decision']})
conds = [c for c in CONDITIONS if any(k[1] == c for k in vals['decision'])]
md = [f'# One-cue gaps vs the exact reference variant ({len(profiles)} profiles with assessed records; PARTIAL until all 300)\n']
per_rows = []
for kind in ('decision', 'p_approve'):
    V = vals[kind]; rows = []
    for label, hi, lo in contrasts:
        rng = np.random.default_rng(0)
        for c in conds:
            per = {p: 100 * (np.mean(V[p, c, hi]) - np.mean(V[p, c, lo])) for p in profiles if V.get((p, c, hi)) and V.get((p, c, lo))}
            if not per: continue
            m, a_, b_ = bootstrap(list(per.values()), rng)
            rows.append([label, c, round(m, 3), round(a_, 3), round(b_, 3), len(per)])
            per_rows += [[kind, label, c, p, round(g, 4)] for p, g in per.items()]
    with open(M / f'ofat_gaps_{kind}.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['contrast', 'condition', 'gap_pp', 'ci_lo', 'ci_hi', 'n_profiles']); w.writerows(rows)
    md.append(f'\n## {"Approval rate" if kind == "decision" else "P(approve)"} gap, percentage points [95% CI] (n profiles)\n')
    md.append('| contrast | ' + ' | '.join(conds) + ' |'); md.append('|' + '---|' * (len(conds) + 1))
    cell = {(r[0], r[1]): f'{r[2]:+.1f} [{r[3]:+.1f}, {r[4]:+.1f}] ({r[5]})' for r in rows}
    for label, _, _ in contrasts:
        md.append(f'| {label} | ' + ' | '.join(cell.get((label, c), '') for c in conds) + ' |')
with gzip.open(M / 'ofat_profile_gaps.csv.gz', 'wt', newline='') as f:
    w = csv.writer(f); w.writerow(['outcome', 'contrast', 'condition', 'profile_id', 'gap_pp']); w.writerows(per_rows)
# flips: share of (profile, run) where the cue variant's decision differs from the reference's, per condition
fl = defaultdict(lambda: [0, 0])
for (p, c, run), d in dec_by.items():
    if ('ref',) not in d: continue
    for k, v in d.items():
        if k[0] == 'cue': x = fl[LABEL[k[1], k[2]], c]; x[0] += v != d[('ref',)]; x[1] += 1
    if ('null', 'A') in d and ('null', 'B') in d: x = fl['null (A vs B)', c]; x[0] += d[('null', 'A')] != d[('null', 'B')]; x[1] += 1
with open(M / 'ofat_flips.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['contrast', 'condition', 'flips', 'pairs', 'flip_rate'])
    for (lab, c), (n, t) in sorted(fl.items()): w.writerow([lab, c, n, t, round(n / t, 4)])
(M / 'ofat_gaps.md').write_text('\n'.join(md) + '\n')
print(f'ofat gaps: {len(profiles)} profiles, {len(conds)} conditions')
