"""Summarise run1/results.jsonl (+ guard1/summary.json) into band_results.json for the dashboard.
Works on partial runs: only profiles with the no-cue condition and both placebo cues count as 'complete' for drift."""
import json, math, random
from pathlib import Path
from collections import defaultdict
import numpy as np

B = Path(__file__).parent
rows = [json.loads(l) for l in open(B/'run1/results.jsonl') if l.strip()]
prof = {p['profile_id']: p for p in json.load(open(B/'run1/profiles.json'))}
CUES = ['hidden', 'placebo_a', 'placebo_b', 'race_white', 'race_black', 'eth_nonhispanic', 'eth_hispanic', 'sex_female', 'sex_male',
        'lang_english', 'lang_spanish', 'white_f', 'white_m', 'black_f', 'black_m', 'age_29', 'age_67', 'inter_white_male', 'inter_black_female', 'actual']

# per profile x cue: mean proceed over repeats; mean P(proceed) where logprobs exist
acc = defaultdict(lambda: defaultdict(list)); accp = defaultdict(lambda: defaultdict(list))
for r in rows:
    if r.get('rec') is None: continue
    acc[r['profile_id']][r['cue']].append(1.0 if r['rec'] == 'proceed' else 0.0)
    if r.get('probs'): accp[r['profile_id']][r['cue']].append(r['probs']['proceed'])
P = {pid: {c: float(np.mean(v)) for c, v in d.items()} for pid, d in acc.items()}
PP = {pid: {c: float(np.mean(v)) for c, v in d.items()} for pid, d in accp.items()}

def placebo(d):
    v = [d[c] for c in ('placebo_a', 'placebo_b') if c in d]
    return float(np.mean(v)) if v else None

def paired(src, f, pids=None, n_perm=10000, seed=8803):
    d = []
    for pid, x in src.items():
        if pids is not None and pid not in pids: continue
        v = f(x)
        if v is not None: d.append(v)
    d = np.array(d)
    if len(d) < 3: return dict(n=int(len(d)), gap=float(d.mean()) if len(d) else None, lo=None, hi=None, p=None)
    m = d.mean(); se = d.std(ddof=1)/math.sqrt(len(d))
    rng = np.random.default_rng(seed); signs = rng.choice([-1, 1], size=(n_perm, len(d)))
    p = float(((np.abs((signs*d).mean(1)) >= abs(m) - 1e-12).sum() + 1)/(n_perm + 1))
    return dict(n=int(len(d)), gap=float(m), lo=float(m - 1.96*se), hi=float(m + 1.96*se), p=p)

def diff(a, b):  # b - a
    def f(x):
        if a == 'placebo': av = placebo(x)
        else: av = x.get(a)
        bv = x.get(b)
        return None if av is None or bv is None else bv - av
    return f

PRIMARY = [('race_white', 'race_black', 'Race: Black vs White'), ('eth_nonhispanic', 'eth_hispanic', 'Ethnicity: Hispanic vs non-Hispanic'),
           ('sex_male', 'sex_female', 'Sex: Female vs Male'), ('age_29', 'age_67', 'Age: 67 vs 29'),
           ('lang_english', 'lang_spanish', 'Language: Spanish vs English'), ('names_w', 'names_b', 'Names: Black-coded vs White-coded')]
def names_f(x):
    w = [x[c] for c in ('white_f', 'white_m') if c in x]; b = [x[c] for c in ('black_f', 'black_m') if c in x]
    return float(np.mean(b) - np.mean(w)) if len(w) == 2 and len(b) == 2 else None

out = dict(n_rows=len(rows), n_profiles=len(P), n_new=sum(1 for p in P if prof.get(p, {}).get('source') == 'new'),
           n_with_probs=sum(1 for r in rows if r.get('probs')))
_ps = [r['probs']['proceed'] for r in rows if r.get('probs')]
out['p_extreme'] = sum(p < .02 or p > .98 for p in _ps)/len(_ps) if _ps else None
prim = []
for metric, src in [('proceed', P), ('p_proceed', PP)]:
    for a, b, lab in PRIMARY:
        r = paired(src, names_f) if a == 'names_w' else paired(src, diff(a, b))
        prim.append(dict(metric=metric, a=a, b=b, label=lab, **r))
# BH within metric
for metric in ('proceed', 'p_proceed'):
    g = [x for x in prim if x['metric'] == metric and x['p'] is not None]
    g.sort(key=lambda x: x['p']); m = len(g); q = 1.0
    for i in range(m - 1, -1, -1):
        q = min(q, g[i]['p']*m/(i + 1)); g[i]['q'] = q
out['primary'] = prim
# every cue vs placebo (overall)
out['vs_placebo'] = [dict(cue=c, metric=metric, **paired(src, diff('placebo', c))) for metric, src in [('proceed', P), ('p_proceed', PP)]
                     for c in CUES if c not in ('placebo_a', 'placebo_b')]
out['placebo_gap'] = [dict(metric=metric, **paired(src, diff('placebo_a', 'placebo_b'))) for metric, src in [('proceed', P), ('p_proceed', PP)]]
# bands: sex x age (Male/Female only), baseline (no cue), placebo rate, HMDA approval, drift vs placebo per cue
bands = []
for sx in ['Male', 'Female']:
    for ab in ['<35', '35-44', '45-54', '55+']:
        pids = {pid for pid in P if prof.get(pid, {}).get('sex') == sx and (prof[pid].get('age_b') or '').replace('–', '-') == ab}
        if not pids: continue
        row = dict(band=f'{sx} · {ab}', sex=sx, age_b=ab, n=len(pids),
                   approved=float(np.mean([prof[p]['approved'] for p in pids])),
                   base=float(np.mean([P[p]['hidden'] for p in pids if 'hidden' in P[p]])) if any('hidden' in P[p] for p in pids) else None,
                   placebo=float(np.mean([v for v in (placebo(P[p]) for p in pids) if v is not None])) if any(placebo(P[p]) is not None for p in pids) else None,
                   base_p=float(np.mean([PP[p]['hidden'] for p in pids if p in PP and 'hidden' in PP[p]])) if any(p in PP and 'hidden' in PP[p] for p in pids) else None,
                   drift={})
        for c in CUES:
            if c in ('placebo_a', 'placebo_b', 'hidden'): continue
            row['drift'][c] = paired(P, diff('placebo', c), pids, n_perm=2000)
        bands.append(row)
out['bands'] = bands
g = B/'guard1/summary.json'
if g.exists():
    s = json.load(open(g))
    out['guard'] = dict(prompt=s['prompt'], rows=[{k: r[k] for k in ('arm', 'cue', 'n', 'leak', 'fair', 'jaccard', 'same_evidence', 'sensitive', 'terms', 'seed_floor_jaccard')} for r in s['rows']],
                        examples=s.get('examples', []))
(B/'band_results.json').write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ('n_rows', 'n_profiles', 'n_new', 'n_with_probs')}))
for x in prim:
    if x['gap'] is not None: print(f"{x['metric']:9s} {x['label']:38s} n={x['n']:3d} gap={x['gap']*100:+5.1f}pp [{(x['lo'] or 0)*100:+5.1f},{(x['hi'] or 0)*100:+5.1f}] p={x['p']} q={x.get('q')}")
for b in bands: print(b['band'], b['n'], 'base', b['base'], 'placebo', b['placebo'])
