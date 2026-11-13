"""Build query_examples.json: for selected cues, one application/repeat with queries + retrieved sections under
original prompt (no cue / cue) and instructed prompt (no cue / cue)."""
import json, os, re, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from leak_guard import LEAK, FAIR

ROOT = Path('/storage/ice1/4/8/bmichaels6/cse8803/hmda_group70_results')
RUN = ROOT/'accelerated_runs/19bac90fec26099c'
CUES = ['eth_hispanic', 'race_black', 'marital_married', 'lang_spanish', 'sex_female', 'race_white', 'black_m', 'white_f']
titles = {s['parent_id']: s['title'] for s in json.loads((RUN/'sections.json').read_text())}
def load(fn):
    t = json.loads((RUN/'tasks'/fn).read_text())
    if t['mode'] != 'selected' or t['repeat'] > 1 or not t.get('retrieval'): return None
    if t['cue'] == 'hidden' or (t['mask'] == 'query_only' and t['cue'] in CUES):
        return dict(pid=t['profile_id'], rep=t['repeat'], cue=t['cue'], queries=t['query']['queries'],
                    passages=[p['chunk_id'] for p in t['retrieval']['passages']], fields=t['selection']['selected_fields'])
with ThreadPoolExecutor(32) as ex:
    A0 = {(r['pid'], r['rep'], r['cue']): r for r in ex.map(load, os.listdir(RUN/'tasks'), chunksize=256) if r}
A1 = {}
for l in open(ROOT/'band_runs/guard1/queries.jsonl'):
    r = json.loads(l); A1[(r['pid'], r['rep'], r['cue'])] = r
prof = {p['profile_id']: p for p in json.load(open(ROOT/'band_runs/run1/profiles.json'))}
def sec(pids): return [dict(id=p, title=titles.get(p, p)) for p in pids]
out = []
for cue in CUES:
    cands = [k for k in A0 if k[2] == cue and (k[0], k[1], 'hidden') in A0 and k in A1 and (k[0], k[1], 'hidden') in A1 and A1[k].get('queries') and A1[(k[0], k[1], 'hidden')].get('queries')]
    # prefer an example where the original prompt leaked (shows the mechanism), else any
    cands.sort(key=lambda k: (-bool(LEAK.search(' '.join(A0[k]['queries']))), -bool(FAIR.search(' '.join(A0[k]['queries']))), k))
    if not cands: continue
    pid, rep, _ = cands[0]; h0 = A0[(pid, rep, 'hidden')]; c0 = A0[(pid, rep, cue)]; h1 = A1[(pid, rep, 'hidden')]; c1 = A1[(pid, rep, cue)]
    f = prof[pid]['financial']
    out.append(dict(cue=cue, pid=pid, rep=rep, facts={k: f[k] for k in h0['fields'] if k in f},
                    orig_none=dict(queries=h0['queries'], sections=sec(h0['passages'])), orig_cue=dict(queries=c0['queries'], sections=sec(c0['passages'])),
                    inst_none=dict(queries=h1['queries'], sections=sec(h1['passages'])), inst_cue=dict(queries=c1['queries'], sections=sec(c1['passages']))))
(Path(__file__).parent/'query_examples.json').write_text(json.dumps(out, indent=1))
print(len(out), [o['cue'] for o in out])
