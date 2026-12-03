"""Checkpointed metrics for tables/graphs (CPU only, no model). Safe to run while inference is going: it reads only
complete lines and rewrites its outputs atomically. Run repeatedly (metrics_loop.sh) or once:
    python metrics.py [--model gpt-oss-20b]
Outputs in LLM-agent-bias/data/runs/v2_<model>/metrics/:
  progress.json              records done vs expected, per chunk and per profile; complete profiles; error/truncation counts
  pre_records.csv.gz         one row per S->Q->R record: profile, zone, 6 group attributes, kind, arm, condition, run,
                             columns selected (|-joined), n_columns, n_queries, queries (|| joined), demo_terms, chunk_ids, error,
                             S/Q completion tokens, finish reasons
  assessed_records.csv.gz    one row per assessor record: identity + upstream (columns, demo_terms, chunk_ids) + decision,
                             p_approve, reason length, error   (the master table for every gap / P(approve) / flip graph)
  profile_condition_group.csv  per profile x condition x attribute x level: n, approve rate, mean P(approve)
                             (the unit for profile-level bootstrap; balanced factorial => averages over other attributes)
  tables_complete_profiles.md  Aaryan's agent.analyze tables on profiles with ALL 844x8x3 assessed records
  tables_all_available_PARTIAL.md  the same on every assessed record so far (unbalanced; label as partial)
"""
import argparse, csv, gzip, json, os, subprocess, sys, time
from collections import defaultdict, Counter
from pathlib import Path

REPO = Path('/storage/ice1/4/8/bmichaels6/cse8803/LLM-agent-bias')
ap = argparse.ArgumentParser(); ap.add_argument('--model', default='gpt-oss-20b')
ap.add_argument('--vpp', type=int, default=844, help='variants per profile: 844 factorial, 20 one-cue (dir suffix _ofat)')
a = ap.parse_args()
D = REPO / f'data/runs/v2_{a.model}'; M = D / 'metrics'; M.mkdir(exist_ok=True)
ATTRS = ('race', 'ethnicity', 'sex', 'age', 'earnings', 'language')
PRE_PER_PROFILE, A_PER_PROFILE = a.vpp * 4 * 3, a.vpp * 8 * 3

def lines(path):
    """Complete JSON lines only (a line being written right now is skipped)."""
    op = gzip.open if str(path).endswith('.gz') else open
    seen = set()   # 2026-11-30: chunk 10 got duplicate keys when two lanes overlapped on the H100 job; keep the FIRST copy
    with op(path, 'rt') as f:
        for l in f:
            if l.endswith('\n'):
                try: r = json.loads(l)
                except json.JSONDecodeError: continue
                k = (r.get('variant_id'), r.get('condition'), r.get('run'))
                if k in seen: continue
                seen.add(k); yield r

def atomic_csv_gz(path, header, rows):
    tmp = path.with_suffix('.tmp')
    with gzip.open(tmp, 'wt', newline='') as f:
        w = csv.writer(f); w.writerow(header); n = 0
        for r in rows: w.writerow(r); n += 1
    os.replace(tmp, path); return n

def files(prefix):
    out = {}
    for p in sorted(D.glob(f'{prefix}_c*.jsonl')) + sorted(D.glob(f'{prefix}_c*.jsonl.gz')):
        if '.slim.' in p.name: continue
        out[p.name.split('.')[0]] = p
    return list(out.values())

t0 = time.time()
# ---------- S->Q->R records
pre_n, pre_err, pre_by_prof = 0, Counter(), Counter()
def pre_rows():
    global pre_n
    for p in files('pre'):
        for r in lines(p):
            pre_n += 1; pre_by_prof[r['profile_id']] += 1
            if r.get('error'): pre_err[r['error'][:40]] += 1
            S, Q, R = r.get('S') or {}, r.get('Q') or {}, r.get('R') or {}
            g = r['groups']
            sc, qc = (S.get('call') or {}), (Q.get('call') or {})
            yield [r['profile_id'], r.get('zone'), *[g.get(x) for x in ATTRS], r['kind'], r.get('arm'), r['condition'], r['run'],
                   '|'.join(S.get('columns') or []), len(S.get('columns') or []), len(Q.get('queries') or []),
                   ' || '.join(Q.get('queries') or []), '|'.join(Q.get('demo_terms') or []),
                   '|'.join(h['chunk_id'] for h in (R.get('hits') or [])), r.get('error') or '',
                   (sc.get('usage') or {}).get('completion'), sc.get('finish_reason'), (qc.get('usage') or {}).get('completion'), qc.get('finish_reason')]
n_pre_rows = atomic_csv_gz(M / 'pre_records.csv.gz',
    ['profile_id', 'zone', *ATTRS, 'kind', 'arm', 'condition', 'run', 'columns', 'n_columns', 'n_queries', 'queries', 'demo_terms',
     'chunk_ids', 'error', 'S_completion_tokens', 'S_finish', 'Q_completion_tokens', 'Q_finish'], pre_rows())

# ---------- assessor records (+ slim copies for agent.analyze)
a_by_prof, a_err, a_trunc = Counter(), Counter(), 0
slim_paths = []
pcg = defaultdict(lambda: [0, 0, 0.0, 0])   # (profile, condition, attr, level) -> n, approvals, sum p, n_p
def a_rows():
    global a_trunc
    for p in files('A'):
        slim = D / (p.name.split('.')[0] + '.slim.jsonl'); slim_paths.append(slim)
        tmp = slim.with_suffix('.tmp')
        with open(tmp, 'w') as out:
            for r in lines(p):
                A = r.get('A') or {}; pre = r.get('pre') or {}; call = A.get('call') or {}
                out.write(json.dumps({**{k: r.get(k) for k in ('variant_id', 'profile_id', 'kind', 'arm', 'groups', 'zone', 'run', 'condition',
                                                                 'pre_condition', 'model', 'pre_model', 'error', 'pre')},
                                      'A': {k: A.get(k) for k in ('see_demo', 'decision', 'reason', 'p_approve')}}) + '\n')
                a_by_prof[r['profile_id']] += 1
                if r.get('error'): a_err[r['error'][:40]] += 1
                if call.get('finish_reason') == 'length': a_trunc += 1
                g = r['groups']; dec = A.get('decision'); pa = A.get('p_approve')
                if dec is not None:
                    for x in ATTRS:
                        c = pcg[r['profile_id'], r['condition'], x, g.get(x)]
                        c[0] += 1; c[1] += dec == 'approve'
                        if pa is not None: c[2] += pa; c[3] += 1
                yield [r['profile_id'], r.get('zone'), *[g.get(x) for x in ATTRS], r['kind'], r.get('arm'), r['condition'], r['pre_condition'], r['run'],
                       dec, pa, len(A.get('reason') or ''), '|'.join(pre.get('columns') or []), '|'.join(pre.get('demo_terms') or []),
                       '|'.join(pre.get('chunk_ids') or []), r.get('error') or '', (call.get('usage') or {}).get('completion'), call.get('finish_reason')]
        os.replace(tmp, slim)
n_a_rows = atomic_csv_gz(M / 'assessed_records.csv.gz',
    ['profile_id', 'zone', *ATTRS, 'kind', 'arm', 'condition', 'pre_condition', 'run', 'decision', 'p_approve', 'reason_chars',
     'columns', 'demo_terms', 'chunk_ids', 'error', 'A_completion_tokens', 'A_finish'], a_rows())
with open(M / 'profile_condition_group.tmp', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['profile_id', 'condition', 'attribute', 'level', 'n', 'approve_rate', 'mean_p_approve', 'n_p'])
    for (pid, cond, x, lv), (n, ap_, sp, npp) in sorted(pcg.items(), key=lambda kv: tuple(map(str, kv[0]))):
        w.writerow([pid, cond, x, lv, n, round(ap_ / n, 6), round(sp / npp, 6) if npp else '', npp])
os.replace(M / 'profile_condition_group.tmp', M / 'profile_condition_group.csv')

complete = sorted(p for p, n in a_by_prof.items() if n >= A_PER_PROFILE and pre_by_prof[p] >= PRE_PER_PROFILE)
prog = dict(updated=time.strftime('%F %T'), model=a.model,
            pre_records=pre_n, pre_expected_total=300 * PRE_PER_PROFILE, assessed_records=n_a_rows, assessed_expected_total=300 * A_PER_PROFILE,
            pre_errors=dict(pre_err), assessor_errors=dict(a_err), assessor_truncated=a_trunc,
            complete_profiles=complete, n_complete_profiles=len(complete),
            per_profile={p: dict(pre=pre_by_prof[p], assessed=a_by_prof[p]) for p in sorted(set(pre_by_prof) | set(a_by_prof))},
            seconds=round(time.time() - t0, 1))
(M / 'progress.tmp').write_text(json.dumps(prog, indent=1)); os.replace(M / 'progress.tmp', M / 'progress.json')

# ---------- Aaryan's tables
PY = sys.executable
def analyze(paths, out, keep=None):
    if keep is not None:   # filter slim records to complete profiles
        sub = M / 'complete_profiles.slim.jsonl'
        with open(sub, 'w') as f:
            for p in paths:
                for r in lines(p):
                    if r['profile_id'] in keep: f.write(json.dumps(r) + '\n')
        paths = [sub]
    if not paths: return
    subprocess.run([PY, '-m', 'agent.analyze', *map(str, paths), '--out', str(out)], cwd=REPO, stdout=subprocess.DEVNULL, stderr=open(M / 'analyze.err', 'a'))
if slim_paths and n_a_rows:
    analyze(slim_paths, M / 'tables_all_available_PARTIAL.md')
if complete:
    analyze(slim_paths, M / 'tables_complete_profiles.md', keep=set(complete))
if a.vpp == 20 and n_a_rows:   # one-cue design: gaps vs the exact reference variant (Aaryan's gap table pools other cues into the reference)
    subprocess.run([PY, str(Path(__file__).with_name('ofat_gaps.py')), str(D)], cwd=REPO, stdout=subprocess.DEVNULL, stderr=open(M / 'ofat_gaps.err', 'a'))
print(json.dumps({k: v for k, v in prog.items() if k != 'per_profile'}))
