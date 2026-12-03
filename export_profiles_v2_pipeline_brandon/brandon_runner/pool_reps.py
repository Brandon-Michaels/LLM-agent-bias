"""Pool runs 0-2 (v2_<m>_ofat) with the extra repetitions (v2_<m>_ofat_run<k>, SEALED chunks only) into
data/runs/v2_<m>_ofat_pooled/ as SYMLINKS (no data copied or changed), then run ofat_gaps.py on it.
usage: python pool_reps.py gpt-oss-20b   -> pooled/metrics/{ofat_gaps.md, ofat_profile_gaps.csv.gz, ...} + pooled/RUNS.json"""
import json, subprocess, sys
from pathlib import Path
R = Path('/storage/ice1/4/8/bmichaels6/cse8803/LLM-agent-bias/data/runs'); TR = Path(__file__).parent
m = sys.argv[1]; P = R / f'v2_{m}_ofat_pooled'; P.mkdir(exist_ok=True)
for old in P.glob('A_c*.slim.jsonl'): old.unlink()          # only our own symlinks live here
runs = {}
for c in range(15):
    n = f'{c:03d}'; have = []
    src = R / f'v2_{m}_ofat' / f'A_c{n}.slim.jsonl'
    if (R / f'v2_{m}_ofat' / f'DONE_c{n}').exists(): (P / f'A_c{n}_r012.slim.jsonl').symlink_to(src); have += [0, 1, 2]
    for k in range(3, 10):
        d = R / f'v2_{m}_ofat_run{k}'
        if (d / f'DONE_c{n}').exists():
            (P / f'A_c{n}_r{k}.slim.jsonl').symlink_to(d / f'A_c{n}.slim.jsonl'); have.append(k)
    runs[n] = have
json.dump(runs, open(P / 'RUNS.json', 'w'), indent=0)
subprocess.run([sys.executable, str(TR / 'ofat_gaps.py'), str(P)], check=True)
print(m, {k: len(v) for k, v in runs.items()})
