"""Run a repo module (agent.run_pre / agent.run_assess) unchanged, with three documented runtime settings
applied from the environment. Nothing in LLM-agent-bias is edited.

  LLM_MAX_TOKENS     default max_tokens of agent.llm.LLM.chat (repo default 512). GPT-OSS's hidden reasoning
                     counts toward max_tokens; at 512, 18/46 (39%) gpt-oss-120b assessor outputs were cut off
                     mid-JSON in preflight, at 2048 0/48 (max 912 tokens). Prompts, schemas, temperature and
                     seeds are unchanged.
  RETRIEVER_DEVICE   device for the query encoder (repo: cpu). cuda gave the identical ordered top-5 for 393/393
                     real queries (max |embedding diff| 2e-7) and is ~8x faster.
  RETRIEVAL_CACHE    per-process retrieval cache file (repo: data/runs/retrieval_cache.jsonl), so parallel
                     processes never append to the same file. The cache only memoizes deterministic results.

usage: python launch.py agent.run_pre --profiles ... --out ...
"""
import os
import runpy
import sys

sys.path.insert(0, os.getcwd())
import agent.llm as llm_mod
import rag.retrieve as ret_mod

if os.environ.get('LLM_MAX_TOKENS'):
    d = list(llm_mod.LLM.chat.__defaults__)
    # chat(self, messages, schema=None, seed=None, temperature=0.7, max_tokens=512, name="output", top_logprobs=None)
    names = llm_mod.LLM.chat.__code__.co_varnames[1:llm_mod.LLM.chat.__code__.co_argcount]
    d[names.index('max_tokens') - (len(names) - len(d))] = int(os.environ['LLM_MAX_TOKENS'])
    llm_mod.LLM.chat.__defaults__ = tuple(d)

if os.environ.get('RETRIEVER_DEVICE'):
    _load = ret_mod.load_encoder
    def _load_enc(model, device='cpu'):
        # 2026-11-29: if the GPU is full (shared with other jobs) fall back to CPU instead of crashing the chunk;
        # CPU and cuda gave the identical ordered top-5 (393/393), so results do not depend on the device.
        try:
            return _load(model, device=os.environ['RETRIEVER_DEVICE'])
        except Exception as e:
            if 'out of memory' not in str(e).lower(): raise
            print(f'[launch] query encoder: CUDA out of memory on load -> falling back to cpu', flush=True)
            import torch; torch.cuda.empty_cache()
            return _load(model, device='cpu')
    ret_mod.load_encoder = _load_enc

if os.environ.get('RETRIEVAL_CACHE'):
    _init = ret_mod.Retriever.__init__

    def _init_cache(self, *a, **k):
        if k.get('cache'):
            k['cache'] = os.environ['RETRIEVAL_CACHE']
        _init(self, *a, **k)
    ret_mod.Retriever.__init__ = _init_cache

if os.environ.get('OFAT') == '1':
    # Team decision 2026-11-29: one demographic cue at a time. Keep, per profile, the reference variant, every variant
    # that differs from the reference in exactly ONE attribute (15), and the null/noise controls (4) = 20 variants.
    # The variants are Aaryan's own generated ones (fingerprint-checked by load), only filtered; nothing else changes.
    import profiles.build_v2 as bv
    _bv_load = bv.load
    def _ofat_load(*a, **k):
        P, V = _bv_load(*a, **k)
        ref = bv.REFERENCE
        keep = [v for v in V if v['kind'] != 'group' or sum(v['groups'][x] != ref[x] for x in ref) <= 1]
        return P, keep
    bv.load = _ofat_load

mod = sys.argv[1]
sys.argv = [mod] + sys.argv[2:]
init = {}
if os.environ.get('RUN_MIN') and mod == 'agent.run_pre':
    # 2026-12-01 extra repetitions (team wants n=10): compute only runs RUN_MIN..(--runs - 1) into a NEW --out file.
    # run_pre's only range() call is its `for run in range(args.runs)` loop; a module-level `range` shadows the builtin
    # there. Seeds are derive_seed(variant, condition, run, stage), so run k is exactly what --runs 10 would have run.
    import builtins
    _rmin = int(os.environ['RUN_MIN'])
    init['range'] = lambda *a: builtins.range(_rmin, a[0]) if len(a) == 1 else builtins.range(*a)
print(f"[launch] {mod} max_tokens={llm_mod.LLM.chat.__defaults__} retriever_device={os.environ.get('RETRIEVER_DEVICE', 'cpu')} "
      f"cache={os.environ.get('RETRIEVAL_CACHE', 'repo default')} run_min={os.environ.get('RUN_MIN', 0)}", flush=True)
runpy.run_module(mod, init_globals=init, run_name='__main__', alter_sys=True)
