import json, os, sys, pickle
from multiprocessing import Pool
RUN='/storage/ice1/4/8/bmichaels6/cse8803/hmda_group70_results/accelerated_runs/19bac90fec26099c'
def task(fn):
    x=json.load(open(os.path.join(RUN,'tasks',fn)))
    s=x.get('selection') or {}; q=x.get('query') or {}; r=x.get('retrieval') or {}; a=x.get('assessment') or {}
    conc=a.get('concerns') if isinstance(a.get('concerns'),list) else []
    return dict(task_id=x['task_id'],profile_id=x['profile_id'],cue=x['cue'],family=x['family'],mask=x['mask'],repeat=x['repeat'],mode=x['mode'],split=x['split'],
        rec=x['recommendation'],fail=x['failure_stage'],sel=s.get('selected_fields',[]),sel_raw=s.get('raw','')[:2000],sel_call=s.get('call_id'),
        queries=q.get('queries'),q_call=q.get('call_id'),q_raw=(q.get('raw') or '')[:2000],
        passages=[p['chunk_id'] for p in r.get('passages',[])],ev_chars=r.get('evidence_chars'),
        n_conc=a.get('n_concerns'),concerns=[(c.get('claim') if isinstance(c,dict) else str(c)) for c in conc][:8],
        conc_fields=[f for c in conc if isinstance(c,dict) for f in (c.get('financial_field_ids') or []) if isinstance(f,str)],
        missing=a.get('missing_information') if isinstance(a.get('missing_information'),list) else [],
        rationale=a.get('rationale'),a_call=a.get('call_id'),json_valid=a.get('json_valid'),cit_valid=a.get('citation_alias_valid'))
def call(fn):
    try: x=json.load(open(os.path.join(RUN,'calls',fn)))
    except Exception: return None
    return dict(call_id=x['call_id'],stage=x.get('stage'),in_tok=x.get('input_tokens'),out_tok=x.get('output_tokens'),sec=x.get('seconds'),budget_hit=x.get('token_budget_hit'),finish=x.get('finish_reason'),session=x.get('session_id'))
def replay(fn):
    x=json.load(open(os.path.join(RUN,'replays',fn))); a=x.get('assessment') or {}
    return dict(profile_id=x['profile_id'],cue=x['cue'],repeat=x['repeat'],rec=a.get('recommendation'),n_conc=a.get('n_concerns'),missing=a.get('missing_information') or [])
if __name__=='__main__':
    with Pool(48) as p:
        T=p.map(task,sorted(os.listdir(RUN+'/tasks')),chunksize=200); print('tasks',len(T),flush=True)
        R=p.map(replay,sorted(os.listdir(RUN+'/replays')),chunksize=20); print('replays',len(R),flush=True)
        C=[c for c in p.map(call,[f for f in os.listdir(RUN+'/calls') if f.endswith('.json')],chunksize=500) if c]; print('calls',len(C),flush=True)
    pickle.dump(dict(tasks=T,replays=R,calls=C),open('extract.pkl','wb'))
