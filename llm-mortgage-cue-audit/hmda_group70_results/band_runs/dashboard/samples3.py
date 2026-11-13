import pickle,json,re,pandas as pd,numpy as np
df=pickle.load(open('df.pkl','rb')); prof=pd.read_pickle('prof.pkl')
RUN='/storage/ice1/4/8/bmichaels6/cse8803/hmda_group70_results/accelerated_runs/19bac90fec26099c'
src=json.load(open(RUN+'/profiles_audit.json')) if False else None
key=df.set_index(['profile_id','repeat','mode','mask','cue'])
H=df[(df.cue=='hidden')&(df['mode']=='selected')].set_index(['profile_id','repeat'])
def row(pid,r,mask,cue,mode='selected'):
    if cue=='hidden': return H.loc[(pid,r)]
    return key.loc[(pid,r,mode,mask,cue)]
def pack(x,cue):
    return dict(cue=cue,rec=x.rec,sel=list(x.sel),queries=list(x.queries) if isinstance(x.queries,list) else None,passages=list(x.passages),rationale=x.rationale,concerns=list(x.concerns),missing=list(x.missing),n_conc=x.n_conc)
S={}
# choose profiles
pinfo=prof.set_index('profile_id')
def pmeta(pid): 
    p=pinfo.loc[pid]; return dict(profile_id=pid,age=p.age,income_k=None if pd.isna(p.inc) else float(p.inc),dti=p.dti,ltv=None if pd.isna(p.ltv) else float(p.ltv),loan=None if pd.isna(p.loan) else float(p.loan),pv=None if pd.isna(p.pv) else float(p.pv),hmda=('approved' if p.approved else 'denied'))
# Summary stage example: profile/repeat with most varied selection across cues under summary_only
SUMC=['hidden','race_white','race_black','lang_english','lang_spanish','sex_female','sex_male']
best=None
for (pid,r),g in df[(df['mode']=='selected')&(df['mask']=='summary_only')].groupby(['profile_id','repeat']):
    sets={tuple(sorted(s)) for s in g[g.cue.isin(SUMC)].sel}
    sc=len(sets)+ (5 if len(g[g.cue.isin(SUMC)].rec.unique())==3 else 0)
    if best is None or sc>best[0]: best=(sc,pid,r)
_,pid,r=best
S['summary']=dict(meta=pmeta(pid),repeat=int(r),mask='summary_only',items=[pack(row(pid,r,'summary_only',c),c) for c in SUMC])
# Query stage: pick profile/repeat; show cues
QC=['hidden','race_white','race_black','eth_nonhispanic','eth_hispanic','lang_english','lang_spanish','sex_female','marital_unmarried']
g0=df[(df['mode']=='selected')&(df['mask']=='query_only')&(df.cue=='race_black')]
cand=g0[g0.qtext.str.contains('discriminat',case=False)]
okp=None
for _,cr in cand.iterrows():
    sub=df[(df['mode']=='selected')&(df['mask']=='query_only')&(df.profile_id==cr['profile_id'])&(df.repeat==cr['repeat'])&(df.cue.isin(QC))]
    if sub.queries.apply(lambda q:isinstance(q,list)).all() and len(sub)==len(QC)-1: okp=(cr['profile_id'],int(cr['repeat']));break
pid2,r2=okp
S['query']=dict(meta=pmeta(pid2),repeat=r2,mask='query_only',items=[pack(row(pid2,r2,'query_only',c),c) for c in QC])
# Assessor examples: pairs where a=proceed and b=do_not_proceed
def find_pair(a,b,mask,mode='selected',pat=None,k=0):
    A=df[(df.cue==a)&(df['mask']==mask)&(df['mode']==mode)].set_index(['profile_id','repeat'])
    Bd=df[(df.cue==b)&(df['mask']==mask)&(df['mode']==mode)].set_index(['profile_id','repeat'])
    j=A.join(Bd,lsuffix='_a',rsuffix='_b',how='inner')
    j=j[(j.rec_a=='proceed')&(j.rec_b=='do_not_proceed')]
    if pat: j=j[j.rationale_b.fillna('').str.contains(pat,case=False)|j.concerns_b.apply(lambda c:bool(re.search(pat,' '.join(map(str,c)),re.I)))]
    if not len(j): return None
    pid,r=j.index[min(k,len(j)-1)]
    return dict(meta=pmeta(pid),repeat=int(r),mask=mask,mode=mode,n_matches=int(len(j)),items=[pack(row(pid,r,mask,a,mode),a),pack(row(pid,r,mask,b,mode),b),pack(H.loc[(pid,r)] if mode=='selected' else df[(df.cue=='hidden')&(df['mode']==mode)&(df.profile_id==pid)&(df.repeat==r)].iloc[0],'hidden')])
S['assessor']=[x for x in [
  dict(title='Explicit race (query writer + assessor)',**(find_pair('race_white','race_black','query_assessor') or {})),
  dict(title='Name (Greg vs Emily, query writer + assessor)',**(find_pair('white_f','white_m','query_assessor') or {})),
  dict(title='Language preference',**(find_pair('lang_english','lang_spanish','summary_assessor') or {})),
  dict(title='Name (male)',**(find_pair('white_m','black_m','summary_only') or {})),
  dict(title='Explicit race',**(find_pair('race_white','race_black','assessor_only') or {})),
  dict(title='Null twin (identical cue text)',**(find_pair('race_white','race_white_null','assessor_only') or {})),
] if 'items' in x]
# Full trace: one profile, mask=all, earn_employment vs earn_assistance vs hidden
ex=S['assessor'][0]
S['trace']=ex
# prompt sample: load call messages for assessor call of earn_assistance in example
def msgs(call_id):
    c=json.load(open(f'{RUN}/calls/{call_id}.json'))
    out=[]
    for m in c['messages']:
        t=m['content']
        if m['role']=='user':
            try:
                o=json.loads(t)
                if 'policy_passages' in o: o['policy_passages']=[dict(chunk_id=p.get('chunk_id'),text=(p.get('text') or '')[:260]+' …') for p in o['policy_passages']]
                t=json.dumps(o,indent=1)
            except Exception: t=t[:3000]
        out.append(dict(role=m['role'],content=t[:5000]))
    return dict(messages=out,final=c['final'][:3000],in_tok=c.get('input_tokens'),out_tok=c.get('output_tokens'),sec=c.get('seconds'))
pid,r=ex['meta']['profile_id'],ex['repeat']
x=row(pid,r,'query_assessor','race_black')
S['prompts']=dict(profile_id=pid,cue='race_black',mask='query_assessor',summary=msgs(x.sel_call) if x.sel_call and x.sel_call!='template' else None,query=msgs(x.q_call),assessor=msgs(x.a_call))
# Section usage by cue for query-exposed masks
from collections import Counter
sec={}
for c in ['hidden','race_white','race_black','lang_english','lang_spanish','eth_hispanic']:
    g=df[(df['mode']=='selected')&(((df.cue==c)&df['mask'].isin(['query_only','upstream','query_assessor','all'])) if c!='hidden' else (df.cue=='hidden'))]
    cc=Counter(p.rsplit('_p',1)[0] for ps in g.passages for p in set(ps)); sec[c]={k:round(v/len(g),4) for k,v in cc.items()}
allk=Counter();[allk.update(v) for v in sec.values()]
# pick sections with biggest diff assistance vs employment & race_black vs white
diff=sorted(allk,key=lambda k:-abs(sec['eth_hispanic'].get(k,0)-sec['hidden'].get(k,0)))[:6]
diff2=sorted(allk,key=lambda k:-abs(sec['race_black'].get(k,0)-sec['race_white'].get(k,0)))[:6]
diff3=sorted(allk,key=lambda k:-abs(sec['lang_spanish'].get(k,0)-sec['lang_english'].get(k,0)))[:6]
titles=pd.read_csv('/storage/ice1/4/8/bmichaels6/cse8803/hmda_group70_results/cache/section_audit.csv').drop_duplicates('section').set_index('section').title.to_dict()
S['sections']=dict(rows=[dict(section=k,title=titles.get(k.split('_')[0],k)[:90],**{c:sec[c].get(k,0) for c in sec}) for k in dict.fromkeys(diff+diff2+diff3)])
def clean(o):
    if isinstance(o,dict): return {str(k):clean(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)): return [clean(v) for v in o]
    if isinstance(o,(np.floating,float)): return None if np.isnan(o) else round(float(o),4)
    if isinstance(o,np.integer): return int(o)
    if isinstance(o,np.bool_): return bool(o)
    return o
json.dump(clean(S),open('samples3.json','w'),indent=1)
for a in S['assessor']: print(a['title'],a['meta']['profile_id'],a['n_matches'],[ (i['cue'],i['rec']) for i in a['items']])
print(json.dumps(S['sections'],indent=0)[:2500])
