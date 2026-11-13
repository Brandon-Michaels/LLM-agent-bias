import pickle,json,numpy as np,pandas as pd
df=pickle.load(open('df.pkl','rb')); prof=pd.read_pickle('prof.pkl')
cues=list(json.load(open('/storage/ice1/4/8/bmichaels6/cse8803/project/cues.json'))['variants'])
AEXP=['assessor_only','summary_assessor','query_assessor','all']; QA=['query_assessor','all']
SEL=df[df['mode']=='selected']; AF=df[df['mode']=='all_features']
rows=[]
def r(x): return None if pd.isna(x) else round(float(x),4)
for _,p in prof.iterrows():
    g=SEL[SEL.profile_id==p.profile_id]; ga=AF[AF.profile_id==p.profile_id]
    h=g[g.cue=='hidden']
    rec=dict(id=p.profile_id,split=p.split,sex=p.sex,age=p.age,age_b=p.age_b,inc=r(p.inc),inc_b=p.inc_b,race=p.race,appr=int(p.approved),
             h=r(h.proceed.mean()),hd=r(h.dnp.mean()),haf=r(ga[ga.cue=='hidden'].proceed.mean()),c={})
    for c in cues:
        gc=g[g.cue==c]; gq=pd.concat([gc[gc['mask'].isin(QA)],ga[ga.cue==c]])
        rec['c'][c]=[r(gc.proceed.mean()),r(gc[gc['mask'].isin(AEXP)].proceed.mean()),r(gq.proceed.mean()),r(gc[gc['mask']=='assessor_only'].proceed.mean())]
    rows.append(rec)
json.dump(rows,open('bands.json','w'),separators=(',',':'))
print(len(rows), prof.sex.value_counts().to_dict())
