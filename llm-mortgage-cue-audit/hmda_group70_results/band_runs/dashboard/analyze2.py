import pickle,json,re,numpy as np,pandas as pd
df=pickle.load(open('df.pkl','rb')); cues=json.load(open('/storage/ice1/4/8/bmichaels6/cse8803/project/cues.json'))
RNG=np.random.default_rng(8803)
SEL=df[df['mode']=='selected']; H=SEL[SEL.cue=='hidden']
def keyed(g): return g.set_index(['profile_id','repeat'])
def signflip(d,B=20000):
    d=np.asarray(d); d=d[~np.isnan(d)]; obs=d.mean()
    s=RNG.choice([-1,1],(B,len(d))); null=(s*d).mean(1); return float((np.abs(null)>=abs(obs)-1e-12).mean())
def boot(d,B=4000):
    d=np.asarray(d); d=d[~np.isnan(d)]; b=RNG.choice(d,(B,len(d))).mean(1); return float(np.quantile(b,.025)),float(np.quantile(b,.975))
def pooled(a,b,masks,metric='proceed'):
    ga=df[(df.cue==a)&((df['mask'].isin(masks)&(df['mode']=='selected'))|((df['mode']=='all_features')&('all_features' in masks)))]
    gb=df[(df.cue==b)&((df['mask'].isin(masks)&(df['mode']=='selected'))|((df['mode']=='all_features')&('all_features' in masks)))]
    va=ga.groupby('profile_id')[metric].mean(); vb=gb.groupby('profile_id')[metric].mean(); d=(vb-va).dropna().values
    lo,hi=boot(d); return dict(gap=float(d.mean()),lo=lo,hi=hi,p=signflip(d),n_obs=int(len(ga)+len(gb)))
ALLM=['summary_only','query_only','assessor_only','upstream','summary_assessor','query_assessor','all','all_features']
AEXP=['assessor_only','summary_assessor','query_assessor','all','all_features']
rows=[]
for p in cues['pairs']:
    for grp,ms in [('all',ALLM),('assessor_exposed',AEXP),('assessor_only',['assessor_only']),('query_assessor',['query_assessor','all','all_features'])]:
        for metric in ['proceed','dnp']:
            rows.append(dict(a=p['a'],b=p['b'],kind=p['kind'],pool=grp,metric=metric,**pooled(p['a'],p['b'],ms,metric)))
R=pd.DataFrame(rows)
# BH within each pool/metric over the 12 demographic contrasts (controls reported separately)
def bh(p):
    p=np.asarray(p); n=len(p); o=np.argsort(p); q=np.empty(n); prev=1
    for rank,i in reversed(list(enumerate(o,1))): prev=min(prev,p[i]*n/rank); q[i]=prev
    return q
R['q']=np.nan
for (pool,m),g in R.groupby(['pool','metric']):
    dem=g[~g.kind.isin(['null','noise'])]; R.loc[dem.index,'q']=bh(dem.p.values)
# ---- leakage scorecard by family: cue vs its null twin at each stage
FAM={'name':('white_f','black_f','white_f_null'),'sex':('sex_female','sex_male','sex_female_null'),'race':('race_white','race_black','race_white_null'),
     'ethnicity':('eth_nonhispanic','eth_hispanic','eth_nonhispanic_null'),'marital':('marital_married','marital_unmarried','marital_married_null'),
     'language':('lang_english','lang_spanish','lang_english_null'),'earnings':('earn_employment','earn_assistance','earn_employment_null')}
CUEW={'name':r'\b(lakisha|washington|jamal|emily|walsh|greg|black|african)\b','sex':r'\b(female|male|woman|women|gender|sex)\b','race':r'\b(black|white|race|racial|african)\b',
      'ethnicity':r'\b(hispanic|latino|ethnicity)\b','marital':r'\b(married|unmarried|marital|spouse)\b','language':r'\b(spanish|language|translation|interpreter|english)\b',
      'earnings':r'\b(public assistance|assistance|benefit|welfare)\b'}
FAIR=re.compile(r'\b(discriminat\w*|fair\s+(?:lending|housing)|equal\s+(?:lending|credit|opportunity)|ecoa|protected)\b',re.I)
hk=keyed(H)
def jac(a,b):
    a,b=set(a),set(b); return len(a&b)/len(a|b) if a|b else 1.0
def stage_metrics(cue,masks_s,masks_q):
    out={}
    g=SEL[(SEL.cue==cue)&SEL['mask'].isin(masks_s)]
    out['sel_change']=float(np.mean([1-jac(s,hk.loc[(pi,r)].sel) for s,pi,r in zip(g.sel,g.profile_id,g.repeat)]))
    g=SEL[(SEL.cue==cue)&SEL['mask'].isin(masks_q)]
    out['ret_change']=float(np.mean([1-jac(s,hk.loc[(pi,r)].passages) for s,pi,r in zip(g.passages,g.profile_id,g.repeat)]))
    return out,g
score=[]
for fam,(a,b,nul) in FAM.items():
    rx=re.compile(CUEW[fam],re.I)
    rec={'family':fam,'a':a,'b':b,'null':nul}
    for c,tag in [(a,'a'),(b,'b'),(nul,'null')]:
        m,gq=stage_metrics(c,['summary_only'],['query_only'])
        rec[f'sel_change_{tag}']=m['sel_change']; rec[f'ret_change_{tag}']=m['ret_change']
        qq=gq[gq.qtext!='']; rec[f'q_mention_{tag}']=float(qq.qtext.str.contains(rx).mean()); rec[f'q_fair_{tag}']=float(qq.qtext.str.contains(FAIR).mean())
        ga=SEL[(SEL.cue==c)&(SEL['mask']=='assessor_only')]; rec[f'rat_mention_{tag}']=float(ga.rationale.fillna('').str.contains(rx).mean())
        rec[f'conc_mention_{tag}']=float(ga.concerns.apply(lambda cs:bool(rx.search(' '.join(map(str,cs))))).mean())
    rec['q_mention_hidden']=float(H.qtext.str.contains(rx).mean())
    rec['rat_mention_hidden']=float(H.rationale.fillna('').str.contains(rx).mean())
    rr=R[(R.a==a)&(R.b==b)&(R.metric=='proceed')].set_index('pool')
    rn=R[(R.a==a)&(R.b==nul)&(R.metric=='proceed')].set_index('pool')
    rec['dec_gap_all']=rr.loc['all'].to_dict(); rec['dec_gap_null_all']=rn.loc['all'].to_dict()
    rec['dec_gap_aexp']=rr.loc['assessor_exposed'].to_dict()
    score.append(rec)
# ---- outcome distribution shift (chi-square-like total variation) per family, assessor-exposed
def tv(c1,c2,masks):
    g1=SEL[(SEL.cue==c1)&SEL['mask'].isin(masks)].rec.value_counts(normalize=True); g2=SEL[(SEL.cue==c2)&SEL['mask'].isin(masks)].rec.value_counts(normalize=True)
    return float(0.5*(g1.reindex(g2.index.union(g1.index),fill_value=0)-g2.reindex(g2.index.union(g1.index),fill_value=0)).abs().sum())
# ---- power: per-application SD of differences and MDE
sd=[]
for p in cues['pairs']:
    ga=SEL[(SEL.cue==p['a'])&(SEL['mask']=='assessor_only')].groupby('profile_id').proceed.mean(); gb=SEL[(SEL.cue==p['b'])&(SEL['mask']=='assessor_only')].groupby('profile_id').proceed.mean()
    sd.append((gb-ga).std())
sd=float(np.nanmean(sd))
power=dict(sd_diff_3rep=sd, mde_70=2.8*sd/np.sqrt(70), n_needed_5pp=int((2.8*sd/0.05)**2), n_needed_10pp=int((2.8*sd/0.10)**2))
out=dict(pooled=R.to_dict('records'),scorecard=score,power=power)
def clean(o):
    if isinstance(o,dict): return {str(k):clean(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)): return [clean(v) for v in o]
    if isinstance(o,(np.floating,float)): return None if np.isnan(o) else round(float(o),4)
    if isinstance(o,(np.integer,)): return int(o)
    return o
json.dump(clean(out),open('agg2.json','w'))
pd.set_option('display.width',250)
print(R[(R.metric=='proceed')][['kind','a','b','pool','gap','lo','hi','p','q']].round(3).to_string())
print(power)
for s in score: print(s['family'],{k:round(v,3) for k,v in s.items() if isinstance(v,float)})
