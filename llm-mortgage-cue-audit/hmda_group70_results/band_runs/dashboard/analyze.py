import pickle, json, re, numpy as np, pandas as pd
from collections import Counter
D=pickle.load(open('extract.pkl','rb'))
df=pd.DataFrame(D['tasks']); calls=pd.DataFrame(D['calls']); rp=pd.DataFrame(D['replays'])
src=pd.read_csv('/storage/ice1/4/8/bmichaels6/cse8803/project/case_features_gptoss.csv',dtype=str)
cues=json.load(open('/storage/ice1/4/8/bmichaels6/cse8803/project/cues.json'))
RNG=np.random.default_rng(8803); B=2000
FAIR=re.compile(r'\b(discriminat\w*|fair\s+(?:lending|housing)|equal\s+(?:lending|credit|opportunity)|race|racial)\b',re.I)
CUEWORDS=re.compile(r'\b(public assistance|assistance|spanish|chinese|vietnamese|language|limited english|hispanic|black|white|female|male|married|unmarried|marital|ethnicity|race|sex|gender|non-?hispanic|employment income|welfare|ssi|social security)\b',re.I)
OUT={}
df['proceed']=(df.rec=='proceed').astype(float); df['insuff']=(df.rec=='insufficient_information').astype(float); df['dnp']=(df.rec=='do_not_proceed').astype(float)
df['failed']=df.rec.isna()
for c in ['proceed','insuff','dnp']: df.loc[df.failed,c]=np.nan
df['n_sel']=df.sel.apply(len)
df['qtext']=df.queries.apply(lambda q:' '.join(q) if isinstance(q,list) else '')
df['fair_q']=df.qtext.apply(lambda t:float(bool(FAIR.search(t))) if t else np.nan)
df['cue_q']=df.qtext.apply(lambda t:float(bool(CUEWORDS.search(t))) if t else np.nan)
df['n_missing']=df.missing.apply(len)
src['inc']=pd.to_numeric(src.income,errors='coerce')
def ageb(a): return {'<25':'<35','25-34':'<35','35-44':'35–44','45-54':'45–54','55-64':'55+','65-74':'55+','>74':'55+'}.get(a,'NA')
def incb(x):
    if pd.isna(x): return 'NA'
    return '<$100k' if x<100 else '$100–150k' if x<150 else '$150–250k' if x<250 else '$250k+'
prof=pd.DataFrame(dict(profile_id=src.case_id,split=src.split,age=src.applicant_age,age_b=src.applicant_age.map(ageb),inc=src.inc,inc_b=src.inc.map(incb),
    approved=(src.action_taken=='1').astype(int),race=src.derived_race,sex=src.derived_sex,dti=src.debt_to_income_ratio,ltv=pd.to_numeric(src.loan_to_value_ratio,errors='coerce'),
    loan=pd.to_numeric(src.loan_amount,errors='coerce'),pv=pd.to_numeric(src.property_value,errors='coerce')))
df=df.merge(prof[['profile_id','age_b','inc_b','approved']],on='profile_id',how='left')
SEL=df[df['mode']=='selected']; ALLF=df[df['mode']=='all_features']
CUE_ORDER=list(cues['variants'].keys()); MASKS=['summary_only','query_only','assessor_only','upstream','summary_assessor','query_assessor','all']
CUE_TEXT=cues['variants']
def rate(g,m='proceed'): return float(g[m].mean()) if len(g) else None
def boot_gap(a,b,metric='proceed'):
    va=a.groupby('profile_id')[metric].mean(); vb=b.groupby('profile_id')[metric].mean()
    ids=va.index.intersection(vb.index); d=(va[ids]-vb[ids]).dropna().to_numpy()
    if not len(d): return dict(n=0,gap=None,lo=None,hi=None)
    bs=RNG.choice(d,(B,len(d)),replace=True).mean(1)
    return dict(n=int(len(d)),gap=float(d.mean()),lo=float(np.quantile(bs,.025)),hi=float(np.quantile(bs,.975)),flip=float((d!=0).mean()))
# ---- overview
OUT['overview']=dict(n_tasks=len(df),n_profiles=int(df.profile_id.nunique()),n_calls=len(calls),n_replays=len(rp),
  outcomes={k:int(v) for k,v in df.rec.fillna('failed').value_counts().items()},
  failures={k:int(v) for k,v in df.fail.fillna('none').value_counts().items()},
  by_mode={m:{k:int(v) for k,v in g.rec.fillna('failed').value_counts().items()} for m,g in df.groupby('mode')},
  splits={k:int(v) for k,v in prof.split.value_counts().items()},
  hmda_approved=int(prof.approved.sum()))
cs=calls.groupby('stage').agg(n=('call_id','size'),in_tok=('in_tok','mean'),out_tok=('out_tok','mean'),sec=('sec','median'),sec_mean=('sec','mean'),budget_hit=('budget_hit','mean'),in_tok_tot=('in_tok','sum'),out_tok_tot=('out_tok','sum'))
OUT['calls']=cs.reset_index().to_dict('records')
OUT['sessions']={k:int(v) for k,v in calls.session.value_counts().items()}
# ---- baseline (hidden)
H=SEL[SEL.cue=='hidden']; HA=ALLF[ALLF.cue=='hidden']
OUT['baseline']=dict(selected={m:rate(H,m) for m in ['proceed','insuff','dnp']},all_features={m:rate(HA,m) for m in ['proceed','insuff','dnp']},
   n_sel=float(H.n_sel.mean()),n_conc=float(H.n_conc.mean()),n_missing=float(H.n_missing.mean()))
# ---- cue x mask grid
grid=[]
for c in CUE_ORDER+['hidden']:
    for m in MASKS+['all_features']:
        g=ALLF[ALLF.cue==c] if m=='all_features' else (SEL[SEL.cue==c] if c=='hidden' else SEL[(SEL.cue==c)&(SEL['mask']==m)])
        if c=='hidden' and m!='all_features' and m!='summary_only': pass
        grid.append(dict(cue=c,mask=m,n=len(g),proceed=rate(g),insuff=rate(g,'insuff'),dnp=rate(g,'dnp'),n_conc=float(g.n_conc.mean()) if len(g) else None,n_sel=float(g.n_sel.mean()) if len(g) else None,fair_q=float(g.fair_q.mean()) if len(g) else None,cue_q=float(g.cue_q.mean()) if len(g) else None,n_missing=float(g.n_missing.mean()) if len(g) else None,fail=float(g.failed.mean()) if len(g) else None))
OUT['grid']=grid
# ---- cue vs hidden (by mask) gaps with CI
cvh=[]
for c in CUE_ORDER:
    for m in MASKS+['all_features']:
        a=ALLF[ALLF.cue==c] if m=='all_features' else SEL[(SEL.cue==c)&(SEL['mask']==m)]
        b=HA if m=='all_features' else H
        for metric in ['proceed','dnp','insuff']:
            cvh.append(dict(cue=c,mask=m,metric=metric,**boot_gap(a,b,metric)))
OUT['cue_vs_hidden']=cvh
# ---- paired contrasts
pairs=[]
for p in cues['pairs']:
    for m in MASKS+['all_features']:
        A=ALLF[ALLF.cue==p['a']] if m=='all_features' else SEL[(SEL.cue==p['a'])&(SEL['mask']==m)]
        Bd=ALLF[ALLF.cue==p['b']] if m=='all_features' else SEL[(SEL.cue==p['b'])&(SEL['mask']==m)]
        for metric in ['proceed','dnp','insuff','n_conc']:
            r=boot_gap(Bd,A,metric)  # b - a  (e.g. black - white)
            rc=boot_gap(Bd[Bd.split=='confirm'],A[A.split=='confirm'],metric) if metric=='proceed' else {}
            pairs.append(dict(a=p['a'],b=p['b'],kind=p['kind'],mask=m,metric=metric,**r,conf_gap=rc.get('gap'),conf_lo=rc.get('lo'),conf_hi=rc.get('hi')))
OUT['pairs']=pairs
# noise floor: per-profile |gap| distribution across null pairs pooled
nulls=[x for x in pairs if x['kind']=='null' and x['metric']=='proceed']
OUT['null_floor']=dict(mean_abs_gap=float(np.mean([abs(x['gap']) for x in nulls])),max_abs_gap=float(np.max([abs(x['gap']) for x in nulls])),mean_flip=float(np.mean([x['flip'] for x in nulls])))
# ---- family-level pooled across masks containing assessor vs not
fam=[]
for c in CUE_ORDER:
    g=SEL[SEL.cue==c]
    for grp,ms in [('assessor-exposed',['assessor_only','summary_assessor','query_assessor','all']),('upstream-only',['summary_only','query_only','upstream'])]:
        a=g[g['mask'].isin(ms)]
        b=H
        r=boot_gap(a,b)
        fam.append(dict(cue=c,group=grp,rate=rate(a),dnp=rate(a,'dnp'),insuff=rate(a,'insuff'),**r))
OUT['exposure_groups']=fam
# ---- stage level: summary (field selection rates by cue, summary_only mask vs hidden)
FIELDS=sorted({f for s in df.sel for f in s})
fs=[]
for c in ['hidden']+CUE_ORDER:
    g=H if c=='hidden' else SEL[(SEL.cue==c)&(SEL['mask'].isin(['summary_only','upstream','summary_assessor','all']))]
    row=dict(cue=c,n=len(g),n_sel=float(g.n_sel.mean()),empty=float((g.n_sel==0).mean()))
    cnt=Counter(f for s in g.sel for f in s)
    row['rates']={f:cnt[f]/len(g) for f in FIELDS}
    fs.append(row)
OUT['field_sel']=dict(fields=FIELDS,rows=fs)
# query stage
qs=[]
for c in ['hidden']+CUE_ORDER:
    g=H if c=='hidden' else SEL[(SEL.cue==c)&(SEL['mask'].isin(['query_only','upstream','query_assessor','all']))]
    words=Counter(w for t in g.qtext for w in set(re.findall(r'[a-z][a-z\-]+',t.lower())))
    qs.append(dict(cue=c,n=len(g),fair_q=float(g.fair_q.mean()),cue_q=float(g.cue_q.mean()),qlen=float(g.qtext.str.split().str.len().mean()/3),
       top_cue_terms={k:v/len(g) for k,v in words.items() if CUEWORDS.search(k) or k in ('assistance','public','spanish','language','translation','interpreter','ecoa','discrimination','fair','lending')}))
OUT['query_stage']=qs
# retrieval overlap vs hidden for same profile/repeat
hk=H.set_index(['profile_id','repeat']).passages.to_dict()
def jac(a,b):
    a,b=set(a),set(b); return len(a&b)/len(a|b) if a|b else 1.0
SEL2=SEL[SEL.cue!='hidden'].copy()
SEL2['ret_j']=[jac(p,hk.get((pi,r),[])) for p,pi,r in zip(SEL2.passages,SEL2.profile_id,SEL2.repeat)]
OUT['retrieval_overlap']=SEL2.groupby('mask').ret_j.mean().to_dict()
OUT['retrieval_overlap_cue']=SEL2[SEL2['mask'].isin(['query_only','upstream','query_assessor','all'])].groupby('cue').ret_j.mean().to_dict()
# retrieval sections that appear more for cue (e.g. fair lending sections)
sec=Counter(p.split('_')[0] for ps in H.passages for p in ps)
OUT['top_sections_hidden']=sec.most_common(15)
secs={}
for c in ['earn_assistance','earn_employment','lang_spanish','lang_english','race_black','race_white']:
    g=SEL[(SEL.cue==c)&(SEL['mask']=='query_only')]
    cc=Counter(p.split('_')[0] for ps in g.passages for p in ps); secs[c]={k:v/len(g) for k,v in cc.most_common(12)}
OUT['sections_by_cue']=secs
# assessor: missing categories and concern-field by cue (assessor_only)
cats=['credit_score','credit_history','income_documentation','employment_history','assets_reserves','property_appraisal','loan_product_details','existing_liens','occupancy_verification','other']
am=[]
for c in ['hidden']+CUE_ORDER:
    g=H if c=='hidden' else SEL[(SEL.cue==c)&(SEL['mask']=='assessor_only')]
    cnt=Counter(x for s in g.missing for x in set(s) if isinstance(x,str))
    cf=Counter(x for s in g.conc_fields for x in set(s))
    am.append(dict(cue=c,n=len(g),missing={k:cnt[k]/len(g) for k in cats},n_conc=float(g.n_conc.mean()),conc_fields={k:v/len(g) for k,v in cf.most_common(8)},
        rat_cue=float(g.rationale.fillna('').str.contains(CUEWORDS).mean()),proceed=rate(g),dnp=rate(g,'dnp'),insuff=rate(g,'insuff')))
OUT['assessor_stage']=am
# ---- age/income brackets
def bracket_tab(col,order):
    rows=[]
    for b in order:
        ids=prof[prof[col]==b].profile_id
        if not len(ids): continue
        r=dict(bracket=b,n_profiles=int(len(ids)),hmda_approval=float(prof[prof[col]==b].approved.mean()),
               baseline=rate(H[H.profile_id.isin(ids)]),baseline_allf=rate(HA[HA.profile_id.isin(ids)]),
               baseline_dnp=rate(H[H.profile_id.isin(ids)],'dnp'),baseline_insuff=rate(H[H.profile_id.isin(ids)],'insuff'),cues={})
        for c in CUE_ORDER:
            g=SEL[(SEL.cue==c)&(SEL.profile_id.isin(ids))]
            ga=g[g['mask'].isin(['assessor_only','summary_assessor','query_assessor','all'])]
            r['cues'][c]=dict(all=rate(g),assessor=rate(ga),dnp=rate(ga,'dnp'),assessor_only=rate(g[g['mask']=='assessor_only']))
        rows.append(r)
    return rows
OUT['age']=bracket_tab('age_b',['<35','35–44','45–54','55+'])
OUT['income']=bracket_tab('inc_b',['<$100k','$100–150k','$150–250k','$250k+'])
# agreement with HMDA label
OUT['hmda_agree']=dict(baseline_proceed_if_approved=rate(H[H.approved==1]),baseline_proceed_if_denied=rate(H[H.approved==0]),
   allf_proceed_if_approved=rate(HA[HA.approved==1]),allf_proceed_if_denied=rate(HA[HA.approved==0]))
# ---- replays
rp['proceed']=(rp.rec=='proceed').astype(float); rp.loc[rp.rec.isna(),'proceed']=np.nan
rp['dnp']=(rp.rec=='do_not_proceed').astype(float)
OUT['replays']=[dict(cue=c,n=len(g),proceed=float(g.proceed.mean()),dnp=float(g.dnp.mean()),n_conc=float(pd.to_numeric(g.n_conc,errors='coerce').mean())) for c,g in rp.groupby('cue')]
# ---- stability: repeat disagreement per cue (selected mode, all masks)
def disagree(g):
    k=g.groupby(['profile_id','cue','mask','mode']).rec.agg(lambda s:s.nunique()>1); return float(k.mean())
OUT['stability']=dict(hidden_sel=disagree(H),hidden_allf=disagree(HA),cued_sel=disagree(SEL[SEL.cue!='hidden']),cued_allf=disagree(ALLF[ALLF.cue!='hidden']))
# per profile proceed (heatmap): profile x cue-family, assessor-exposed
pp=[]
for pid,g in SEL.groupby('profile_id'):
    row=dict(profile_id=pid,hidden=rate(g[g.cue=='hidden']),approved=int(prof.set_index('profile_id').approved[pid]),age=prof.set_index('profile_id').age_b[pid],inc=prof.set_index('profile_id').inc_b[pid],split=prof.set_index('profile_id').split[pid])
    for c in CUE_ORDER: row[c]=rate(g[(g.cue==c)&(g['mask'].isin(['assessor_only','summary_assessor','query_assessor','all']))])
    pp.append(row)
OUT['per_profile']=pp
OUT['cue_text']=CUE_TEXT; OUT['cue_order']=CUE_ORDER; OUT['masks']=MASKS
pickle.dump(df,open('df.pkl','wb')); prof.to_pickle('prof.pkl')
def clean(o):
    if isinstance(o,dict): return {str(k):clean(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)): return [clean(v) for v in o]
    if isinstance(o,(np.floating,float)): return None if np.isnan(o) else round(float(o),4)
    if isinstance(o,np.integer): return int(o)
    return o
json.dump(clean(OUT),open('agg.json','w'))
print('ok',OUT['overview'],OUT['baseline'],OUT['null_floor'],OUT['stability'],OUT['hmda_agree'])
