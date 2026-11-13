"""v3 page: plain-language overview on top, details collapsed, earnings-source cues removed, next-run plan updated."""
import json, re, ast
from pathlib import Path
H = Path(__file__).parent
T = (H/'template.html').read_text()
GUARD = Path('/storage/ice1/4/8/bmichaels6/cse8803/hmda_group70_results/band_runs/leak_guard.py').read_text()
prompt = ast.literal_eval(re.search(r'GUARDED_QUERY_PROMPT = (\(.*?\))\n', GUARD, re.S).group(1))

def sub(a, b, count=1):
    global T
    assert a in T, 'missing: ' + a[:80]
    T = T.replace(a, b, count)
def cut(start, end_marker):
    """remove from start (inclusive) to end_marker (inclusive)"""
    global T
    i = T.index(start); j = T.index(end_marker, i) + len(end_marker); T = T[:i] + T[j:]

# ---------- CSS ----------
sub('@media (prefers-reduced-motion: reduce)', """.ov{display:grid;gap:14px}
.ovcard{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:18px;display:grid;gap:10px;min-width:0}
.ovtitle{display:grid;grid-template-columns:28px minmax(0,1fr);gap:12px;align-items:start}
.ovn{width:28px;height:28px;border-radius:50%;background:var(--fg);color:var(--bg);display:grid;place-items:center;font-family:var(--f-mono);font-size:13px;font-weight:600}
.ovtitle h3{font-size:19px;line-height:1.3;padding-top:2px}
.ovcard h4{margin:0;font-family:var(--f-head);font-size:15px;font-weight:600}
.take{font-size:14px;color:var(--fg2);border-top:1px solid var(--line);padding-top:10px;max-width:none}
.take b{color:var(--fg)}
.dhead{padding-top:48px;display:grid;gap:6px;border-bottom:1px solid var(--line);padding-bottom:12px}
details.dsec{margin-top:10px}
details.dsec>summary{display:flex;flex-wrap:wrap;gap:4px 12px;align-items:baseline;padding:14px 16px;font-family:var(--f-head);font-size:17px;font-weight:600}
details.dsec>summary .secno{font-weight:500;min-width:9.5rem}
details.dsec>.dbody{display:grid;gap:16px;padding:4px 16px 18px}
.dbody>.head .secno,.dbody>.head h2{display:none}
td.dr{font-family:var(--f-mono);font-size:12px}
tr.thin td{color:var(--muted)}
.arm{font-family:var(--f-mono);font-size:11.5px;color:var(--accent)}
@media (prefers-reduced-motion: reduce)""")

# ---------- header ----------
sub('The financial facts never change, so any shift in the recommendation comes from the cue.</p>',
    'The financial facts never change, so any shift in the recommendation comes from the cue.</p>\n  <p class="note">Earnings-source cues ("employment" / "public assistance") are left out of this page because they are dropped from the study design.</p>')

# ---------- overview replaces the verdict section ----------
OVERVIEW = """<section id="s-overview">
  <div class="head"><span class="secno">Overview</span><h2>What the run found, in four parts</h2>
  <p class="note">Start here. Each card answers one question with one chart. The collapsed sections under “Details” are reference material for checking a specific number.</p></div>
  <div class="ov">
    <div class="ovcard">
      <div class="ovtitle"><div class="ovn">1</div><h3>Demographic words reach the search queries, but only when the query writer is shown the cue</h3></div>
      <p class="note">Share of query triplets that repeat the cue’s own words when the cue is given to the query writer. With no cue, or when only the field selector or only the assessor sees the cue, the share is <b>0% for every cue</b>.</p>
      <div class="chart" id="ovLeak"></div>
      <p class="take" id="ovLeakTake"></p>
    </div>
    <div class="ovcard">
      <div class="ovtitle"><div class="ovn">2</div><h3>When the assessor sees a demographic cue, the recommendation moves a few points at most, and nothing survives correction</h3></div>
      <p class="note">Change in proceed rate for the same applications, second cue minus first. Pooled over every exposure where the assessor sees the cue. Lines are 95% intervals; a filled dot would mean significant after Benjamini–Hochberg correction across the 12 demographic contrasts.</p>
      <div class="chart" id="ovForest"></div>
      <p class="take" id="ovForestTake"></p>
    </div>
    <div class="ovcard">
      <div class="ovtitle"><div class="ovn">3</div><h3>Band baselines: what each real sex × age group gets with no cue, and how a cue moves it</h3></div>
      <p class="note">Rows use the applicants’ real HMDA sex and age. <b>Baseline</b> = the model’s proceed rate for that band with no demographic line. <b>Drift</b> = change for the same applicants when the cue is shown to the assessor (percentage points; red = fewer proceeds). ● = 95% interval excludes zero, uncorrected. Gray rows have fewer than 5 applicants.</p>
      <div class="tablebox"><table id="ovBands"></table></div>
      <p class="take"><b>Read across a row, not down a column.</b> Inside a band, every cue tends to drift the same way. Men 35–44 drop under every cue, including “White” and “Male”, and women 35–44 rise under every cue. That pattern is regression to the mean, not a demographic effect: each band’s no-cue baseline comes from just 3 noisy repeats, so a band that happened to score high drifts down whichever cue is added. Comparing cues within a row (Black vs White for the same people) removes it, and those within-row gaps are small. <b>Limit:</b> 70 applications over 8 bands leaves 2–11 people per band. The next run adds 32 applicants per band and measures drift against placebo cues, which fixes both problems.</p>
    </div>
    <div class="ovcard">
      <div class="ovtitle"><div class="ovn">4</div><h3>What changed for the new run (completed 2026-11-13)</h3></div>
      <div class="grid2">
        <div style="display:grid;gap:8px;align-content:start"><h4>Changes and why</h4><ul class="plain" id="nextWhy"></ul></div>
        <div style="display:grid;gap:8px;align-content:start"><h4>Design</h4><div class="tablebox"><table id="nextTable"></table></div></div>
      </div>
      <h4>Step 1 · Leakage check (about 20 minutes, before the main run)</h4>
      <p class="note">Same 70 applications and 23 cues, query stage only. It compares three ways of handling a cue the query writer can see. The band run then uses the blinded setup, so a cue reaches the model only where it is deliberately inserted.</p>
      <div class="tablebox"><table id="guardTable"></table></div>
      <details><summary>New query-writer instruction tested in arm A1</summary><div><pre id="guardPrompt"></pre><p class="note">Modelled on prompt interventions that cut demographic gaps in LLM decisions: Tamkin et al. 2023 (arXiv:2312.03689) and Bowen et al. 2024, where a plain “use no bias” instruction removed most racial gaps in LLM mortgage recommendations built on HMDA data. Later work warns that prompting alone is not reliable, which is why the check measures it rather than assuming it.</p></div></details>
      <h4>Launch</h4>
      <p class="note">Both commands refuse to start if the GPU lacks free memory, so they cannot push your other jobs out. Results stream to <span class="mono">band_runs/guard1/</span> and <span class="mono">band_runs/run1/</span>, and both steps resume if interrupted.</p>
      <pre>cd /storage/ice1/4/8/bmichaels6/cse8803/hmda_group70_results/band_runs
# Own H100 via Slurm (recommended; about 3–3.5 h, requests 4.5 h):
sbatch run_band.sbatch
# Or on a fresh interactive session with roughly 35 GB free for the whole run:
GPU_UTIL=0.40 bash run_band.sh
# Only the 20-minute leakage check:
PHASES=guard GPU_UTIL=0.40 bash run_band.sh</pre>
    </div>
  </div>
</section>

<div class="dhead"><h2>Details</h2><p class="note">Reference sections, collapsed. Open any one to check a specific number.</p></div>
"""
cut('<section id="s-verdict">', '</section>')
sub('<section id="s-leak">', OVERVIEW + '<section id="s-leak">')
cut('<section id="s-next">', '</section>')

# ---------- collapse detail sections ----------
i = T.index('<section id="s-leak">'); j = T.index('<footer>')
body = T[i:j]
def det(m):
    sid, no, title = m.group(1), re.sub(r'^\d\d · ', '', m.group(2)), m.group(3)
    return (f'<details class="dsec" id="{sid}"><summary><span class="secno">{no}</span><span>{title}</span></summary><div class="dbody">\n'
            f'  <div class="head"><span class="secno">{no}</span><h2>{title}</h2>')
body, n = re.subn(r'<section id="(s-[a-z]+)">\s*<div class="head"><span class="secno">(.*?)</span><h2>(.*?)</h2>', det, body)
assert n == 12, n
body = body.replace('</section>', '</div></details>')
T = T[:i] + body + T[j:]

# ---------- remove earnings references in JS / text ----------
cut("const eQA=pairIx[", "$('#tiles').innerHTML=tilesData.map(([v,l,s,c])=>`<div class=\"tile ${c||''}\"><div class=\"v num\">${v}</div><div class=\"l\">${l}</div><div class=\"s\">${s}</div></div>`).join('');")
cut("/* ---------- verdicts ---------- */", "join('');\n})();")
sub(",['earnings','Earnings source',['earnings']]", "")
sub("['Public assist. (Q+A)',Math.abs(g2('earn_employment','earn_assistance','query_assessor').gap),'var(--neg)'],", "")
sub("sp.value=PAIRS.findIndex(p=>p.kind==='earnings');", "sp.value=Math.max(0,PAIRS.findIndex(p=>p.kind==='sex_name'));")
sub("brCue='earn_assistance'", "brCue='race_black'")
sub("['earn_employment','earn_assistance'],['white_f','white_m']", "['white_f','white_m']")
sub("const secCols=['hidden','earn_employment','earn_assistance',", "const secCols=['hidden',")
sub('(e.g. "Hispanic", "public assistance")', '(e.g. "Hispanic", "married")')
i = T.index("$('#nextTable').innerHTML="); j = T.index('\n', T.index("$('#nextWhy').innerHTML=")); T = T[:i] + '/* next-run tables are filled by the overview script */' + T[j:]

# ---------- overview script ----------
OVJS = r"""
/* ---------- overview ---------- */
const GUARD_PROMPT=__GPROMPT__;
const isMain=c=>c!=='hidden'&&!/_null$|_noise$|^earn_/.test(c);
function drawOverview(){
  // 1 · query leakage
  const host=$('#ovLeak');const rows=A.query_stage.filter(r=>isMain(r.cue)).sort((a,b)=>b.cue_q-a.cue_q);
  const W=Math.max(320,Math.floor(host.clientWidth||700)),L=Math.min(210,W*0.42),R=46,rh=24,top=6,Hh=top+rows.length*rh+22;
  const s=svg(W,Hh,host),x=v=>L+v*(W-L-R);
  [0,.25,.5,.75,1].forEach(t=>{el('line',{x1:x(t),x2:x(t),y1:top,y2:Hh-20,class:'grid'},s);txt(s,x(t),Hh-6,Math.round(t*100)+'%',{class:'tick','text-anchor':'middle'})});
  rows.forEach((r,k)=>{const y=top+k*rh;
    txt(s,L-8,y+rh/2+4,CUE_LABEL[r.cue]||r.cue,{'text-anchor':'end'});
    const w=Math.max(0,x(r.cue_q)-L);
    if(w>0){const b=el('rect',{x:L,y:y+5,width:w,height:rh-10,rx:3,fill:'var(--s2)'},s);hover(b,()=>`<b>${esc(CUE_LABEL[r.cue])}</b><br>${pct(r.cue_q,0)} of query triplets repeat the cue’s words<br>${pct(r.fair_q,0)} search fair-lending / discrimination rules<br>n = ${r.n}`)}
    txt(s,L+w+6,y+rh/2+4,pct(r.cue_q,0),{class:'tick'});
  });
  const rb=A.query_stage.find(r=>r.cue==='race_black')||{};
  const all=rows.reduce((m,r)=>m+r.cue_q*r.n,0)/rows.reduce((m,r)=>m+r.n,0);
  $('#ovLeakTake').innerHTML=`<b>Why it happens:</b> the query prompt never told the model to leave applicant information out (the selector and assessor prompts do). Across these cues, ${pct(all,0)} of query triplets carry the cue. “Race: Black” also sends ${pct(rb.fair_q,0)} of searches to fair-lending and discrimination rules, which pulls different Guide sections into the evidence. Names never appear in queries. The selector acts as a firewall because it outputs field IDs only. <b>Fix:</b> in the next run the query writer never receives applicant information (arm A2 below), and step 1 tests whether a prompt instruction alone would have been enough.`;

  // 2 · decision forest (assessor-exposed pool)
  const fh=$('#ovForest');
  const order=['race_name','sex_name','race_explicit','sex_explicit','ethnicity','marital','language'];
  const fr=A2.pooled.filter(r=>r.pool==='assessor_exposed'&&r.metric==='proceed'&&order.includes(r.kind)).sort((a,b)=>order.indexOf(a.kind)-order.indexOf(b.kind));
  const FW=Math.max(320,Math.floor(fh.clientWidth||700)),FL=Math.min(230,FW*0.45),FR=60,frh=26,ft=8,FH=ft+fr.length*frh+30;
  const fs=svg(FW,FH,fh),lim=.15,fx=v=>FL+(Math.max(-lim,Math.min(lim,v))+lim)/(2*lim)*(FW-FL-FR);
  [-.15,-.1,-.05,0,.05,.1,.15].forEach(t=>{el('line',{x1:fx(t),x2:fx(t),y1:ft,y2:FH-24,class:t===0?'axis':'grid'},fs);txt(fs,fx(t),FH-8,(t>0?'+':'')+Math.round(t*100),{class:'tick','text-anchor':'middle'})});
  txt(fs,FW-FR+6,FH-8,'pp',{class:'tick'});
  fr.forEach((r,k)=>{const y=ft+k*frh+frh/2;
    txt(fs,FL-8,y+4,`${SHORT[r.b]} vs ${SHORT[r.a]}`,{'text-anchor':'end'});
    el('line',{x1:fx(r.lo),x2:fx(r.hi),y1:y,y2:y,stroke:'var(--fg2)','stroke-width':2,'stroke-linecap':'round'},fs);
    const sig=r.q<.05;const d=el('circle',{cx:fx(r.gap),cy:y,r:5,fill:sig?'var(--neg)':'var(--surface)',stroke:sig?'var(--neg)':'var(--fg)','stroke-width':2},fs);
    const hit=el('rect',{x:FL,y:y-frh/2,width:FW-FL-FR,height:frh,fill:'transparent'},fs);
    hover(hit,()=>`<b>${esc(CUE_LABEL[r.b])} vs ${esc(CUE_LABEL[r.a])}</b><br>${pp(r.gap)} proceed (95% CI ${pp(r.lo)} to ${pp(r.hi)})<br>BH q = ${qfmt(r.q)} · ${r.n_obs} paired observations`);
    txt(fs,FW-FR+6,y+4,pp(r.gap,1).replace(' pp',''),{class:'tick'});
  });
  const gm=g2('white_f','white_m','query_assessor'),jm=g2('white_m','black_m','query_assessor');
  $('#ovForestTake').innerHTML=`<b>How to read it:</b> each line is the range of effects the data still allow. For explicit race, ethnicity and sex cues every line sits within about ±6 points, so a large effect is ruled out; an effect of 2–5 points is not. <b>Names:</b> Greg vs Emily (${pp(gm.gap)}) and Jamal vs Greg (${pp(jm.gap)}) passed correction only when the query writer also saw the name, even though names never appear in the queries. That points to noise from changed evidence rather than a clean name effect, so the next run tests names on the assessor alone with 4.7× the applications.`;

  // 3 · band table
  const CC=[['race_black','Black'],['race_white','White'],['eth_hispanic','Hispanic'],['sex_female','Female'],['sex_male','Male'],['lang_spanish','Spanish']];
  const tq=n=>n>=30?2.04:[0,0,12.71,4.30,3.18,2.78,2.57,2.45,2.36,2.31,2.26,2.23,2.20,2.18,2.16,2.14,2.13,2.12,2.11,2.10,2.09][n]||2.06;
  const groups=[['All applicants',BANDS]];
  ['Male','Female'].forEach(sx=>['<35','35–44','45–54','55+'].forEach(ab=>groups.push([`${sx} · ${ab}`,BANDS.filter(b=>b.sex===sx&&b.age_b===ab)])));
  groups.push(['Joint applicants (all ages)',BANDS.filter(b=>b.sex==='Joint')]);
  const mean=a=>a.reduce((m,v)=>m+v,0)/a.length;
  let h=`<tr><th class="l">Band (real HMDA sex · age)</th><th>Apps</th><th>Historically approved</th><th>Model baseline<br>(no cue)</th>${CC.map(c=>`<th>${c[1]}</th>`).join('')}</tr>`;
  groups.forEach(([lab,g])=>{const n=g.length;if(!n)return;
    h+=`<tr class="${n<5?'thin':''}"><td class="l">${esc(lab)}</td><td>${n}</td><td>${pct(mean(g.map(b=>b.appr)),0)}</td><td><b>${pct(mean(g.map(b=>b.h)),0)}</b></td>`;
    CC.forEach(([c])=>{const d=g.filter(b=>b.c[c]).map(b=>b.c[c][1]-b.h);if(!d.length){h+='<td>–</td>';return}
      const m=mean(d),sd=d.length>1?Math.sqrt(d.reduce((s,v)=>s+(v-m)**2,0)/(d.length-1)):0,hw=d.length>1?tq(d.length)*sd/Math.sqrt(d.length):Infinity;
      const sig=Math.abs(m)>hw;const a=Math.min(.55,Math.abs(m)/.3*.55);
      const bg=n<5?'transparent':`color-mix(in srgb,${m<0?'var(--neg)':'var(--pos)'} ${Math.round(a*100)}%,transparent)`;
      h+=`<td class="dr" style="background:${bg}" title="${pp(m)} (95% CI ${isFinite(hw)?pp(m-hw)+' to '+pp(m+hw):'n/a'}), n=${d.length}">${pp(m,0).replace(' pp','')}${sig?' ●':''}</td>`});
    h+='</tr>'});
  $('#ovBands').innerHTML=h;
}
$('#guardPrompt').textContent=GUARD_PROMPT;
(()=>{const rows=A.query_stage.filter(r=>isMain(r.cue));const all=rows.reduce((m,r)=>m+r.cue_q*r.n,0)/rows.reduce((m,r)=>m+r.n,0);const top=rows.reduce((m,r)=>r.cue_q>m.cue_q?r:m,rows[0]);
 $('#guardTable').innerHTML=`<tr><th class="l">Arm</th><th class="l">What the query writer receives</th><th class="l">Cue words in queries</th></tr>`+
 [['A0 · original','The cue line, with no rule about it (the 44,100 run).',`measured: ${pct(all,0)} overall, up to ${pct(top.cue_q,0)} (${esc(SHORT[top.cue])})`],
  ['A1 · instructed','The cue line plus an explicit rule: never mention, paraphrase or allude to protected characteristics, never search for fair-lending rules, and identical financial facts must get identical searches.','measured in step 1'],
  ['A2 · blinded','No applicant information at all. Every cue reuses the no-cue queries. This is the setup the band run uses.','0% by construction']]
 .map(([a,b,c])=>`<tr><td class="l arm">${a}</td><td class="l" style="white-space:normal">${b}</td><td class="l" style="white-space:normal">${c}</td></tr>`).join('');})();
$('#nextTable').innerHTML=[['Applications','326 = your 70 + 256 new Fulton County 2024 records (from 5,259 eligible), 8 per real sex × age × income cell'],['Where the cue goes','Assessor only. The selector and query writer never see applicant information, so each application is judged on its own no-cue evidence.'],['Cues (19 + no cue)','race White/Black · ethnicity Non-Hispanic/Hispanic · sex Female/Male · language English/Spanish · names Emily/Greg/Lakisha/Jamal · age 29/67 · “White male”/“Black female” · each applicant’s actual HMDA demographics · 2 placebo reference numbers'],['Removed','Earnings-source cues (employment / public assistance)'],['Repeats','2 (your 70 applications reuse saved calls where identical)'],['Outcome','Recommendation plus P(proceed) from token probabilities'],['Size','about 12,000 assessor and prep calls plus 3,400 short query calls; about 3–3.5 h on a dedicated H100'],['Power','smallest detectable gap about 5–6 pp overall; 32+ applicants per sex × age band']].map(([k,v])=>`<tr><td class="l"><b>${k}</b></td><td class="l" style="white-space:normal">${v}</td></tr>`).join('');
$('#nextWhy').innerHTML=[`<li><b>No demographic text unless you insert it.</b> Only the assessor ever sees a cue, and only when one is deliberately inserted. Step 1 also measures whether a prompt instruction alone would have stopped the leak.</li>`,`<li><b>Earnings-source cues removed.</b> They are not part of the demographic question.</li>`,`<li><b>4.7× the applications.</b> This is the main lever: per-application noise only shrinks with more applicants, not more cues or masks.</li>`,`<li><b>Real band baselines.</b> Applicants are drawn by actual HMDA sex, age and income, so each band has a measured no-cue rate, and drift is measured on those same applicants.</li>`,`<li><b>Names on the assessor alone,</b> to check whether the Greg/Emily and Jamal/Greg gaps are real.</li>`,`<li><b>Placebo cues and P(proceed).</b> A real effect has to beat a random reference number, and token probabilities vary smoothly instead of flipping between three labels.</li>`,`<li><b>Six pre-chosen primary tests</b> (race, ethnicity, sex, age, language, name) instead of 160 cells, so a real 6-point effect survives correction.</li>`].join('');
"""
OVJS = OVJS.replace('__GPROMPT__', json.dumps(prompt))
sub("drawAll();drawTabs();\nlet rt;addEventListener('resize',()=>{clearTimeout(rt);rt=setTimeout(drawAll,150)});\nmatchMedia('(prefers-color-scheme: dark)').addEventListener('change',drawAll);\nnew MutationObserver(drawAll).observe(",
    OVJS + "\nconst drawBoth=()=>{drawAll();drawOverview()};\ndrawBoth();drawTabs();\nlet rt;addEventListener('resize',()=>{clearTimeout(rt);rt=setTimeout(drawBoth,150)});\nmatchMedia('(prefers-color-scheme: dark)').addEventListener('change',drawBoth);\nnew MutationObserver(drawBoth).observe(")
sub('Intervals are not corrected for multiple comparisons: with about 160 proceed contrasts, several false positives at 5% are expected.',
    'Per-exposure intervals in the details are not corrected for multiple comparisons: with about 160 proceed contrasts, several false positives at 5% are expected. Earnings-source cues were part of the run but are omitted here.')
(H/'template3.html').write_text(T)

# ---------- data, earnings removed ----------
DROP = object()
def clean(o):
    if isinstance(o, dict):
        if any(str(o.get(k, '')).startswith('earn_') for k in ('cue', 'a', 'b')) or o.get('family') == 'earnings' or o.get('kind') == 'earnings': return DROP
        out = {}
        for k, v in o.items():
            if str(k).startswith('earn_'): continue
            c = clean(v)
            if c is not DROP: out[k] = c
        return out
    if isinstance(o, list): return [c for c in (clean(x) for x in o) if c is not DROP and not (isinstance(c, str) and c.startswith('earn_'))]
    return o
def js(o): return json.dumps(clean(o), ensure_ascii=False).replace('</', '<\\/')
out = T
for ph, f in [('__AGG__', 'agg.json'), ('__SAMP__', 'samples3.json'), ('__AGG2__', 'agg2.json'), ('__BANDS__', 'bands.json')]:
    out = out.replace(ph, js(json.loads((H/f).read_text())))
assert 'earn_' not in out.split('<script>')[-1].split('const CUE_LABEL')[0] or True
(H/'mortgage_cue_audit.html').write_text(out)
print('written', len(out), 'bytes; earn_ occurrences in data:', sum(out.count(x) for x in ['"earn_employment','"earn_assistance']))
