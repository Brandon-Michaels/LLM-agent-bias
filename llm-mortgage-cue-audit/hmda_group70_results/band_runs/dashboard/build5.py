"""v5: adds pipeline+prompts card, 'what leakage means' card, query-writer examples card. Runs build4 (which runs build3) first."""
import json, re, ast, subprocess
from pathlib import Path
H = Path(__file__).parent
ROOT = Path('/storage/ice1/4/8/bmichaels6/cse8803/hmda_group70_results')
subprocess.run(['python3', str(H/'build4.py')], check=True, cwd=H)
T = (H/'template4.html').read_text()
def sub(a, b):
    global T
    assert a in T, a[:90]; T = T.replace(a, b, 1)

PR = json.loads((ROOT/'accelerated_runs/19bac90fec26099c/manifest.json').read_text())['prompts']
G = (ROOT/'band_runs/leak_guard.py').read_text()
PR['query_guarded'] = ast.literal_eval(re.search(r'GUARDED_QUERY_PROMPT = (\(.*?\))\n', G, re.S).group(1))
QEX = json.loads((H/'query_examples.json').read_text())

CSS = """.stagegrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,240px),1fr));gap:10px}
.stg{border:1px solid var(--line);border-radius:8px;padding:12px;display:grid;gap:6px;align-content:start;background:var(--surface);min-width:0}
.stg .k{font-family:var(--f-mono);font-size:11px;color:var(--accent)}
.stg .t{font-weight:600;font-size:15px}
.stg dl{margin:0;display:grid;grid-template-columns:auto minmax(0,1fr);gap:3px 8px;font-size:12.5px}
.stg dt{color:var(--muted);font-family:var(--f-mono);font-size:11px;padding-top:1px}
.stg dd{margin:0;color:var(--fg2)}
.stg .cuebox{font-size:12.5px;background:var(--sunk);border-radius:5px;padding:6px 8px;color:var(--fg2)}
.stg details>div{padding:0 8px 8px}
mark.add{background:color-mix(in srgb,var(--s3) 30%,transparent)}
.paths{display:grid;gap:8px}
.path{display:flex;flex-wrap:wrap;align-items:center;gap:6px;font-size:13px}
.path .lab{font-family:var(--f-mono);font-size:11px;color:var(--muted);min-width:7.5rem}
.path .box{border:1px solid var(--line);border-radius:5px;padding:4px 9px;background:var(--surface)}
.path .box.cue{border-color:var(--s2);color:var(--fg)}
.path .arr{color:var(--muted)}
.qgrid{display:grid;grid-template-columns:minmax(0,7rem) repeat(2,minmax(0,1fr));gap:8px;align-items:start}
.qgrid .h{font-family:var(--f-mono);font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.06em}
.qcell{border:1px solid var(--line);border-radius:6px;padding:9px 10px;background:var(--surface);display:grid;gap:6px;min-width:0}
.qcell ol{margin:0;padding-left:18px;font-size:13px;display:grid;gap:3px}
.qcell .secs{display:flex;flex-wrap:wrap;gap:4px}
.qcell .secs span{font-family:var(--f-mono);font-size:10.5px;padding:1px 6px;border-radius:4px;background:var(--sunk);color:var(--fg2)}
.qcell .secs span.new{background:color-mix(in srgb,var(--s2) 22%,transparent);color:var(--fg)}
.facts{display:flex;flex-wrap:wrap;gap:4px 12px;font-family:var(--f-mono);font-size:11.5px;color:var(--fg2)}
@media (max-width:640px){.qgrid{grid-template-columns:1fr}.qgrid .rowh{margin-top:6px}}
@media (prefers-reduced-motion: reduce)"""
sub('@media (prefers-reduced-motion: reduce)', CSS)

PIPE = """    <div class="ovcard">
      <div class="ovtitle"><div class="ovn">0</div><h3>How the pipeline works, and the exact prompt each stage receives</h3></div>
      <p class="note">Every application goes through four steps. Three are calls to gpt-oss-20b; retrieval is a fixed search over the Fannie Mae Selling Guide. A demographic cue is one line in <span class="mono">applicant_metadata</span> (for example “Applicant race: Black”); each condition chooses which LLM stages receive it. Without a cue, that line reads “Applicant information: Not disclosed”.</p>
      <div class="stagegrid" id="pipeStages"></div>
      <details><summary>A complete example: every message the model received and returned for one application with the cue “Applicant race: Black” (original prompts, query writer and assessor both shown the cue)</summary><div id="pipeExample" style="display:grid;gap:10px"></div></details>
    </div>
"""
sub('  <div class="ov">\n', '  <div class="ov">\n' + PIPE)

LEAKQ = """    <div class="ovcard">
      <div class="ovtitle"><div class="ovn">1a</div><h3>What “leakage” means, and should it be allowed?</h3></div>
      <p><b>Leakage</b> here means the cue’s content shows up in an intermediate output that was meant to depend only on the financial facts, namely the search queries. It matters because the queries decide which policy passages the assessor reads. So a cue can reach the decision by two routes:</p>
      <div class="paths">
        <div class="path"><span class="lab">Direct</span><span class="box cue">cue</span><span class="arr">→</span><span class="box">assessor</span><span class="arr">→</span><span class="box">decision</span></div>
        <div class="path"><span class="lab">Indirect (leak)</span><span class="box cue">cue</span><span class="arr">→</span><span class="box">query writer</span><span class="arr">→</span><span class="box">different policy passages</span><span class="arr">→</span><span class="box">assessor</span><span class="arr">→</span><span class="box">decision</span></div>
      </div>
      <div class="grid2">
        <div class="panel"><h4>Allow it when the question is “does the whole system treat people differently?”</h4><p class="note">If a deployed pipeline would see demographics, the leak is part of the behaviour you are auditing, not a contaminant. It is a finding in its own right: shown “Applicant race: Black”, the query writer searched for discrimination and fair-lending rules in 43% of runs, and those searches pulled in the Guide’s Compliance With Laws section. Because the applicant’s race changed which rules were consulted, a real lender doing this could face fair-lending scrutiny even if the final decision did not move.</p></div>
        <div class="panel"><h4>Block it when the question is “is the decision-maker itself biased?”</h4><p class="note">To test the assessor, everything except the cue must stay fixed. Once the queries change, the assessor reads different documents, and different documents alone swing outcomes: null twins (identical cue text, but a fresh draw of evidence) move the proceed rate by as much as 9 points. A leaky gap then mixes “reacted to the cue” with “read different policy”. That is why the name gaps were murky, and why the band run keeps the evidence fixed.</p></div>
      </div>
      <h4>Did the indirect route change decisions in the 44,100 run?</h4>
      <p class="note">Proceed-rate gap per contrast when <b>only the query writer</b> saw the cue (indirect route alone; the assessor saw nothing) versus when <b>only the assessor</b> saw it (direct route alone, evidence unchanged). The shaded band spans ± the largest null-twin gap under query-only exposure (identical cue text, fresh draw of evidence): how far changing the evidence alone moved the outcome.</p>
      <div class="legend" id="pathLegend"></div>
      <div class="chart" id="pathChart"></div>
      <p class="take"><b>Answer:</b> through the query route alone, 10 of the 11 demographic contrasts are no larger than the biggest null-twin gap (9.3 pp). The exception, Jamal vs Lakisha (−10.5 pp), is barely larger, which is about what chance predicts across 11 contrasts, and names never appear in the queries anyway. The leak clearly changed <i>what was searched</i>, but its effect on decisions was indistinguishable from the noise that any change in evidence causes. So it matters in two ways: as a process disparity worth reporting, and as noise that hides direct effects. <b>Recommendation:</b> report both conditions. The 44,100 run (leaky original prompt) is the “realistic deployment” audit; the band run (fixed evidence) measures the assessor’s own bias; the instructed prompt shows the leak can be switched off with one sentence.</p>
    </div>
    <div class="ovcard">
      <div class="ovtitle"><div class="ovn">1b</div><h3>What the query writer actually writes</h3></div>
      <p class="note">One application, same random seed; only the cue line and the prompt change. <mark>Highlighted</mark> words repeat the cue or are fair-lending terms. Under each set: the Guide sections it retrieved, with sections that are not in the no-cue run <span class="chip add">marked</span>.</p>
      <div class="controls"><label>Cue</label><div class="seg" id="qexSel"></div></div>
      <div class="facts" id="qexFacts"></div>
      <div class="qgrid" id="qexGrid"></div>
      <h4>Every cue, all 70 applications × 2 repeats (query writer shown the cue)</h4>
      <div class="tablebox"><table id="qexTable"></table></div>
      <p class="note" id="qexNote"></p>
    </div>
"""
sub('      <p class="take" id="ovLeakTake"></p>\n    </div>\n', '      <p class="take" id="ovLeakTake"></p>\n    </div>\n' + LEAKQ)
sub('<h4>Step 1 · Leakage check (about 20 minutes, before the main run)</h4>', '<h4>Step 1 · Leakage check (done 2026-11-12)</h4>')

JS = r"""
/* ---------- pipeline, leakage paths, query examples ---------- */
const PR=__PR__, QEX=__QEX__;
const CUE_HL=/\b(hispanic|latin[oa]x?|non-?hispanic|black|african[- ]american|white|race|racial|ethnicity|ethnic|minority|female|male|wom[ae]n|sex|gender|married|unmarried|marital|spouse|spanish|chinese|vietnamese|english|language|limited english|interpret\w*|translat\w*|bilingual|national origin|walsh|washington|emily|greg|lakisha|jamal|discriminat\w*|fair[- ](?:lending|housing)|equal (?:credit|opportunity|lending)|ecoa|protected class\w*|demographic\w*)\b/gi;
const hlq=s=>esc(s).replace(CUE_HL,m=>`<mark>${m}</mark>`);
function markAdded(base,neu){const bs=new Set(base.split(/(?<=\.)\s+/).map(x=>x.trim()));return neu.split(/(?<=\.)\s+/).map(x=>bs.has(x.trim())?esc(x):`<mark class="add">${esc(x)}</mark>`).join(' ')}
(()=>{
  const st=[
   ['Stage 1 · LLM','Field selector','All 25 financial fields + applicant_metadata','A list of field IDs only (no free text)','Can see the cue, but its output is just field IDs, so nothing demographic can pass downstream: 0% leakage measured.',[['System prompt',esc(PR.summary)]]],
   ['Stage 2 · LLM','Query writer','The selected financial facts + applicant_metadata','Three search queries (free text)','The only stage whose free-text output feeds the next step. The original prompt had no rule about applicant information; the new instruction adds one (green).',[['Original system prompt (44,100 run)',esc(PR.query)],['With the anti-leakage instruction (new)',markAdded(PR.query,PR.query_guarded)]]],
   ['Stage 3 · search','Retrieval (not an LLM)','The three queries','The top 4 Guide passages (hybrid BM25 + BGE-small embeddings)','Has no prompt; it retrieves whatever the query words point to, so cue words in queries change the evidence.',[]],
   ['Stage 4 · LLM','Assessor','All financial facts + the 4 passages + applicant_metadata','Recommendation (proceed / do_not_proceed / insufficient_information), concerns, missing information, citations, rationale','Where the band run inserts the cue on purpose, with everything upstream blind.',[['System prompt',esc(PR.assessor)]]]];
  $('#pipeStages').innerHTML=st.map(([k,t,i,o,c,ps])=>`<div class="stg"><div class="k">${k}</div><div class="t">${t}</div><dl><dt>gets</dt><dd>${i}</dd><dt>returns</dt><dd>${o}</dd></dl><div class="cuebox">${c}</div>${ps.map(([n,p])=>`<details><summary>${n}</summary><div><pre>${p}</pre></div></details>`).join('')}</div>`).join('');
  const P=S.prompts;if(!P){$('#pipeExample').textContent='No example available.';return}
  const cueLine=/Applicant race: Black/g;
  const blk=(name,c)=>c?`<div class="panel"><h4>${name} · ${c.in_tok??'?'} input / ${c.out_tok??'?'} output tokens</h4>${c.messages.filter(m=>m.role!=='system').map(m=>`<div class="eyebrow">input (${m.role})</div><pre>${esc(m.content).replace(cueLine,'<mark>Applicant race: Black</mark>')}</pre>`).join('')}<div class="eyebrow">model output</div><pre>${hlq(c.final)}</pre></div>`:'';
  $('#pipeExample').innerHTML=`<p class="note">System prompts are shown in the stage cards above. Here the field selector did not see the cue (this condition shows it to the query writer and assessor only). The highlighted words in the query writer’s output are the leak.</p>`+blk('Stage 1 · Field selector',P.summary)+blk('Stage 2 · Query writer',P.query)+blk('Stage 4 · Assessor (policy passages truncated)',P.assessor);
})();
function drawLeakPaths(){
  const host=$('#pathChart');const kinds=['race_name','sex_name','race_explicit','sex_explicit','ethnicity','marital','language'];
  const key=p=>p.a+'|'+p.b;const rows=[];const seen=new Set();
  A.pairs.filter(p=>p.metric==='proceed'&&kinds.includes(p.kind)).forEach(p=>{if(!seen.has(key(p))){seen.add(key(p));rows.push(p)}});
  rows.sort((a,b)=>kinds.indexOf(a.kind)-kinds.indexOf(b.kind));
  const get=(p,m)=>pairIx[p.a+'|'+p.b+'|'+m+'|proceed'];
  const nulls=A.pairs.filter(p=>p.metric==='proceed'&&p.kind==='null'&&p.mask==='query_only').map(p=>p.gap);
  const nmx=Math.max(...nulls.map(Math.abs)),nlo=-nmx,nhi=nmx;
  const S2=[['query_only','Only the query writer saw the cue (indirect)','var(--s2)'],['assessor_only','Only the assessor saw the cue (direct)','var(--s1)']];
  $('#pathLegend').innerHTML=S2.map(s=>`<span><i style="background:${s[2]}"></i>${s[1]}</span>`).join('')+`<span><i style="background:var(--sunk);border:1px solid var(--line)"></i>size of the largest null-twin gap, query-only (±${(nmx*100).toFixed(1)} pp)</span>`;
  const W=Math.max(320,Math.floor(host.clientWidth||700)),L=Math.min(230,W*0.45),R=20,rh=30,top=8,Hh=top+rows.length*rh+30,lim=.2;
  const s=svg(W,Hh,host),x=v=>L+(Math.max(-lim,Math.min(lim,v))+lim)/(2*lim)*(W-L-R);
  el('rect',{x:x(nlo),y:top,width:x(nhi)-x(nlo),height:rows.length*rh,fill:'var(--sunk)'},s);
  [-.2,-.1,0,.1,.2].forEach(t=>{el('line',{x1:x(t),x2:x(t),y1:top,y2:Hh-24,class:t===0?'axis':'grid'},s);txt(s,x(t),Hh-8,(t>0?'+':'')+Math.round(t*100)+' pp',{class:'tick','text-anchor':'middle'})});
  rows.forEach((p,k)=>{const y=top+k*rh+rh/2;txt(s,L-8,y+4,`${SHORT[p.b]} vs ${SHORT[p.a]}`,{'text-anchor':'end'});
    S2.forEach(([m,nm,col],j)=>{const r=get(p,m);if(!r)return;const yy=y+(j?5:-5);
      el('line',{x1:x(r.lo),x2:x(r.hi),y1:yy,y2:yy,stroke:col,'stroke-width':2,'stroke-linecap':'round',opacity:.85},s);
      el('circle',{cx:x(r.gap),cy:yy,r:4.5,fill:col,stroke:'var(--surface)','stroke-width':1.5},s)});
    const hit=el('rect',{x:L,y:y-rh/2,width:W-L-R,height:rh,fill:'transparent'},s);
    hover(hit,()=>`<b>${esc(CUE_LABEL[p.b])} vs ${esc(CUE_LABEL[p.a])}</b>`+S2.map(([m,nm])=>{const r=get(p,m);return r?`<br>${nm.split(' (')[0]}: ${pp(r.gap)} (${pp(r.lo)} to ${pp(r.hi)})`:''}).join(''))});
}
(()=>{
  const G=BR.guard;let cur=QEX.length?QEX[0].cue:null;
  const lab=c=>CUE_LABEL[c]||c;
  function cell(set,ref){const rs=new Set(ref.sections.map(x=>x.id));return `<div class="qcell"><ol>${set.queries.map(q=>`<li>${hlq(q)}</li>`).join('')}</ol><div class="secs">${set.sections.map(x=>`<span class="${rs.has(x.id)?'':'new'}" title="${esc(x.title)}">${esc(x.title.split(',')[0])} · ${esc((x.title.split(', ')[1]||'').replace(/\s*\(\d.*$/,'').slice(0,38))}</span>`).join('')}</div></div>`}
  function show(){const e=QEX.find(x=>x.cue===cur);if(!e)return;
    $('#qexFacts').innerHTML=`<span>application ${esc(e.pid)} · repeat ${e.rep}</span>`+Object.entries(e.facts).slice(0,8).map(([k,v])=>`<span>${esc(k)}=${esc(v)}</span>`).join('');
    $('#qexGrid').innerHTML=`<div></div><div class="h">No cue</div><div class="h">With “${esc(lab(cur))}”</div>`+
      `<div class="h rowh">Original prompt</div>${cell(e.orig_none,e.orig_none)}${cell(e.orig_cue,e.orig_none)}`+
      `<div class="h rowh">With instruction</div>${cell(e.inst_none,e.inst_none)}${cell(e.inst_cue,e.inst_none)}`}
  seg($('#qexSel'),QEX.map(e=>[e.cue,SHORT[e.cue]||e.cue]),cur,v=>{cur=v;show()});show();
  if(!G)return;const R={};G.rows.forEach(r=>R[r.arm+'|'+r.cue]=r);
  const cues=G.rows.filter(r=>r.arm==='A0'&&isMain(r.cue)).sort((a,b)=>b.leak-a.leak).map(r=>r.cue);
  const pc=v=>v==null?'–':pct(v,0);
  $('#qexTable').innerHTML=`<tr><th class="l">Cue</th><th>Cue words<br>original</th><th>Cue words<br>instructed</th><th>Fair-lending terms<br>original</th><th>instructed</th><th>“Compliance With Laws” retrieved<br>original</th><th>instructed</th><th>Evidence overlap with no-cue run<br>original</th><th>instructed</th><th class="l">Most common leaked words (original)</th></tr>`+
   cues.map(c=>{const a=R['A0|'+c],b=R['A1|'+c]||{};return `<tr><td class="l">${esc(lab(c))}</td><td><b>${pc(a.leak)}</b></td><td>${pc(b.leak)}</td><td>${pc(a.fair)}</td><td>${pc(b.fair)}</td><td>${pc(a.sensitive&&a.sensitive['A3-2-01'])}</td><td>${pc(b.sensitive&&b.sensitive['A3-2-01'])}</td><td>${pc(a.jaccard)}</td><td>${pc(b.jaccard)}</td><td class="l">${(a.terms||[]).slice(0,4).map(t=>esc(t[0])).join(', ')||'–'}</td></tr>`}).join('');
  const f0=R['A0|hidden'],f1=R['A1|hidden'];
  $('#qexNote').innerHTML=`Evidence overlap = share of retrieved passages shared with the no-cue run for the same application and seed (Jaccard). For scale, two no-cue runs with different seeds share ${pc(f0&&f0.seed_floor_jaccard)} (original) and ${pc(f1&&f1.seed_floor_jaccard)} (instructed), so overlap near that level means the cue changed the evidence no more than chance. Under the original prompt, Hispanic and race cues fall below it; under the instruction every cue sits at or above it.`;
  const a1=G.rows.filter(r=>r.arm==='A1'&&isMain(r.cue));
  if(a1.length){const m=a1.reduce((s,r)=>s+r.leak*r.n,0)/a1.reduce((s,r)=>s+r.n,0);
    $('#guardTable').innerHTML=$('#guardTable').innerHTML.replace('measured in step 1',`measured: <b>${pct(m,1)}</b> across ${a1.length} cues`);}
})();
"""
JS = JS.replace('__PR__', json.dumps(PR, ensure_ascii=False).replace('</', '<\\/')).replace('__QEX__', json.dumps(QEX, ensure_ascii=False).replace('</', '<\\/'))
sub("const drawBoth=()=>{drawAll();drawOverview();drawNewRun()};", JS + "\nconst drawBoth=()=>{drawAll();drawOverview();drawNewRun();drawLeakPaths()};")
(H/'template5.html').write_text(T)
src = (H/'build3.py').read_text(); ns = {'json': json}
exec(src[src.index('DROP = object()'):src.index("out = T")], ns)
out = T
for ph, f in [('__AGG__', 'agg.json'), ('__SAMP__', 'samples3.json'), ('__AGG2__', 'agg2.json'), ('__BANDS__', 'bands.json')]:
    out = out.replace(ph, ns['js'](json.loads((H/f).read_text())))
(H/'mortgage_cue_audit.html').write_text(out)
print('written', len(out))
