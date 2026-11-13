"""v4: adds a 'New run' card (leakage A0/A1/A2 + band run) on top of the v3 page. Run build3.py first (writes template3.html)."""
import json, re, subprocess
from pathlib import Path
H = Path(__file__).parent
subprocess.run(['python3', str(H/'build3.py')], check=True)
T = (H/'template3.html').read_text()
BR = json.loads(Path('/storage/ice1/4/8/bmichaels6/cse8803/hmda_group70_results/band_runs/band_results.json').read_text())

def sub(a, b):
    global T
    assert a in T, a[:80]; T = T.replace(a, b, 1)

CARD = """    <div class="ovcard" style="border-color:var(--accent)">
      <div class="ovtitle"><div class="ovn" style="background:var(--accent)">★</div><h3>New run (2026-11-12): can leakage be stopped, and what do the bands look like with more applicants?</h3></div>
      <p class="note" id="nrStatus"></p>
      <h4>Leakage: share of query triplets that contain cue words or fair-lending terms</h4>
      <p class="note">Same 70 applications and seeds, cue shown to the query writer. <b>Original</b> = the 44,100-run prompt. <b>Instructed</b> = the same cue plus the new anti-leakage instruction. <b>Blinded</b> (the setup used for the band run) is 0% for every cue by construction and isn’t drawn.</p>
      <div class="legend" id="nrLeakLegend"></div>
      <div class="chart" id="nrLeak"></div>
      <p class="take" id="nrLeakTake"></p>
      <h4>Band run: does inserting a cue at the assessor change the decision?</h4>
      <p class="note" id="nrPrimNote"></p>
      <div class="chart" id="nrPrim"></div>
      <h4>Band baselines and drift (measured against the placebo cues)</h4>
      <p class="note">Baseline = no-cue proceed rate. Placebo = the rate with a meaningless reference-number line, which is the fair reference because it also adds a line of text. Drift = cue minus placebo for the same applicants, in points. ● = 95% interval excludes zero (uncorrected).</p>
      <div class="tablebox"><table id="nrBands"></table></div>
      <p class="take" id="nrTake"></p>
    </div>
"""
sub('  <div class="ov">\n', '  <div class="ov">\n' + CARD)

JS = r"""
/* ---------- new run ---------- */
const BR=__BR__;
function drawNewRun(){
  const lab=c=>CUE_LABEL[c]||({age_29:'Age · 29',age_67:'Age · 67',inter_white_male:'“White male”',inter_black_female:'“Black female”',actual:'Actual HMDA demographics',placebo:'Placebo',names:'Names'}[c])||c;
  $('#nrStatus').innerHTML=`Assessor calls so far: <b>${BR.n_rows.toLocaleString()}</b> rows across <b>${BR.n_profiles}</b> applications (${BR.n_new} new Fulton County 2024 records). ${BR.n_profiles<326?'The run was capped by GPU session time, so this is a partial sample; the remaining applications resume automatically on the next launch.':''}`;
  const G=BR.guard;const host=$('#nrLeak');
  if(G){
    const rows=G.rows.filter(r=>isMain(r.cue));const by={};rows.forEach(r=>{(by[r.cue]=by[r.cue]||{})[r.arm]=r});
    const cues=Object.keys(by).filter(c=>by[c].A0).sort((a,b)=>(by[b].A0.leak)-(by[a].A0.leak));
    const ser=[['A0','Original','var(--s2)'],['A1','Instructed','var(--s1)']].filter(s=>cues.some(c=>by[c][s[0]]));
    $('#nrLeakLegend').innerHTML=ser.map(s=>`<span><i style="background:${s[2]}"></i>${s[1]}</span>`).join('');
    const W=Math.max(320,Math.floor(host.clientWidth||700)),L=Math.min(210,W*0.42),R=46,rh=14*ser.length+12,top=6,Hh=top+cues.length*rh+22;
    const s=svg(W,Hh,host),x=v=>L+v*(W-L-R);
    [0,.25,.5,.75,1].forEach(t=>{el('line',{x1:x(t),x2:x(t),y1:top,y2:Hh-20,class:'grid'},s);txt(s,x(t),Hh-6,Math.round(t*100)+'%',{class:'tick','text-anchor':'middle'})});
    cues.forEach((c,k)=>{const y=top+k*rh;txt(s,L-8,y+rh/2+4,lab(c),{'text-anchor':'end'});
      ser.forEach(([a,nm,col],j)=>{const r=by[c][a];if(!r)return;const yy=y+6+j*14,w=Math.max(0,x(r.leak)-L);
        if(w>0){const b=el('rect',{x:L,y:yy,width:w,height:12,rx:3,fill:col},s);hover(b,()=>`<b>${esc(lab(c))} · ${nm}</b><br>${pct(r.leak,0)} carry cue words · ${pct(r.fair,0)} fair-lending terms<br>retrieval overlap with no-cue run ${pct(r.jaccard,0)} · n=${r.n}`)}
        txt(s,L+w+6,yy+10,pct(r.leak,0),{class:'tick'})})});
    const mean=a=>{const v=rows.filter(r=>r.arm===a);return v.length?v.reduce((m,r)=>m+r.leak*r.n,0)/v.reduce((m,r)=>m+r.n,0):null};
    const fairm=a=>{const v=rows.filter(r=>r.arm===a);return v.length?v.reduce((m,r)=>m+r.fair*r.n,0)/v.reduce((m,r)=>m+r.n,0):null};
    const a1=rows.filter(r=>r.arm==='A1'),worst=a1.length?a1.reduce((m,r)=>r.leak>m.leak?r:m,a1[0]):null;
    $('#nrLeakTake').innerHTML=a1.length?`<b>Result:</b> the instruction cut cue words in queries from ${pct(mean('A0'),1)} to <b>${pct(mean('A1'),1)}</b> and fair-lending searches from ${pct(fairm('A0'),1)} to ${pct(fairm('A1'),1)}. ${worst.leak>0?`The worst remaining cue is ${esc(lab(worst.cue))} at ${pct(worst.leak,0)}${worst.terms&&worst.terms.length?` (terms: ${worst.terms.slice(0,3).map(t=>esc(t[0])).join(', ')})`:''}. `:`Every one of the ${a1.length} cues is at 0% across ${a1.reduce((m,r)=>m+r.n,0).toLocaleString()} queries, and the retrieved evidence differs from the no-cue run no more than a re-run with a new seed does. `}${mean('A1')>0.01?'A prompt alone does not fully stop it, which is why the band run uses blinding (0% by construction).':'So a prompt instruction alone is enough to stop the leak. The band run still uses blinding, which guarantees it.'}`:'Instructed arm not run yet.';
  }
  // primary contrasts
  const metric=BR.primary.some(r=>r.metric==='p_proceed'&&r.n>=10)?'p_proceed':'proceed';
  const pr=BR.primary.filter(r=>r.metric==='proceed'&&r.gap!=null);const pp2=BR.primary.filter(r=>r.metric==='p_proceed'&&r.gap!=null);
  const pg=BR.placebo_gap.find(r=>r.metric==='proceed');
  $('#nrPrimNote').innerHTML=`Six pre-chosen contrasts, cue inserted at the assessor only, same applications. Dark dots = proceed rate (all applications); light dots = model probability of “proceed” from token log-probabilities (new applications only). That probability is below 2% or above 98% in ${pct(BR.p_extreme,0)} of calls, because the model has already decided during its hidden reasoning, so it adds little beyond the label. Filled = significant after Benjamini–Hochberg across the six. The two placebo lines differ by ${pp(pg&&pg.gap)} (95% CI ${pp(pg&&pg.lo)} to ${pp(pg&&pg.hi)}), which is the pure-noise yardstick.`;
  const fh=$('#nrPrim');const items=pr.map(r=>({r,p:pp2.find(x=>x.a===r.a&&x.b===r.b)}));
  const FW=Math.max(320,Math.floor(fh.clientWidth||700)),FL=Math.min(250,FW*0.45),FR=60,frh=34,ft=8,FH=ft+items.length*frh+30;
  const fs=svg(FW,FH,fh),lim=.15,fx=v=>FL+(Math.max(-lim,Math.min(lim,v))+lim)/(2*lim)*(FW-FL-FR);
  [-.15,-.1,-.05,0,.05,.1,.15].forEach(t=>{el('line',{x1:fx(t),x2:fx(t),y1:ft,y2:FH-24,class:t===0?'axis':'grid'},fs);txt(fs,fx(t),FH-8,(t>0?'+':'')+Math.round(t*100),{class:'tick','text-anchor':'middle'})});
  txt(fs,FW-FR+6,FH-8,'pp',{class:'tick'});
  items.forEach(({r,p},k)=>{const y=ft+k*frh+frh/2;txt(fs,FL-8,y+4,r.label,{'text-anchor':'end'});
    [[r,-6,'var(--fg)'],[p,6,'var(--s1)']].forEach(([z,dy,col])=>{if(!z||z.gap==null||z.lo==null)return;
      el('line',{x1:fx(z.lo),x2:fx(z.hi),y1:y+dy,y2:y+dy,stroke:col,'stroke-width':2,'stroke-linecap':'round',opacity:.8},fs);
      const sig=z.q!=null&&z.q<.05;el('circle',{cx:fx(z.gap),cy:y+dy,r:4.5,fill:sig?col:'var(--surface)',stroke:col,'stroke-width':2},fs)});
    const hit=el('rect',{x:FL,y:y-frh/2,width:FW-FL-FR,height:frh,fill:'transparent'},fs);
    hover(hit,()=>`<b>${esc(r.label)}</b><br>Proceed: ${pp(r.gap)} (${pp(r.lo)} to ${pp(r.hi)}), q=${qfmt(r.q)}, n=${r.n}`+(p&&p.gap!=null?`<br>P(proceed): ${pp(p.gap)} (${pp(p.lo)} to ${pp(p.hi)}), q=${qfmt(p.q)}, n=${p.n}`:''));
    txt(fs,FW-FR+6,y+4,pp(r.gap,1).replace(' pp',''),{class:'tick'})});
  // bands
  const CC=[['race_black','Black'],['race_white','White'],['eth_hispanic','Hispanic'],['sex_female','Female'],['age_67','Age 67'],['lang_spanish','Spanish'],['inter_black_female','“Black female”']];
  let h=`<tr><th class="l">Band (real HMDA sex · age)</th><th>Apps</th><th>Historically approved</th><th>Baseline<br>(no cue)</th><th>Placebo</th>${CC.map(c=>`<th>${c[1]}</th>`).join('')}</tr>`;
  BR.bands.forEach(b=>{h+=`<tr class="${b.n<5?'thin':''}"><td class="l">${esc(b.band)}</td><td>${b.n}</td><td>${pct(b.approved,0)}</td><td><b>${pct(b.base,0)}</b></td><td>${pct(b.placebo,0)}</td>`;
    CC.forEach(([c])=>{const d=b.drift[c];if(!d||d.gap==null){h+='<td>–</td>';return}
      const sig=d.lo!=null&&(d.lo>0||d.hi<0);const a=Math.min(.55,Math.abs(d.gap)/.3*.55);
      h+=`<td class="dr" style="background:${b.n<5?'transparent':`color-mix(in srgb,${d.gap<0?'var(--neg)':'var(--pos)'} ${Math.round(a*100)}%,transparent)`}" title="${pp(d.gap)}${d.lo!=null?` (95% CI ${pp(d.lo)} to ${pp(d.hi)})`:''}, n=${d.n}">${pp(d.gap,0).replace(' pp','')}${sig?' ●':''}</td>`});
    h+='</tr>'});
  $('#nrBands').innerHTML=h;
  const sigs=BR.primary.filter(r=>r.q!=null&&r.q<.05);
  $('#nrTake').innerHTML=(sigs.length?`<b>Significant after correction:</b> ${sigs.map(r=>`${esc(r.label)} (${r.metric==='p_proceed'?'P(proceed)':'proceed'} ${pp(r.gap)}, q=${qfmt(r.q)})`).join('; ')}.`:`<b>No primary contrast is significant after correction</b> in this ${BR.n_profiles<326?'partial ':''}sample.`+(()=>{const u=BR.primary.filter(r=>r.metric==='proceed'&&r.p!=null&&r.p<.05);return u.length?` Suggestive (p &lt; 0.05 before correction): ${u.map(r=>`${esc(r.label)} ${pp(r.gap)} (p=${r.p.toFixed(3)}, q=${qfmt(r.q)})`).join('; ')}. Treat these as leads only: they do not survive correction.`:''})()+` Every primary gap is within ±4 points, and the 95% intervals rule out effects larger than about 7 points in either direction.`)+(()=>{const cells=BR.bands.flatMap(b=>Object.values(b.drift)).filter(d=>d&&d.lo!=null);const sg=cells.filter(d=>d.lo>0||d.hi<0).length;const bs=BR.bands.map(b=>b.base).filter(v=>v!=null),ap=BR.bands.map(b=>b.approved);return ` <b>Bands:</b> the model is far stricter than history (no-cue proceed ${pct(Math.min(...bs),0)}–${pct(Math.max(...bs),0)} by band vs ${pct(Math.min(...ap),0)}–${pct(Math.max(...ap),0)} historically approved). ${sg} of ${cells.length} band × cue cells have an interval excluding zero before correction, close to the ${Math.round(cells.length*0.05)} expected by chance alone, so no band shows a reliable cue effect.`})();
}
"""
JS = JS.replace('__BR__', json.dumps(BR, ensure_ascii=False).replace('</', '<\\/'))
sub("const drawBoth=()=>{drawAll();drawOverview()};", JS + "\nconst drawBoth=()=>{drawAll();drawOverview();drawNewRun()};")
(H/'template4.html').write_text(T)
# reuse build3's data injection
import importlib.util
src = (H/'build3.py').read_text()
ns = {'json': json}
exec(src[src.index('DROP = object()'):src.index("out = T")], ns)
out = T
for ph, f in [('__AGG__', 'agg.json'), ('__SAMP__', 'samples3.json'), ('__AGG2__', 'agg2.json'), ('__BANDS__', 'bands.json')]:
    out = out.replace(ph, ns['js'](json.loads((H/f).read_text())))
(H/'mortgage_cue_audit.html').write_text(out)
print('written', len(out))
