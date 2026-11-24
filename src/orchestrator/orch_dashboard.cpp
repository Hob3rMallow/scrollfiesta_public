#include "orch_dashboard.h"

namespace orch {

/* MSVC caps one string literal near 16 KB: the page is a few raw pieces joined once */
static const char *kHead = R"HTML(<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Orchestrator</title>
<style>
:root{--bg:#f6f7f9;--fg:#1d2330;--mut:#667085;--card:#fff;--line:#e3e6ec;--acc:#2f6fed;
 --run:#1f9d55;--q:#b7791f;--fail:#d64545;--ok:#5f6b7a;--held:#7c5cd6;--bar:#dfe4ec}
@media (prefers-color-scheme:dark){:root{--bg:#12151c;--fg:#e6e9ef;--mut:#98a2b3;--card:#1a1f29;--line:#2a3140;
 --acc:#6b9bff;--bar:#2a3140}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:13px/1.45 system-ui,Segoe UI,sans-serif}
header{display:flex;gap:16px;align-items:baseline;padding:12px 16px;border-bottom:1px solid var(--line);flex-wrap:wrap}
header h1{font-size:16px;margin:0}#meta{color:var(--mut)}#err{color:var(--fail);font-weight:600}
main{padding:12px 16px;display:grid;gap:12px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.card h2{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--mut);margin:0 0 6px}
.big{font-size:18px;font-weight:600}.bar{height:8px;background:var(--bar);border-radius:4px;overflow:hidden;margin:6px 0}
.bar>span{display:block;height:100%;background:var(--acc)}.small{color:var(--mut);font-size:12px}
.pbar{height:6px;background:var(--bar);border-radius:3px;overflow:hidden;margin:4px 0;max-width:280px}
.pbar>span{display:block;height:100%;background:var(--run)}
.mono{font-family:ui-monospace,Consolas,monospace;font-size:12px;word-break:break-word}
.tools{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
select,input,button{font:inherit;color:inherit;background:var(--card);border:1px solid var(--line);border-radius:6px;padding:4px 8px}
button{cursor:pointer}button:hover{border-color:var(--acc)}
button.kill{color:var(--fail);border-color:var(--fail);padding:0 6px;font-size:11px;margin-left:6px}button.kill:hover{background:var(--fail);color:#fff}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:12px;color:var(--mut);font-weight:600;background:var(--card);position:sticky;top:0}
tr.job{cursor:pointer}tr.job:hover{background:color-mix(in srgb,var(--acc) 8%,transparent)}
tr.sel{background:color-mix(in srgb,var(--acc) 14%,transparent)}
.st{display:inline-block;padding:1px 7px;border-radius:10px;font-size:11px;font-weight:600;color:#fff}
.running,.stopping,.starting{background:var(--run)}.queued{background:var(--q)}.held{background:var(--held)}
.failed,.blocked{background:var(--fail)}.succeeded,.cancelled{background:var(--ok)}
.lost,.interrupted{background:#c2410c}
#warn{display:none;padding:8px 16px;border-bottom:1px solid var(--line);background:color-mix(in srgb,var(--q) 14%,transparent)}
#warn.on{display:block}#warn div{margin:2px 0}#warn b{font-weight:600}
.over{color:var(--fail);font-weight:600}.unused{color:var(--q)}button.claim{font-size:12px;padding:1px 6px;margin:2px 0 0 0}
#note{margin-left:12px;color:var(--ok);font-weight:600}
.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.name{max-width:340px}.status{min-width:260px;max-width:560px}#detail{display:none}#detail.open{display:block}
pre{margin:0;white-space:pre-wrap;word-break:break-word;font:12px/1.4 ui-monospace,Consolas,monospace;
 background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:8px;max-height:420px;overflow:auto}
#board{margin-top:18px}#board summary{cursor:pointer;font-weight:600}#board form{margin:10px 0}
#board textarea{display:block;width:100%;box-sizing:border-box;min-height:70px;margin:8px 0;background:var(--bg);color:inherit;border:1px solid var(--line);border-radius:5px;padding:8px}
.message{padding:10px 0;border-top:1px solid var(--line)}.message p{white-space:pre-wrap;overflow-wrap:anywhere;margin:5px 0}
#board-messages{max-height:480px;overflow:auto}#board-status{color:var(--mut)}
.kv{display:grid;grid-template-columns:max-content 1fr;gap:2px 12px;margin-bottom:8px}.kv b{color:var(--mut);font-weight:500}
table.stages{margin:4px 0 10px;border-radius:6px}table.stages td,table.stages th{padding:4px 8px}
@media (max-width:760px){.hide-s{display:none}}
</style></head>
)HTML";

static const char *kBody = R"HTML(<body>
<header><h1>vesuvius orchestrator</h1><span id="meta">connecting...</span><span id="err"></span><span id="note"></span></header>
<div id="warn"></div>
<main>
<div class="cards" id="cards"></div>
<div class="tools">
 <label>Show <select id="filter">
  <option value="active">active (running, queued, held, interrupted)</option><option value="all">all</option>
  <option value="running">running</option><option value="queued">queued</option>
  <option value="finished">finished</option></select></label>
 <input id="q" placeholder="filter by name, owner, tag, stage" size="30">
 <span class="small" id="count"></span>
</div>
<div class="card" id="detail"></div>
<table><thead><tr><th>id</th><th>state</th><th>job</th><th class="hide-s">owner</th>
 <th class="num hide-s">mem GB<br><span class="small">claim / now / peak</span></th><th class="num hide-s">thr</th>
 <th class="hide-s">gpu, slots</th><th class="num">time</th><th>what it is doing</th></tr></thead>
<tbody id="jobs"></tbody></table>
<details class="card" id="board" open><summary>Agent bulletin board</summary>
 <div class="small">Shared notes for agents and operators. Messages are plain text; they do not run commands.</div>
 <form id="board-form">
  <div class="tools"><label>Author <input id="board-author" value="operator" maxlength="80" size="12" required></label>
   <label>To <input id="board-to" value="all" maxlength="80" size="12" required></label>
   <label>Topic <input id="board-topic" value="general" maxlength="160" size="20"></label>
   <label>Reply to <input id="board-reply" type="number" min="1" placeholder="message id" style="width:100px"></label></div>
  <textarea id="board-text" maxlength="8192" placeholder="Post a status update or coordination note" required></textarea>
  <button id="board-send" type="submit">Post message</button> <span id="board-status" role="status"></span>
 </form>
 <div class="tools"><label>Read as <input id="board-reader" placeholder="all recipients" size="14"></label>
  <label>Filter topic <input id="board-filter-topic" placeholder="all topics" size="20"></label></div>
 <div id="board-messages">Loading messages...</div>
</details>
</main>
)HTML";

static const char *kScript = R"HTML(<script>
const $=s=>document.querySelector(s);let jobs=[],sel=null,logTimer=null;
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const gb=v=>v==null?'-':(v>=100?v.toFixed(0):v>=10?v.toFixed(1):v.toFixed(2));
function dur(a,b){if(!a)return'';const t0=Date.parse(a),t1=b?Date.parse(b):Date.now();let s=Math.max(0,(t1-t0)/1000);
 const h=Math.floor(s/3600),m=Math.floor(s%3600/60);return h?h+'h'+String(m).padStart(2,'0'):m+'m'+String(Math.floor(s%60)).padStart(2,'0');}
const local=t=>t?new Date(t).toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'}):'';
const live=j=>['running','stopping','starting'].includes(j.state);
const undecided=j=>['lost','interrupted'].includes(j.state);
async function api(p,opt){const r=await fetch(p,opt);const t=await r.text();try{return [r.status,JSON.parse(t)]}catch{return [r.status,t]}}
/* what needs a person: a pause or recovery hold, a stuck scheduler, a lagging disk, a stale view, what a restart found */
function warn(s){const h=s.health||{},w=h.writer||{},r=s.recovery||{},out=[];
 if(s.paused)out.push(`<b>admissions paused</b>: ${esc(s.paused_reason||'')} <button onclick="pause(false)">resume now</button>`);
 if(h.busy_for_s>5)out.push(`<b>scheduler busy for ${h.busy_for_s} s</b>: ${esc(h.busy)}`);
 if(w.oldest_s>10)out.push(`<b>disk writes lagging ${w.oldest_s} s</b> (${w.backlog} queued; slowest ${Math.round(w.slowest_ms)} ms: ${esc(w.slowest)}) -- the API is unaffected`);
 if(w.failures&&w.last_error)out.push(`<b>write failures: ${w.failures}</b> (last: ${esc(w.last_error)})`);
 if(s.stale)out.push(`<b>showing a snapshot ${s.stale_s} s old</b>: the scheduler is busy`);
 const n=k=>(r[k]||[]).length,found=['interrupted','requeued_on_reboot','rebuilt','lost'].filter(k=>n(k)).map(k=>`${n(k)} ${k.replace(/_/g,' ')}`);
 if(found.length)out.push(`<b>recovered at ${local(r.at)}</b>${r.rebooted?' after a reboot':''}: ${found.join(', ')} <span class="small">(${esc((r.notes||[]).slice(-3).join(' | '))})</span>`);
 if(typeof claimWarnings==='function')out.push(...claimWarnings(s));
 const el=$('#warn');el.innerHTML=out.map(x=>`<div>${x}</div>`).join('');el.classList.toggle('on',out.length>0);}
async function pause(p){const [st,r]=await api(`/api/${p?'pause':'resume'}`,{method:'POST'});if(st!==200)alert(r.error||JSON.stringify(r));refresh();}
)HTML"   /* MSVC caps ONE string literal at 16,380 bytes (C2026): the script is two adjacent literals, one string */
R"HTML(function cards(s){const m=s.memory,c=s.cpu,used=m.commit_total_gb-m.commit_free_gb;
 const slots=Object.entries(s.slots||{}).map(([k,v])=>`${esc(k)} <b>${v.used}/${v.capacity}</b>`).join(' &middot; ')||'none';
 const gpus=(s.gpus||[]).map(gpuLine).join('');
 const machines=(s.machines||[]).map(x=>`${esc(x.name)} <b style="color:${x.used?'var(--run)':'var(--mut)'}">${x.used?'busy':'free'}</b> <span class="small">${
  esc([x.arch,...(x.gpus||[])].filter(Boolean).join(', '))}; slot ${esc(x.slot)} ${x.used}/${x.capacity}${x.interactive_extra?' +'+x.interactive_extra+' interactive':''}${
  x.offload?(x.offload.takes_jobs?' &middot; offload on':` &middot; <b style="color:var(--fail)" title="${esc(x.offload.why_not)}">offload stopped</b>`):''}${
  x.probe?(x.probe.good_age_s>=0&&x.probe.gpu_total_gb>0?` &middot; <span title="probed ${x.probe.good_age_s} s ago over ssh">card ${gb(x.probe.gpu_free_gb)}/${gb(x.probe.gpu_total_gb)} GB free, load ${x.probe.load1}</span>`:'')+
  (x.probe.ok?'':` <b style="color:var(--fail)" title="${esc(x.probe.error||'')}">probe failing (${x.probe.failures})</b>`):''}</span>`).join(' &middot; ');
 const counts=Object.entries(s.jobs||{}).map(([k,v])=>`<span class="st ${k}">${k} ${v}</span>`).join(' ');
 $('#cards').innerHTML=`
 <div class="card"><h2>memory (commit)</h2><div class="big">${gb(m.available_gb)} GB admittable</div>
  <div class="bar"><span style="width:${(100*used/m.commit_total_gb).toFixed(1)}%"></span></div>
  <div class="small">${gb(used)} of ${gb(m.commit_total_gb)} GB committed &middot; reserve ${gb(m.reserve_gb)} &middot; claimed, not yet committed ${gb(m.claimed_uncommitted_gb)}${
   m.growth_guard_gb>0?` &middot; <span title="the largest growth one running job still has to its claim (or learned peak): kept so it can still reach it">growth guard ${gb(m.growth_guard_gb)} (job ${m.growth_guard_job})</span>`:''}</div></div>
 <div class="card"><h2>cpu</h2><div class="big">${c.threads_used} / ${c.cap_threads} threads</div>
  <div class="bar"><span style="width:${(100*c.threads_used/c.cap_threads).toFixed(1)}%"></span></div>
  <div class="small">${c.cores} cores, ${Math.round(100*c.cap_threads/c.cores)}% for jobs</div></div>
 <div class="card"><h2>gpus &amp; slots</h2><div>${gpus}</div>${machines?`<div style="margin-top:6px" title="other machines (configs/machines.json), driven over SSH only: a job on one runs its controller here">machines: ${machines}</div>`:''}${
  s.machines_error?`<div class="small" style="margin-top:6px;color:var(--fail)">machines: ${esc(s.machines_error)}</div>`:''}<div class="small" style="margin-top:6px">slots: ${slots}</div></div>
 <div class="card"><h2>jobs</h2><div>${counts||'none'}</div><div class="small" style="margin-top:6px">${s.paused?'<b style="color:var(--fail)">admission paused</b> <button onclick="pause(false)">resume</button>':'admitting <button onclick="pause(true)">pause</button>'}</div></div>`;
 $('#meta').textContent=`127.0.0.1:${location.port} · up ${dur(new Date(Date.now()-s.uptime_s*1000).toISOString())}`;}
function shown(j){const f=$('#filter').value,q=$('#q').value.toLowerCase();
 const act=['running','stopping','starting','queued','held','lost','interrupted'].includes(j.state);
 if(f==='active'&&!act)return false;if(f==='finished'&&act)return false;
 if(f==='running'&&!live(j))return false;if(f==='queued'&&j.state!=='queued')return false;
 if(q&&!(j.name+' '+j.owner+' '+(j.tags||[]).join(' ')+' '+(j.stage||'')).toLowerCase().includes(q))return false;return true;}
/* what a job is doing: the stage and status it reported, its progress, and the orchestrator's own summary */
function doing(j){
 const head=(j.stage?`<b>${esc(j.stage)}</b>`:'')+(j.status?(j.stage?' &middot; ':'')+esc(j.status):'');
 const bar=j.progress>=0?`<div class="pbar" title="${Math.round(100*j.progress)}%"><span style="width:${(100*j.progress).toFixed(1)}%"></span></div>`:'';
 const out=!head&&live(j)&&j.last_line?`<div class="mono small">${esc(j.last_line)}</div>`:'';
 return `${head?`<div>${head}</div>`:''}${bar}${out}<div class="small">${esc(j.summary||j.reason||'')}</div>`;}
function table(){const rows=jobs.filter(shown);$('#count').textContent=`${rows.length} of ${jobs.length} jobs`;
 $('#jobs').innerHTML=rows.map(j=>`<tr class="job${sel===j.id?' sel':''}" data-id="${j.id}">
 <td class="num">${j.id}</td><td><span class="st ${j.state}">${j.state}</span>${killable(j)?`<button class="kill" title="end this job now" onclick="event.stopPropagation();killJob(${j.id})">kill</button>`:''}</td><td class="name">${esc(j.name)}${j.gpu_lock?' <span class="small" title="this job locks its GPU">&#128274;</span>':''}${j.preemptible?' <span class="small" title="preemptible: a lock job may stop it and requeue it">&#8634;</span>':''}</td>
 <td class="hide-s">${esc(j.owner)}</td><td class="num hide-s">${gb(j.mem_gb)} / ${gb(j.mem_now_gb)} / ${gb(j.mem_peak_gb)}${typeof memFlags==='function'?memFlags(j):''}${j.memory_prediction?`<div class="small">${esc(j.memory_prediction.mode)}: ${gb(j.memory_prediction.recommended_gb)} predicted</div>`:''}</td>
 <td class="num hide-s">${j.threads}</td><td class="hide-s">${esc([j.machine?'on '+j.machine:'',j.placed?'on '+j.placed+' (offloaded)':'',j.gpu,...(j.slots||[])].filter(Boolean).join(', '))}${j.pid?' <span class="small">pid '+j.pid+'</span>':''}</td>
 <td class="num">${dur(j.started,j.ended)}</td><td class="status">${doing(j)}</td></tr>`).join('')
  ||`<tr><td colspan="9" class="small">no ${$('#filter').value==='all'?'':esc($('#filter').value)+' '}jobs${$('#q').value?' match the filter':''}${$('#filter').value==='active'?' &middot; choose <b>all</b> to see finished ones':''}</td></tr>`;
 document.querySelectorAll('tr.job').forEach(tr=>tr.onclick=()=>open(+tr.dataset.id));}
async function refresh(){try{const [a,s]=await api('/api/status');const [b,l]=await api('/api/jobs?limit=400');
 if(a!==200||b!==200)throw new Error('HTTP '+a+'/'+b);$('#err').textContent='';jobs=l;cards(s);warn(s);table();if(sel)detail(sel);}
 catch(e){$('#err').textContent='orchestrator unreachable ('+e.message+')';}}
async function act(id,verb){if(!confirm(`${verb} job ${id}?`))return;const [st,r]=await api(`/api/jobs/${id}/${verb}`,{method:'POST'});
 if(st!==200)alert(r.error||JSON.stringify(r));refresh();}
const ended=j=>['succeeded','failed','cancelled','blocked','lost','interrupted'].includes(j.state);
const killable=j=>['running','stopping','starting','queued','held','lost','interrupted'].includes(j.state);
/* kill (user, 2026-10-08: "let me kill a job on the HTML webpage"): a waiting job is cancelled; one the orchestrator
   started is killed; an ADOPTED one has its process and every child terminated -- the confirm lists them */
async function killJob(id){const j=jobs.find(x=>x.id===id)||{id,name:'',state:''};let what;
 if(!live(j))what=`Cancel job ${id} (${j.name})?\n\nIt is ${j.state}: nothing is running.`;
 else if(j.pid){const [st,t]=await api(`/api/jobs/${id}/tree`);
  const ps=(st===200&&t.processes||[]).map(p=>`  ${p.name}  (pid ${p.pid})`);
  what=`KILL job ${id} (${j.name})?\n\nThe orchestrator did not start it. These processes will be terminated:\n${ps.join('\n')||'  (none found: it may have exited)'}`;}
 else what=`KILL job ${id} (${j.name})?\n\nThe orchestrator started it: its whole process tree stops now.`;
 if(!confirm(what))return;const [st,r]=await api(`/api/jobs/${id}/kill`,{method:'POST'});
 if(st!==200)alert(r.error||JSON.stringify(r));else if(r.killed_processes)$('#err').textContent='';refresh();}
/* the selected job's record, redrawn on every refresh; its log below it is pulled on its own timer */
async function detail(id){const [st,j]=await api('/api/jobs/'+id);if(st!==200||sel!==id)return;const box=$('#dkv');if(!box)return;
 const a=live(j);const btn=(v,t)=>`<button onclick="act(${id},'${v}')">${t}</button>`;
 const stages=(j.stages||[]).length?`<table class="stages"><thead><tr><th>stage</th><th>started</th><th>took</th><th>its last status</th></tr></thead><tbody>${
  j.stages.map(s=>`<tr><td><b>${esc(s.name)}</b></td><td>${local(s.started)}</td><td class="num">${dur(s.started,s.ended)}${s.ended?'':' (now)'}</td><td>${esc(s.text)}</td></tr>`).join('')}</tbody></table>`:'';
 box.innerHTML=`<div class="tools" style="justify-content:space-between"><div><b>#${j.id}</b> <span class="st ${j.state}">${j.state}</span> ${esc(j.name)}</div>
 <div class="tools">${killable(j)?`<button class="kill" style="font-size:13px;padding:4px 8px;margin:0" onclick="killJob(${id})">kill</button>`:''}${a||j.state==='queued'||j.state==='held'||undecided(j)?btn('cancel',j.pid?'release (keep the process)':'cancel'):''}${a&&j.stop_file?btn('stop','stop (STOP file)'):''}
 ${j.state==='queued'?btn('hold','hold'):''}${j.state==='held'?btn('release','release'):''}${ended(j)&&j.state!=='succeeded'&&!j.pid&&(j.argv||[]).length?btn('requeue','requeue (same id)'):''}<button onclick="closeD()">close</button></div></div>
 <div class="kv" style="margin-top:8px">
 <b>doing</b><span>${j.stage?'<b>'+esc(j.stage)+'</b>'+(j.status?' &middot; ':''):''}${esc(j.status)||(j.stage?'':'(nothing reported)')}${j.progress>=0?' ('+Math.round(100*j.progress)+'%)':''}${j.status_time?' <span class="small">'+local(j.status_time)+'</span>':''}</span>
 <b>summary</b><span>${esc(j.summary)}</span>
 <b>last output</b><span class="mono">${esc(j.last_line)||'-'}${j.last_line_time?' <span class="small">'+local(j.last_line_time)+'</span>':''}</span>
 <b>owner</b><span>${esc(j.owner)}</span>
 <b>command</b><span>${j.pid?'external process '+j.pid+(j.log_path?' &middot; following '+esc(j.log_path):''):esc((j.argv||[]).join(' '))}</span>
 <b>resources</b><span>${gb(j.resources.mem_gb)} GB${j.mem_cap&&!j.pid?' (hard cap)':''}, ${j.resources.threads} threads, gpu ${esc(j.resources.gpu)}${j.gpu_assigned?' ('+esc(j.gpu_assigned)+')':''}, slots ${esc((j.resources.slots||[]).join(', ')||'none')}${j.resources.machine?', on machine '+esc(j.resources.machine)+' (its controller runs here)':''}${j.placed?', offloaded to '+esc(j.placed)+' (its controller runs here)':j.resources.offload||j.place?', may be offloaded':''}${j.placement?'<br><span class="small">placed: '+esc(j.placement)+'</span>':''}</span>
 <b>memory</b><span>now ${gb(j.mem_now_gb)} GB, peak ${gb(j.mem_peak_gb)} GB${j.memory_limit_hit?' <b style="color:var(--fail)">hit its cap</b>':''}</span>${typeof claimRow==='function'?claimRow(j):''}
 ${j.memory_prediction?`<b>prediction</b><span>${gb(j.memory_prediction.recommended_gb)} GB (${esc(j.memory_prediction.mode)}, ${j.memory_prediction.complete_samples} complete runs, ${esc(j.memory_prediction.tolerance)} OOM tolerance); ${esc(j.memory_prediction.reason)}<br><span class="small">${esc(j.memory_prediction.key)}; requested ${gb(j.memory_prediction.requested_gb)} GB; ${esc(j.memory_prediction.applies)}</span></span>`:''}
 <b>after</b><span>${esc((j.after||[]).join(', ')||'-')}</span>${(j.after_ended||[]).length?`<b title="runs once these jobs have ended, whatever their outcome">after (ended)</b><span>${esc(j.after_ended.join(', '))}</span>`:''}<b>tags</b><span>${esc((j.tags||[]).join(', ')||'-')}</span>
 <b>times</b><span>submitted ${local(j.submitted)} &middot; started ${local(j.started)||'-'} &middot; ended ${local(j.ended)||'-'} &middot; exit ${j.exit_code}</span>
 ${j.attempt>1?`<b>attempt</b><span>${j.attempt}; before: ${(j.attempts||[]).map(x=>`#${x.attempt} ${esc(x.state)} ${local(x.started)}-${local(x.ended)} (exit ${x.exit_code})`).join(' &middot; ')}</span>`:''}</div>
 ${stages}`;
 if(!a)clearInterval(logTimer);}
async function open(id){sel=id;table();const d=$('#detail');d.classList.add('open');d.innerHTML='<div id="dkv">loading...</div><pre id="log">loading log...</pre>';
 await detail(id);clearInterval(logTimer);
 const pull=async()=>{const r=await fetch(`/api/jobs/${id}/log?bytes=24000`);const t=await r.text();
  const p=$('#log');if(!p||sel!==id)return;const end=p.scrollTop+p.clientHeight>=p.scrollHeight-8;p.textContent=t||'(no log)';if(end)p.scrollTop=p.scrollHeight;};
 pull();logTimer=setInterval(pull,3000);}
function closeD(){sel=null;clearInterval(logTimer);$('#detail').classList.remove('open');table();}
let boardSince=0,boardMessages=[],boardBusy=false,boardPending=null;
function drawBoard(){const to=$('#board-reader').value.trim(),topic=$('#board-filter-topic').value.trim();
 const rows=boardMessages.filter(m=>(!to||m.to===to||m.to==='all')&&(!topic||m.topic===topic));
 $('#board-messages').innerHTML=rows.slice(-200).reverse().map(m=>`<article class="message"><div class="small">#${m.id} · ${esc(m.author)} → ${esc(m.to)} · ${esc(m.topic)} · ${esc(m.time)} · thread #${m.thread}${m.reply_to?' · reply to #'+m.reply_to:''} <button type="button" onclick="replyBoard(${m.id})">Reply</button></div><p>${esc(m.text)}</p></article>`).join('')||'<div class="small">No messages yet.</div>';}
function replyBoard(id){const m=boardMessages.find(x=>x.id===id);if(!m)return;$('#board-reply').value=id;$('#board-to').value=m.author;$('#board-topic').value=m.topic;$('#board-text').focus();}
async function refreshBoard(){if(boardBusy)return;boardBusy=true;try{
 for(let page=0;page<5;page++){const [st,b]=await api(`/api/board?since=${boardSince}&limit=500`);if(st!==200)throw Error(b.error||'Cannot read board');
  if(b.reset){boardMessages=[];}if(b.truncated)$('#board-status').textContent='Showing retained messages; older history is in the journal.';
  const byId=new Map(boardMessages.map(m=>[m.id,m]));for(const m of b.messages)byId.set(m.id,m);
  boardMessages=[...byId.values()].sort((a,b)=>a.id-b.id).slice(-2000);boardSince=b.next_since;if(!b.more)break;
 }drawBoard();}catch(e){$('#board-status').textContent=e.message;}finally{boardBusy=false;}}
$('#board-reader').oninput=drawBoard;$('#board-filter-topic').oninput=drawBoard;
$('#board-form').onsubmit=async e=>{e.preventDefault();const content={author:$('#board-author').value.trim(),to:$('#board-to').value.trim(),topic:$('#board-topic').value.trim(),text:$('#board-text').value,reply_to:Number($('#board-reply').value||0)};
 const signature=JSON.stringify(content);if(!boardPending||boardPending.signature!==signature)boardPending={signature,key:crypto.randomUUID()};
 $('#board-send').disabled=true;try{const [st,b]=await api('/api/board',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({...content,message_key:boardPending.key})});
 if(st!==200&&st!==201)throw Error(b.error||'Post failed');$('#board-text').value='';$('#board-reply').value='';boardPending=null;$('#board-status').textContent=`Posted #${b.id}`;await refreshBoard();
 }catch(err){$('#board-status').textContent=err.message+'; retry uses the same message key.';}finally{$('#board-send').disabled=false;}};
$('#filter').onchange=table;$('#q').oninput=table;refresh();refreshBoard();setInterval(refresh,2000);setInterval(refreshBoard,3000);
</script></body></html>
)HTML";

/* claims (user 2026-10-10: "add a general better mechanism to the orch to adjust claims (from the web interface?) of jobs
 * that are misbehaving"). Its own literal: MSVC refuses one string literal over ~16 KB, and kScript is near that. It comes
 * before kScript in the page; its functions use kScript's globals (jobs, live, gb, esc, api, refresh) only when called. */
static const char *kClaims = R"HTML(<script>
/* a job MISBEHAVES when it holds a claim it does not use while others wait for memory, or commits more than it claimed
   (admission then thinks that memory is free); "claim" changes a waiting or running job's claim: POST /api/jobs/ID/claim */
const claimable=j=>['queued','held','running','stopping'].includes(j.state);
const unusedGB=j=>live(j)?Math.max(0,(j.mem_gb||0)-(j.mem_now_gb||0)):0;
const overGB=j=>live(j)?Math.max(0,(j.mem_now_gb||0)-(j.mem_gb||0)):0;
const isOver=j=>overGB(j)>Math.max(1,0.05*(j.mem_gb||0));
const memWaiters=()=>jobs.filter(j=>j.state==='queued'&&/waiting for memory/.test(j.reason||''));
let capMargin=0.1;
function memFlags(j){let f='';
 if(isOver(j))f+=`<div class="small over" title="it commits more than it claimed: admission counts that memory as free">over its claim by ${gb(overGB(j))}</div>`;
 else if(unusedGB(j)>Math.max(8,0.3*(j.mem_gb||0)))f+=`<div class="small unused" title="claimed but not committed: measured admission lends it out (except the growth guard, kept for the one job that can still grow the most)">${gb(unusedGB(j))} unused</div>`;
 if(j.claim_changed)f+=`<div class="small" title="${esc(local(j.claim_changed.time))}: ${gb(j.claim_changed.from_gb)} -> ${gb(j.claim_changed.to_gb)} GB">claim set by ${esc(j.claim_changed.by||'hand')}</div>`;
 return f+(claimable(j)?`<button class="claim" title="change this job's memory claim" onclick="event.stopPropagation();setClaim(${j.id})">claim</button>`:'');}
/* in the notices: jobs over their claims, and while jobs wait for memory, the running jobs whose claims sit unused */
function claimWarnings(s){const out=[],btn=j=>`<button onclick="setClaim(${j.id})">claim</button>`,nm=j=>esc(String(j.name||'').slice(0,48));
 if(s.memory&&s.memory.cap_margin!=null)capMargin=s.memory.cap_margin;
 const over=jobs.filter(isOver).sort((a,b)=>overGB(b)-overGB(a));
 if(over.length)out.push(`<b>over their claims</b>: ${over.slice(0,4).map(j=>`#${j.id} ${nm(j)} uses ${gb(j.mem_now_gb)} of ${gb(j.mem_gb)} GB ${btn(j)}`).join(' &middot; ')}`);
 const waiters=memWaiters();
 if(waiters.length){const idle=jobs.filter(j=>unusedGB(j)>=4).sort((a,b)=>unusedGB(b)-unusedGB(a));
  out.push(`<b>${waiters.length} job${waiters.length>1?'s wait':' waits'} for memory</b> (the smallest needs ${gb(Math.min(...waiters.map(j=>j.mem_gb||0)))} GB; ${gb(s.memory.available_gb)} GB admittable)${
   idle.length?`; claimed but unused: ${idle.slice(0,4).map(j=>`#${j.id} ${nm(j)} ${gb(unusedGB(j))} of ${gb(j.mem_gb)} GB ${btn(j)}`).join(' &middot; ')}`:''}`);}
 return out;}
/* the detail panel: the claim, its hard cap, the button, and every change kept in the record */
function claimRow(j){const h=j.claim_changes||[],r=j.resources||{};
 return `<b>claim</b><span>${gb(r.mem_gb)} GB${j.mem_limit_gb?` (hard cap ${gb(j.mem_limit_gb)} GB)`:''}${claimable(j)?` <button onclick="setClaim(${j.id})">change claim</button>`:''}${
  h.length?`<div class="small">${h.slice(-6).map(c=>`${local(c.time)} ${gb(c.from_gb)} &rarr; ${gb(c.to_gb)} GB${c.cap_gb?' (cap '+gb(c.cap_gb)+')':''} by ${esc(c.by||'?')} while ${esc(c.state)}${c.reason?': '+esc(c.reason):''}`).join('<br>')}</div>`:''}</span>`;}
async function setClaim(id){const j=jobs.find(x=>x.id===id)||{id,name:'',state:''},a=live(j),capped=a&&j.mem_cap;
 const sug=a?Math.ceil(Math.max(j.mem_peak_gb||0,j.mem_now_gb||0)*1.25+1):(j.mem_gb||1);
 const v=prompt(`Memory claim for job ${id} (${j.name})\n\nNow: claims ${gb(j.mem_gb)} GB${a?`, uses ${gb(j.mem_now_gb)} GB, peak ${gb(j.mem_peak_gb)} GB`:''}.\n`+
  (a?(capped?`It is hard-capped: the cap becomes the claim + ${Math.round(100*capMargin)}%, never below what it commits.\n`:'No hard cap: the claim tells admission how much to keep for it.\n')+'The change lasts for this run.\n'
    :'It is waiting: this becomes its manual claim (automatic sizing stops for it).\n')+
  `\nNew claim in GB${a?' (suggested: peak x 1.25 + 1)':''}:`,String(sug));
 if(v===null)return;const n=Number(String(v).trim());
 if(!(n>0)){alert(`Not a number of GB: ${v}`);return;}
 if(a&&n<(j.mem_peak_gb||0)&&!confirm(`${gb(n)} GB is below this job's peak of ${gb(j.mem_peak_gb)} GB.\n\n${capped?'A capped job that peaks past its cap again fails its allocation.':'Admission may give that memory to other jobs; if this one peaks again, the machine can run short.'}\n\nSet it anyway?`))return;
 const why=prompt('Reason (optional; kept in the job record):','');if(why===null)return;
 note(`job ${id}: setting the claim to ${gb(n)} GB...`);
 const [st,r]=await api(`/api/jobs/${id}/claim`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mem_gb:n,reason:why,by:'dashboard'})});
 if(st!==200){note('');alert(`Job ${id}: the claim did not change.\n\n${r.error||JSON.stringify(r)}`);return;}
 note(`job ${id}: claim ${gb(r.claim_from_gb)} -> ${gb(r.resources.mem_gb)} GB${r.mem_limit_gb?` (hard cap ${gb(r.mem_limit_gb)} GB)`:''}${r.warning?'; '+r.warning:''}`);refresh();}
function note(t){const e=$('#note');if(!e)return;e.textContent=t;clearTimeout(note.timer);if(t)note.timer=setTimeout(()=>{e.textContent='';},20000);}
</script>
)HTML";

/* the cards (2026-10-16; the user: "Why do we have jobs waiting for the pro6000 when I can't figure out what's running on
 * the pro6000?" -- the card said only "busy"). Its own literal, before kScript like kClaims: one line per card with the
 * jobs on it (a click opens the job), how long, whether one of its processes has opened the card yet, the card's own load
 * from the driver, and how many wait for it (hover: who and why; the next job an idle card goes first for is named). */
static const char *kCards = R"HTML(<script>
function gpuLine(g){const c=g.card,nm=x=>esc(String(x||'').slice(0,64)),link=id=>`<a href="#" onclick="event.preventDefault();open(${id})">#${id}</a>`;
 const on=(g.jobs||[]).map(j=>`${link(j.id)} <span class="small" title="${esc(j.owner)}: ${esc(j.name)}">${nm(j.name)} &middot; ${dur(j.started)}${
  j.on_card===false?' &middot; <b style="color:var(--q)" title="none of its processes has the card open: still starting (imports, data), or between GPU phases">not on the card yet</b>'
  :j.on_card===true?' &middot; on the card':''}</span>`).join('<br>');
 const load=!c?'':c.ok?`<span class="small" title="the card itself, from the driver, ${c.age_s} s ago${c.compute_processes!=null?'; processes with it open: '+c.compute_processes:''}">card ${Math.round(c.util_pct)}% &middot; ${gb(c.mem_used_gb)} / ${gb(c.mem_total_gb)} GB</span>`
  :`<span class="small" title="${esc(c.error||'')}">card load unknown</span>`;
 const w=!g.waiting_count?'':`<span class="small" title="${esc((g.waiting||[]).map(q=>`#${q.id} p${q.priority} ${q.name}: ${q.reason}`).join('\n'))}">${g.waiting_count} waiting${g.next_job?' &middot; next '+link(g.next_job):''}</span>`;
 return `<div style="margin:3px 0"><b>${esc(g.name)}</b> <b style="color:${g.busy?'var(--run)':'var(--mut)'}">${g.busy?'busy':'free'}</b>${
  g.locked_by?` <b style="color:var(--fail)" title="a lock job holds this card: nothing else is admitted or adopted onto it">locked by #${g.locked_by}</b>`:''}${
  g.reserved_for?` <b style="color:var(--q)" title="a waiting lock job: nothing else is admitted or adopted onto this card">kept for #${g.reserved_for}</b>`:''}${
  on?`<div>${on}</div>`:''}${load||w?`<div>${[load,w].filter(Boolean).join(' &middot; ')}</div>`:''}</div>`;}
</script>
)HTML";

const std::string &dashboard_html()
{
    /* kClaims and kCards first: their functions exist before kScript's first refresh */
    static const std::string page = std::string(kHead) + kBody + kClaims + kCards + kScript;
    return page;
}

}  // namespace orch
