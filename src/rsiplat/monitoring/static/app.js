/* A read-only client of monitor.api.v1. All record text uses textContent. */
(() => {
  const $ = id => document.getElementById(id);
  const state = { runs: [], selected: null, tab: 'summary', metric: null, following: true,
    source: null, member: null, cursor: 0, generation: null, rawBusy: false, page: 0, rawVersion: 0 };
  const statuses = { running: '控制进程在线', active: '近期有动作 / 进程待确认', completed: '已结束', failed: '已失败', unknown: '状态待确认' };
  function node(tag, text, cls) { const n = document.createElement(tag); if (text !== undefined) n.textContent = text; if (cls) n.className = cls; return n; }
  function date(v) { const d = new Date(v); return v && !Number.isNaN(d.getTime()) ? d.toLocaleString() : '未知'; }
  function active() { return state.runs.find(r => r.id === state.selected); }
  async function api(path) {
    const response = await fetch(path, { cache: 'no-store', signal: AbortSignal.timeout(20000) });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || '读取失败');
    return data;
  }
  function info(container, label, value) { const row = node('div', undefined, 'info'); row.append(node('span', label, 'muted'), node('span', value == null ? '未知' : String(value))); container.append(row); }
  async function select(id) { state.selected = id; state.metric = null; state.source = null; $('raw-rows').replaceChildren(); $('score-receipt').hidden=true; render();
    try {const detail=await api('/api/runs/'+id);if(state.selected!==id)return;state.runs=state.runs.map(r=>r.id===id?detail:r);render();if(state.tab==='raw')loadSources();}catch(e){error(e);}}
  function error(e) { $('error').hidden = false; $('error').textContent = '观测不可用：' + e.message + '。保留最后画面，不推断任务停止。'; }
  function render() {
    const count = k => state.runs.filter(r => r.status === k).length;
    $('counts').textContent = `全部 ${state.runs.length} · 心跳在线 ${count('running')} · 近期动作 ${count('active')} · 待确认 ${count('unknown')}`;
    const search = $('search').value.toLowerCase(), filter = $('filter').value;
    const rows = state.runs.filter(r => (!search || (r.name + ' ' + r.task).toLowerCase().includes(search)) &&
      (filter === 'all' || filter === 'running' && ['running','active'].includes(r.status) || filter === 'attention' && ['failed', 'unknown'].includes(r.status)));
    $('empty').hidden = !!rows.length; $('runs').replaceChildren();
    state.page=Math.max(0,Math.min(state.page,Math.ceil(rows.length/8)-1));
    $('previous').disabled=state.page===0; $('next').disabled=(state.page+1)*8>=rows.length;
    $('page-info').textContent=rows.length?`${state.page*8+1}–${Math.min((state.page+1)*8,rows.length)} / ${rows.length}`:'0 / 0';
    rows.slice(state.page*8,(state.page+1)*8).forEach(r => {
      const tr = node('tr'); tr.classList.toggle('selected', r.id === state.selected);
      const name = node('td'), button = node('button', r.task || r.name, 'run-name'); button.onclick = () => select(r.id);
      name.append(button, node('div', r.name, 'run-id'));
      if (r.parent_run_id) name.append(node('div', '父运行：' + r.parent_run_id, 'muted'));
      const action = node('td'); action.append(node('div', r.indexing ? '正在索引历史记录' : statuses[r.status] || r.status, 'status ' + r.status), node('div', r.latest_action || '没有已记录动作'));
      const rounds = node('td', String(r.completed_attempts ?? '—') + ' 次完成评测'); rounds.append(node('div', r.selected_attempt ? '选择 ' + r.selected_attempt : '尚无最终选择', 'muted'));
      const heartbeat = node('td', r.heartbeat_age_s == null ? '未接入心跳' : Math.round(r.heartbeat_age_s) + ' 秒前');
      heartbeat.append(node('div', r.historical ? '未接心跳；动作时间 '+date(r.latest_action_at) : date(r.observed_at), 'muted'));
      tr.append(name, action, rounds, heartbeat); $('runs').append(tr);
    });
    renderDetail(); renderScores(); renderEvents();
  }
  function renderDetail() {
    const r = active(), detail = $('detail'); detail.replaceChildren();
    $('detail-title').textContent = r ? (r.task || r.name) + ' / ' + r.name : '选择一个运行';
    ['summary', 'raw', 'resources'].forEach(t => $('tab-' + t).setAttribute('aria-selected', String(t === state.tab)));
    detail.setAttribute('aria-labelledby', 'tab-' + state.tab);
    $('raw-controls').hidden = $('raw-rows').hidden = state.tab !== 'raw' || !r;
    if (!r) return;
    if (state.tab === 'summary') {
      info(detail, '当前状态', statuses[r.status]); info(detail, 'Agent 会话', r.agent_status);
      info(detail, '最新动作', r.latest_action); info(detail, '动作时间', date(r.latest_action_at));
      info(detail, '研究层', r.layer); info(detail, '所选候选', r.selected_attempt);
      const recent = (r.recent_events || []).filter(e => e.rationale || e.changed_surface).slice(-1)[0];
      if (recent) { info(detail, '修改对象', recent.changed_surface); info(detail, 'Agent 理由', recent.rationale); }
      if (r.observation_error) info(detail, '观测异常', r.observation_error);
      if (r.report && r.report.task_finalization) { const p = node('pre'); p.textContent = JSON.stringify(r.report.task_finalization, null, 2); detail.append(p); }
    } else if (state.tab === 'resources') {
      info(detail, '控制进程', r.controller_pid); info(detail, '最近心跳', date(r.observed_at));
      if (!(r.resources || []).length) detail.append(node('p', '暂无已记录资源观测；不表示 GPU 使用量为 0。', 'muted'));
      (r.resources || []).forEach(resource => { const block = node('div', undefined, 'resource');
        block.append(node('strong', resource.role || '资源'));
        info(block, '租约', resource.lease_id); info(block, '缓存状态', resource.state);
        info(block, '申请形状', `${resource.requested_gpu ?? '?'} GPU / ${resource.cpu ?? '?'} CPU / ${resource.mem_gb ?? '?'} GB`);
        info(block, 'GPU 利用率', resource.gpu_utilization == null ? '未测量' : resource.gpu_utilization + '%');
        info(block, '观测来源', resource.source); detail.append(block);
      });
    } else { detail.append(node('p', '逐条查看已记录事件。历史原生归档如已脱敏会明确标注，不将其称为无损原件。', 'muted')); }
  }
  function renderEvents() {
    const events = state.runs.flatMap(r => (r.recent_events || []).map(e => ({ ...e, run: r })));
    events.sort((a, b) => (Date.parse(b.ts) || 0) - (Date.parse(a.ts) || 0)); $('events').replaceChildren();
    events.slice(0, 35).forEach(e => { const item = node('div', undefined, 'event');
      const button = node('button', e.run.name); button.onclick = () => select(e.run.id);
      item.append(button, node('div', date(e.ts) + ' · ' + (e.event || e.op || '事件'), 'muted'));
      if(e.source)item.append(node('div',e.source+':'+e.offset,'muted'));
      const text = [e.attempt_id, e.role, e.lease_id, e.error_type, e.stop_reason, e.execution_status].filter(Boolean).join(' · ');
      if (text) item.append(node('div', text)); $('events').append(item);
    });
  }
  function renderScores() {
    const r = active(), sets = r && r.score_series || []; $('score-panel').hidden = !r;
    $('metric').replaceChildren(); $('chart').replaceChildren(); $('score-summary').replaceChildren(); $('score-points').replaceChildren();
    if (!r) return;
    $('score-title').textContent = (r.task || r.name) + ' · 外部评测分数';
    sets.forEach(s => { const option = node('option', `${s.metric} / ${s.split} / ${s.phase}`); option.value = s.id; $('metric').append(option); });
    if (!sets.some(s => s.id === state.metric)) state.metric = sets[0] && sets[0].id;
    $('metric').value = state.metric || ''; const s = sets.find(s => s.id === state.metric);
    if (!s) { $('score-note').textContent = '尚无已完成外部评测回执。等待中或失败的评测不记作 0 分。'; return; }
    const baselines = s.points.filter(p => p.baseline), candidates = s.points.filter(p => !p.baseline);
    const base = [...baselines].sort((a,b) => a.observed_at.localeCompare(b.observed_at)).at(-1), last = candidates.at(-1);
    const format = v => s.unit === 'percent' ? (v * 100).toFixed(2) + '%' : Number(v).toPrecision(5);
    let best = null;
    if (['maximize', 'minimize'].includes(s.direction) && candidates.length) best = candidates.reduce((a,b) => s.direction === 'maximize' ? (b.value > a.value ? b : a) : (b.value < a.value ? b : a));
    [['参考基线（最近）', base], ['最近候选', last], ['候选最佳', best]].forEach(([label, point]) => $('score-summary').append(node('span', label + '：' + (point ? format(point.value) : '—'))));
    $('score-note').textContent = `协议 ${s.evaluator || '未声明'} · split ${s.split} · ${s.phase} · ${s.direction || '优劣方向未配置'}。` + (s.comparable ? '虚线为基线；仅同协议已编号轮次连线。' : '缺少协议或 split 标识，仅显示独立分数，不连线。');
    const known = s.points.filter(p => p.round != null), width = Math.max(240, $('chart').clientWidth), height = 245;
    const left = 58, right = 24, top = 28, bottom = 43, pw = width - left - right, ph = height - top - bottom;
    const values = s.points.map(p => p.value), low = Math.min(...values), high = Math.max(...values), pad = Math.max((high - low) * .3, Math.abs(high) * .04, .01);
    const inRange=Array.isArray(s.range)&&s.range.length===2&&low>=s.range[0]&&high<=s.range[1];
    const ylow = inRange?Math.max(s.range[0],low-pad):low-pad, yhigh = inRange?Math.min(s.range[1],high+pad):high+pad, maxRound = Math.max(1, ...known.map(p => p.round));
    const x = i => left + pw * i / maxRound, y = v => top + ph * (1 - (v - ylow) / (yhigh - ylow));
    const ns = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(ns, 'svg'); svg.setAttribute('viewBox', `0 0 ${width} ${height}`); svg.setAttribute('role','img'); svg.setAttribute('aria-label',s.metric + ' 外部评测分数与基线');
    function mark(tag, attrs, text) { const el = document.createElementNS(ns, tag); Object.entries(attrs).forEach(([k,v]) => el.setAttribute(k,v)); if(text !== undefined) el.textContent = text; svg.append(el); return el; }
    mark('text', {x:left,y:15}, `${s.metric} (${s.unit}) · 局部纵轴`);
    for(let i=0;i<4;i++){const v=ylow+(yhigh-ylow)*i/3, yy=y(v);mark('line',{x1:left,x2:width-right,y1:yy,y2:yy,stroke:'var(--line)'});mark('text',{x:left-8,y:yy+4,'text-anchor':'end'},s.unit==='percent'?(v*100).toFixed(1):v.toPrecision(3));}
    baselines.forEach(p => mark('line',{x1:left,x2:width-right,y1:y(p.value),y2:y(p.value),stroke:'var(--muted)','stroke-dasharray':'5 4'}));
    const line = known.filter(p=>!p.baseline); let d='', previous=null;
    if(s.comparable) line.forEach(p=>{d+=(previous!==null && p.round===previous+1?' L':' M')+x(p.round)+' '+y(p.value);previous=p.round;});
    mark('path',{d,fill:'none',stroke:'var(--accent)','stroke-width':2});
    known.forEach(p=>{const dot=mark('circle',{cx:x(p.round),cy:y(p.value),r:p.selected?6:4,fill:p.baseline?'var(--muted)':'var(--accent)'});const title=document.createElementNS(ns,'title');title.textContent=`${p.attempt_id}: ${format(p.value)} / n=${p.samples??'未知'}`;dot.append(title);});
    const ticks = maxRound <= 6 ? Array.from({length:maxRound+1},(_,i)=>i) : [0,Math.round(maxRound/3),Math.round(2*maxRound/3),maxRound];
    ticks.forEach(i=>mark('text',{x:x(i),y:height-22,'text-anchor':i===0?'start':i===maxRound?'end':'middle'},i===0?'基线':'第 '+i+' 轮'));
    mark('text',{x:width-right,y:height-4,'text-anchor':'end'},'研究轮次 →'); $('chart').append(svg);
    s.points.forEach(p=>{const button=node('button',`${p.baseline?'基线':p.attempt_id} ${format(p.value)}${p.selected?' · 已选':''}`);
      button.onclick=()=>{$('score-receipt').hidden=false;$('score-receipt').textContent=JSON.stringify(p,null,2);};$('score-points').append(button);});
    const unpositioned = s.points.filter(p=>p.round==null).length;
    if(unpositioned) $('score-note').textContent += ` ${unpositioned} 个分数没有轮次绑定，保留在下方回执中。`;
  }
  async function loadSources() {
    const run = state.selected;
    try { const {sources} = await api(`/api/runs/${run}/sources`); if(run!==state.selected)return;
      state.sources=sources; $('source').replaceChildren(); $('raw-rows').replaceChildren();
      sources.forEach(s=>{const option=node('option',s.path+' / '+s.content);option.value=s.id;$('source').append(option);});
      if(!sources.length){$('raw-content').textContent='尚无可读轨迹来源；未伪造原始消息。';return;}
      state.source=sources[0].id; await resetSource();
    } catch(e){error(e);}
  }
  async function resetSource() {
    const version=++state.rawVersion;state.rawBusy=false;
    state.cursor=0;state.generation=null;state.member=null;$('raw-rows').replaceChildren();$('member').replaceChildren();
    const source=(state.sources||[]).find(s=>s.id===state.source);if(!source)return;
    $('member-label').hidden=source.kind!=='archives';
    try {if(source.kind==='archives') {const data=await api(`/api/runs/${state.selected}/sources/${state.source}`);if(version!==state.rawVersion)return;data.members.forEach(m=>{const option=node('option',m);option.value=m;$('member').append(option);});state.member=data.members[0];$('raw-content').textContent=data.content==='sanitized'?'原生归档：历史脱敏版本（不是无损原件）':data.content==='original'?'原生归档：原始记录':'原生归档：保留方式未声明';}
      else $('raw-content').textContent=source.content==='projected'?'平台事件摘要；完整消息请切换原生来源':'原始记录；保留原有字段';await nextRaw();
    }catch(e){error(e);}
  }
  async function nextRaw() {
    if(state.rawBusy||!state.source)return;state.rawBusy=true;
    const run=state.selected,source=state.source,version=state.rawVersion;
    try{const q=new URLSearchParams({after:state.cursor,limit:40});if(state.member)q.set('member',state.member);if(state.generation)q.set('generation',state.generation);
      const page=await api(`/api/runs/${run}/sources/${source}?${q}`);if(run!==state.selected||source!==state.source||version!==state.rawVersion)return;
      state.cursor=page.next;state.generation=page.generation||null;
      page.rows.forEach(row=>{const item=node('details');item.append(node('summary',`#${row.offset} ${row.record.event||row.record.type||row.record.op||'record'}`));const pre=node('pre');pre.textContent=JSON.stringify(row.record,null,2);item.append(pre);$('raw-rows').append(item);});
      while($('raw-rows').children.length>400)$('raw-rows').firstElementChild.remove();
      if(page.issues&&page.issues.length)$('raw-content').textContent+=' · '+page.issues.join(', ');
    }catch(e){if(version===state.rawVersion)error(e);}finally{if(version===state.rawVersion)state.rawBusy=false;}
  }
  async function poll(){try{if(state.following){const data=await api('/api/runs');state.runs=data.runs.sort((a,b)=>(a.status==='running'?-1:0)-(b.status==='running'?-1:0)||(Date.parse(b.latest_action_at)||0)-(Date.parse(a.latest_action_at)||0));
      if(!state.runs.some(r=>r.id===state.selected))state.selected=state.runs[0]?.id||null;
      $('error').hidden=true;$('connection').textContent='已更新 '+new Date().toLocaleTimeString()+' · 每 3 秒读取 · 只读文件观测';render();}}
    catch(e){error(e);$('connection').textContent='连接中断；显示最后成功观测';}finally{setTimeout(poll,3000);}}
  ['summary','raw','resources'].forEach(tab=>$('tab-'+tab).onclick=()=>{state.tab=tab;renderDetail();if(tab==='raw')loadSources();});
  $('filter').onchange=()=>{state.page=0;render();};$('search').oninput=()=>{state.page=0;render();};$('metric').onchange=()=>{state.metric=$('metric').value;$('score-receipt').hidden=true;renderScores();};
  $('previous').onclick=()=>{state.page--;render();};$('next').onclick=()=>{state.page++;render();};
  $('source').onchange=()=>{state.source=$('source').value;resetSource();};$('member').onchange=()=>{state.member=$('member').value;state.cursor=0;$('raw-rows').replaceChildren();nextRaw();};$('raw-next').onclick=nextRaw;
  $('follow').onclick=()=>{state.following=!state.following;$('follow').setAttribute('aria-pressed',String(state.following));$('follow').textContent=state.following?'暂停画面更新':'恢复画面更新';};
  new ResizeObserver(()=>renderScores()).observe($('chart'));poll();
})();
