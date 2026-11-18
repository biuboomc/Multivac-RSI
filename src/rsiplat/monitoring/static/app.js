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
  const number = v => typeof v === 'number' && Number.isFinite(v) ? v.toLocaleString(undefined, {maximumFractionDigits: 2}) : '未知';
  const hours = v => v == null ? '未知' : number(v / 3600) + ' GPU·h';
  function renderUsageOverview() {
    const box = $('usage-overview'); box.replaceChildren();
    const known = state.runs.filter(r => r.usage?.status === 'recorded');
    const total = field => known.length ? known.reduce((sum, r) => sum + r.usage[field], 0) : null;
    [['已记账 Token', number(total('settled_tokens'))], ['未决预留上界', number(total('reserved_tokens'))],
      ['累计已结算卡时', hours(total('gpu_s'))]].forEach(([label, value]) => {
      const card = node('div', undefined, 'usage-card'); card.append(node('span', label, 'muted'), node('strong', value)); box.append(card);
    });
    box.append(node('p', `覆盖 ${known.length} / ${state.runs.length} 个运行的有效账本；合计包含历史运行。预留含结果不明请求，卡时为持有时长，不是 GPU 利用率。`, 'muted'));
  }
  async function select(id) { state.selected = id; state.metric = null; state.source = null; $('raw-rows').replaceChildren(); $('score-receipt').hidden=true; render(); renderSteps(); loadSteps(); loadStructure();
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
      if (r.layer) name.style.paddingLeft = (Math.min(r.layer, 6) * 1.2) + 'em';
      name.append(button, node('div', r.name, 'run-id'));
      if (r.parent_run_id) name.append(node('div', '父运行：' + r.parent_run_id, 'muted'));
      const action = node('td'); action.append(node('div', r.indexing ? '正在索引历史记录' : statuses[r.status] || r.status, 'status ' + r.status), node('div', r.latest_action || '没有已记录动作'));
      const rounds = node('td', String(r.completed_attempts ?? '—') + ' 次完成评测'); rounds.append(node('div', r.selected_attempt ? '选择 ' + r.selected_attempt : '尚无最终选择', 'muted'));
      const heartbeat = node('td', r.heartbeat_age_s == null ? '未接入心跳' : Math.round(r.heartbeat_age_s) + ' 秒前');
      heartbeat.append(node('div', r.historical ? '未接心跳；动作时间 '+date(r.latest_action_at) : date(r.observed_at), 'muted'));
      const usage = node('td', number(r.usage?.settled_tokens) + ' tokens');
      usage.append(node('div', hours(r.usage?.gpu_s), 'muted'));
      if (r.usage?.reserved_tokens) usage.append(node('div', '预留 ≤ ' + number(r.usage.reserved_tokens), 'muted'));
      tr.append(name, action, rounds, usage, heartbeat); $('runs').append(tr);
    });
    renderUsageOverview(); renderDetail(); renderScores(); renderEvents();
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
      info(detail, '已记账 Token / 已结算卡时', number(r.usage?.settled_tokens) + ' / ' + hours(r.usage?.gpu_s));
      info(detail, '最新动作', r.latest_action); info(detail, '动作时间', date(r.latest_action_at));
      info(detail, '研究层', r.layer); info(detail, '所选候选', r.selected_attempt);
      const recent = (r.recent_events || []).filter(e => e.rationale || e.changed_surface).slice(-1)[0];
      if (recent) { info(detail, '修改对象', recent.changed_surface); info(detail, 'Agent 理由', recent.rationale); }
      if (r.observation_error) info(detail, '观测异常', r.observation_error);
      if (r.report && r.report.task_finalization) { const p = node('pre'); p.textContent = JSON.stringify(r.report.task_finalization, null, 2); detail.append(p); }
    } else if (state.tab === 'resources') {
      info(detail, '控制进程', r.controller_pid); info(detail, '最近心跳', date(r.observed_at));
      const u = r.usage || {}, limits = u.limits || {};
      detail.append(node('h3', 'Token 用量与预算'));
      info(detail, '已结算 Token（输入 + 输出）', number(u.settled_tokens));
      info(detail, '未决预留上界（含结果不明）', number(u.reserved_tokens));
      info(detail, '未决请求数 / 结果不明数', number(u.pending_requests) + ' / ' + number(u.uncertain_requests));
      info(detail, '结果不明请求的预留上界', number(u.uncertain_tokens_bound));
      info(detail, '累计 Token 上限', Object.hasOwn(limits, 'llm_tokens') && limits.llm_tokens === null ? '未设累计上限' : number(limits.llm_tokens));
      info(detail, '剩余额度（扣除预留）', Object.hasOwn(limits, 'llm_tokens') && limits.llm_tokens === null ? '未设累计上限' : number(u.remaining_tokens));
      detail.append(node('p', 'Token 为账本记录的总量；输入、输出、推理的独立明细未记录时不推算。结果不明请求的实际用量仍未知。', 'muted'));
      if (u.issue) info(detail, '账本观测异常', u.issue);
      if (u.partial_tail) detail.append(node('p', '有一条尚未写完的记录，当前合计只包含完整记录。', 'muted'));
      detail.append(node('h3', '算力持有与预算'));
      info(detail, '累计已结算卡时（含基础设施故障）', hours(u.gpu_s));
      info(detail, '计入任务预算的卡时', hours(u.charged_gpu_s));
      info(detail, 'GPU 卡时预算', hours(limits.gpu_s));
      info(detail, '并发 GPU 上限 / 单租约 GPU 上限', number(limits.max_concurrent_gpus) + ' / ' + number(limits.max_gpu_per_lease));
      info(detail, '累计排队 / 配置时长（小时）', number(u.queued_s == null ? null : u.queued_s / 3600) + ' / ' + number(u.provisioning_s == null ? null : u.provisioning_s / 3600));
      detail.append(node('p', '卡时在租约结算后入账，尚未结束的持有时长未计入。以下规格是申请值；缓存状态与心跳时间一起阅读，旧记录不能证明当前分配。', 'muted'));
      detail.append(node('h3', '算力申请与租约'));
      if (!(r.resources || []).length) detail.append(node('p', '暂无已记录资源观测；不表示 GPU 使用量为 0。', 'muted'));
      (r.resources || []).forEach(resource => { const block = node('div', undefined, 'resource');
        block.append(node('strong', resource.role || '资源'));
        info(block, '租约', resource.lease_id); info(block, '缓存状态', resource.state);
        info(block, '申请形状', `${resource.requested_gpu ?? '?'} GPU / ${resource.cpu ?? '?'} CPU / ${resource.mem_gb ?? '?'} GB`);
        if (resource.gpu_s != null) info(block, '已结算卡时', hours(resource.gpu_s));
        if (resource.held_s != null) info(block, '已结算持有时长（小时）', number(resource.held_s / 3600));
        info(block, 'GPU 利用率', resource.gpu_utilization == null ? '未测量' : resource.gpu_utilization + '%');
        info(block, '观测来源', resource.request_source || resource.source); detail.append(block);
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
    const base = baselines.filter(p => p.comparison !== false).sort((a,b) => a.observed_at.localeCompare(b.observed_at)).at(-1), last = candidates.at(-1);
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
    s.points.forEach(p=>{const button=node('button',`${p.baseline?(p.comparison===false?'对照 '+p.reference_id:'基线'):p.attempt_id} ${format(p.value)}${p.selected?' · 已选':''}`);
      button.onclick=()=>{$('score-receipt').hidden=false;$('score-receipt').textContent=JSON.stringify(p,null,2);};$('score-points').append(button);});
    const unpositioned = s.points.filter(p=>p.round==null).length;
    if(unpositioned) $('score-note').textContent += ` ${unpositioned} 个分数没有轮次绑定，保留在下方回执中。`;
  }
  // Improvement steps: the best score so far against the tokens the whole stack had spent at each submission.
  const SVG = 'http://www.w3.org/2000/svg';
  const circled = n => n >= 1 && n <= 20 ? String.fromCodePoint(0x245F + n) : '#' + n;
  const tokens = v => !Number.isFinite(v) ? '未知' : v >= 1e6 ? +(v / 1e6).toFixed(v >= 1e8 ? 0 : 2) + 'M' : v >= 1e3 ? Math.round(v / 1e3) + 'k' : String(v);
  const clip = (text, n) => !text ? '' : text.length > n ? text.slice(0, n - 1) + '…' : text;
  function niceTicks(lo, hi, count) {
    const raw = (hi - lo) / Math.max(1, count), mag = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / mag;
    const step = (f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10) * mag, out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(+v.toFixed(10));
    return out;
  }
  // How the loop and the stack changed: run_facts.structure of the stack the selected run belongs to.
  async function loadStructure() {
    const id = state.selected; if (!id) return;
    try { const data = await api(`/api/runs/${id}/structure`); if (id !== state.selected) return; state.structure = data; }
    catch (e) { if (id !== state.selected) return; state.structure = { error: e.message }; }
    state.structureFor = id; renderStructure();
  }
  function renderStructure() {
    const body = $('structure-body'), d = state.structureFor === state.selected ? state.structure : null;
    $('structure-panel').hidden = !state.selected; body.replaceChildren();
    if (!d) { body.append(node('p', '正在读取结构记录…', 'muted')); return; }
    if (d.error) { body.append(node('p', '结构记录暂不可用：' + d.error, 'muted')); return; }
    $('structure-title').textContent = '结构与栈' + (d.root ? ' · ' + d.root : '');
    const section = (title, rows, empty, line) => {
      body.append(node('h3', title));
      if (!rows || !rows.length) { body.append(node('p', empty, 'muted')); return; }
      const list = node('ol'); rows.forEach(r => list.append(node('li', line(r)))); body.append(list);
    };
    if ((d.flagged || []).length) body.append(node('p', '需要关注：' + d.flagged.length + ' 条操作定义或脚本租约越出边界（路径扫描命中，或 CPU>4 / GPU / 挂载）', 'warn'));
    section('栈编辑', d.stack_edits, '没有栈编辑：栈高保持启动时的样子。',
      e => `第 ${e.round} 轮 ${e.op === 'insert' ? '插入' : '移除'} ${e.label}（${e.child_id || '?'}）→ ${e.version || '?'} · ${e.author || '?'} · 高度 ${e.height ?? '未知'}`);
    section('栈拓扑', d.topology, '没有重算层级的记录。',
      t => `第 ${t.round} 轮 高度 ${t.height ?? '未知'}：` + (t.layers || []).map(x => typeof x === 'string' ? x : JSON.stringify(x)).join(' › '));
    section('谁驱动谁', d.drivers, '驱动权没有转手。',
      r => [r.when, r.event, r.run, r.round == null ? '' : '第 ' + r.round + ' 轮', r.from || r.to ? `${r.from || '?'} → ${r.to || '?'}` : '',
            r.holder ? '持有 ' + r.holder : '', r.adopter ? `${r.owner || '?'} 借给 ${r.adopter}` : '', r.reason || ''].filter(Boolean).join(' · '));
    body.append(node('h3', '版本时间线'));
    if (!(d.layers || []).length) body.append(node('p', '没有结构版本记录。', 'muted'));
    (d.layers || []).forEach(layer => {
      body.append(node('p', layer.run, 'muted'));
      const list = node('ol');
      layer.versions.forEach(v => {
        const item = node('li'), more = document.createElement('details'), head = document.createElement('summary');
        head.textContent = `${v.version} · ${v.kind} · ${v.author || '?'} · 第 ${v.round ?? '-'} 轮 · ${v.diff.length} 处变化`;
        more.append(head);
        if (v.note) more.append(node('p', v.note, 'muted'));
        v.diff.forEach(c => more.append(node('div', `${c.position}：${c.change} ${c.operation}` + (c.plugin ? ' · ' + c.plugin : '') + (c.from ? ` · ${c.from} → ${c.to}` : ''))));
        item.append(more); list.append(item);
      });
      body.append(list);
    });
    section('每轮的操作', d.operations, '还没有计划内的操作运行。',
      o => `${o.run} · 第 ${o.round ?? '-'} 轮 ${o.position} · ${o.operation} · ${o.definition || o.plugin} · ${o.structure_version}` + (o.options_digest ? ' · options ' + o.options_digest : ''));
    section('操作定义', d.definitions, '没有以数据定义的操作。',
      x => `第 ${x.round ?? '-'} 轮 ${x.name} · ${x.kind} · ${x.author} · ${x.run} · ` + (x.flags == null ? '未审查' : x.flags.length ? '命中：' + x.flags.map(f => f.names).join('、') : '审查通过'));
    section('脚本租约', d.script_leases, '没有脚本租约。',
      l => `${l.lease_id || '-'} · CPU ${l.cpu} · GPU ${l.gpu} · 网络 ${l.network || '未知'} · 挂载 ${(l.mounts || []).length} · ${l.phases} 段 · ${l.ok ? '成功' : (l.error || '失败')}`);
    section('被拒绝的补丁', d.refused, '没有补丁被拒绝。',
      r => `${r.when} · 第 ${r.round ?? '-'} 轮 · ${r.author} · ${r.code} · ${r.error}`);
  }
  async function loadSteps() {
    const id = state.selected; if (!id) return; state.stepsAt = Date.now();
    try { const data = await api(`/api/runs/${id}/steps`); if (id !== state.selected) return; state.steps = data; }
    catch (e) { if (id !== state.selected) return; state.steps = { status: 'error', error: e.message }; }
    state.stepsFor = id; renderSteps();
  }
  function renderSteps() {
    const r = active(), d = state.stepsFor === state.selected ? state.steps : null, chart = $('steps-chart'), tip = $('steps-tip'), list = $('steps-list');
    $('steps-panel').hidden = !r; chart.querySelector('svg')?.remove(); tip.hidden = true;
    [list, $('steps-summary'), $('steps-key')].forEach(e => e.replaceChildren()); $('steps-note').textContent = '';
    if (!r) return;
    $('steps-title').textContent = '改进阶梯' + (d && d.root ? ' · ' + d.root : '');
    if (!d) { $('steps-note').textContent = '正在读取评测记录与账本…'; return; }
    if (d.status !== 'ok') {
      $('steps-note').textContent = d.status === 'no_scores' ? '这组运行还没有完成的评测；第一个分数出来后出现阶梯图。'
        : d.status === 'ambiguous' ? `这组运行里有 ${d.base_runs} 个各自评测的运行，不合成一张阶梯图。` : '阶梯图暂不可用：' + (d.error || d.status);
      return;
    }
    if (!d.points.length) { $('steps-note').textContent = '评测已开始，但还没有主指标分数。'; return; }
    const fmt = v => d.unit === 'percent' ? (v * 100).toFixed(1) + '%' : Number(v).toPrecision(4);
    const ref = d.points.find(p => p.kind === 'reference'), cands = d.points.filter(p => p.kind === 'candidate');
    const ranked = !!d.direction, steps = ranked ? cands.filter(p => p.improved) : [], top = steps.at(-1) || ref;
    const summary = $('steps-summary');
    summary.append(`${d.metric || '主指标'}（${d.direction === 'maximize' ? '越高越好' : d.direction === 'minimize' ? '越低越好' : '优劣方向未声明，不画阶梯'}）`);
    if (ref) summary.append('：参考 ', node('b', fmt(ref.score)));
    if (ranked && top && top !== ref) summary.append(' → 最佳 ', node('b', fmt(top.score)), `（${circled(top.index)} ${top.attempt_id}）`);
    const failed = d.pending.filter(p => p.state === 'failed').length, waiting = d.pending.length - failed;
    summary.append(`。${cands.length} 次候选评测，${steps.length} 次刷新最佳` + (waiting ? `，${waiting} 次评测中` : '') + (failed ? `，${failed} 次评测失败没出分` : '') + '；全栈已用 ', node('b', tokens(d.total_tokens)), ' token。');

    // Upper-layer decisions get their own lane per layer under the plot, so they never cover a score.
    const lanes = Math.max(0, ...d.layers.map(a => a.layer)), lane = 12, band = lanes ? lanes * lane + 6 : 0;
    const W = Math.max(300, Math.round(chart.clientWidth)), compact = W < 640, H = (compact ? 280 : 380) + band, fs = compact ? 11 : 12;
    const svg = document.createElementNS(SVG, 'svg'); chart.prepend(svg);
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('role', 'img'); svg.setAttribute('aria-label', `${d.metric || '主指标'} 的最佳值随全栈累计 token 的变化`);
    const mk = (tag, attrs, text) => { const e = document.createElementNS(SVG, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text !== undefined) e.textContent = text; svg.append(e); return e; };
    const measure = mk('text', { x: -999, y: -999, 'font-size': fs });
    const textW = s => { measure.textContent = s; return measure.getComputedTextLength() || s.length * fs * .62; };
    // Screen up is always better: a minimized metric's axis is flipped.
    const up = d.direction === 'minimize' ? -1 : 1, scores = d.points.map(p => p.score);
    let lo = Math.min(...scores), hi = Math.max(...scores);
    const pad = Math.max((hi - lo) * .12, Math.abs(hi) * .02, 1e-6); lo -= pad; hi += pad;
    const room = (hi - lo) * (compact ? .2 : .32); if (up > 0) hi += room; else lo -= room;
    const yt = niceTicks(lo, hi, compact ? 4 : 6); lo = Math.min(lo, yt[0]); hi = Math.max(hi, yt.at(-1));
    const xMax = Math.max(1, d.total_tokens, ...[...d.points, ...d.pending, ...d.layers].map(p => p.stack_tokens));
    const xt = niceTicks(0, xMax, compact ? 4 : 7).filter(v => v <= xMax * 1.0001);
    const yLab = v => d.unit === 'percent' ? +(v * 100).toFixed(1) + '%' : String(+v.toPrecision(4));
    const ends = [ref && '参考 ' + fmt(ref.score), ranked && top && top !== ref && '最佳 ' + fmt(top.score)].filter(Boolean);
    const m = { l: Math.ceil(Math.max(textW('L' + lanes), ...yt.map(v => textW(yLab(v))))) + 12, r: Math.ceil(Math.max(0, ...ends.map(textW))) + 14, t: 20, b: 40 + band };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const X = v => m.l + v / xMax * pw, Y = v => m.t + ph * (up > 0 ? (hi - v) / (hi - lo) : (v - lo) / (hi - lo));
    const laneY = layer => m.t + ph + 4 + (layer - .5) * lane;
    yt.forEach(v => { mk('line', { x1: m.l, x2: m.l + pw, y1: Y(v), y2: Y(v), stroke: 'var(--line)' }); mk('text', { x: m.l - 8, y: Y(v), 'text-anchor': 'end', 'dominant-baseline': 'middle', 'font-size': fs, fill: 'var(--muted)' }, yLab(v)); });
    mk('line', { x1: m.l, x2: m.l + pw, y1: m.t + ph, y2: m.t + ph, stroke: 'var(--muted)' });
    for (let k = 1; k <= lanes; k++) mk('text', { x: m.l - 8, y: laneY(k), 'text-anchor': 'end', 'dominant-baseline': 'middle', 'font-size': fs - 1, fill: 'var(--muted)' }, 'L' + k);
    xt.forEach(v => mk('text', { x: X(v), y: m.t + ph + band + 16, 'text-anchor': 'middle', 'font-size': fs, fill: 'var(--muted)' }, tokens(v)));
    mk('text', { x: m.l + pw / 2, y: H - 6, 'text-anchor': 'middle', 'font-size': fs, fill: 'var(--muted)' }, '提交时全栈累计 token（所有层合计）');
    mk('text', { x: m.l, y: 12, 'font-size': fs, fill: 'var(--muted)' }, up > 0 ? '↑ 越高越好' : '↑ 越低越好（纵轴已翻转）');

    // Reference and best lines, labelled at the right end.
    const refY = ref ? Y(ref.score) : null, topY = top ? Y(top.score) : null;
    if (ref) mk('line', { x1: m.l, x2: m.l + pw, y1: refY, y2: refY, stroke: 'var(--muted)', 'stroke-dasharray': '4 3' });
    if (ends.length > 1) mk('line', { x1: m.l, x2: m.l + pw, y1: topY, y2: topY, stroke: 'var(--accent)', 'stroke-dasharray': '4 3', opacity: .5 });
    let ly = [refY, topY];
    if (ends.length > 1 && Math.abs(ly[0] - ly[1]) < fs + 4) { const mid = (ly[0] + ly[1]) / 2, s = (fs + 4) / 2 * Math.sign(ly[0] - ly[1] || 1); ly = [mid + s, mid - s]; }
    if (ref) mk('text', { x: m.l + pw + 6, y: ly[0], 'dominant-baseline': 'middle', 'font-size': fs, fill: 'var(--muted)' }, ends[0]);
    if (ends.length > 1) mk('text', { x: m.l + pw + 6, y: ly[1], 'dominant-baseline': 'middle', 'font-size': fs, 'font-weight': 600, fill: 'var(--fg)' }, ends[1]);

    // Best-so-far line: flat until each new best, then up, out to the stack's current tokens.
    const segs = [], first = ref || steps[0];
    if (ranked && first) {
      let px = X(first.stack_tokens), cur = Y(first.score), path = `M${px},${cur}`;
      steps.filter(p => p !== first).forEach(p => { const x = X(p.stack_tokens), y = Y(p.score);
        segs.push({ x1: px, x2: x, y1: cur, y2: cur }, { x1: x, x2: x, y1: Math.min(y, cur), y2: Math.max(y, cur) }); path += `H${x}V${y}`; px = x; cur = y; });
      segs.push({ x1: px, x2: X(xMax), y1: cur, y2: cur }); path += `H${X(xMax)}`;
      mk('path', { d: path, fill: 'none', stroke: 'var(--accent)', 'stroke-width': 2, 'stroke-linejoin': 'round' });
    }
    const bestAt = t => [...steps].reverse().find(p => p.stack_tokens <= t) || ref || top;
    const marks = [];
    d.layers.forEach(a => { const x = X(a.stack_tokens), y = laneY(a.layer), commit = a.decision === 'commit';
      mk('path', { d: `M${x},${y - 5}L${x + 5},${y + 3.5}H${x - 5}Z`, fill: commit ? 'var(--wait)' : 'var(--surface)', stroke: commit ? 'var(--wait)' : 'var(--muted)', 'stroke-width': 1.2 });
      marks.push({ x, y, r: 6, kind: 'layer', a }); });
    d.pending.forEach(p => { const x = X(p.stack_tokens), b = bestAt(p.stack_tokens), y = b ? Y(b.score) : m.t + ph / 2;
      mk('circle', { cx: x, cy: y, r: 5, fill: 'var(--surface)', stroke: p.state === 'failed' ? 'var(--error)' : 'var(--accent)', 'stroke-width': 1.5, 'stroke-dasharray': '2 2' });
      marks.push({ x, y, r: 9, kind: 'pending', p }); });
    d.points.forEach(p => { const x = X(p.stack_tokens), y = Y(p.score);
      if (p.selected) mk('circle', { cx: x, cy: y, r: 9, fill: 'none', stroke: 'var(--accent)', 'stroke-width': 1.5 });
      if (p.kind === 'reference') mk('circle', { cx: x, cy: y, r: 4, fill: 'var(--surface)', stroke: 'var(--accent)', 'stroke-width': 1.6 });
      else if (!ranked || p.improved) mk('circle', { cx: x, cy: y, r: 5, fill: 'var(--accent)', stroke: 'var(--surface)', 'stroke-width': 2 });
      else mk('path', { d: `M${x - 4},${y - 4}L${x + 4},${y + 4}M${x + 4},${y - 4}L${x - 4},${y + 4}`, stroke: 'var(--muted)', 'stroke-width': 1.6, 'stroke-linecap': 'round' });
      marks.push({ x, y, r: p.improved ? 11 : 9, kind: 'point', p }); });

    // Each new best gets its own words: try spots around the point, keep the first clear of labels, marks and the line.
    const placed = [], boxes = marks.map(k => ({ x1: k.x - 6, x2: k.x + 6, y1: k.y - 6, y2: k.y + 6 }));
    const lines = segs.map(s => ({ x1: Math.min(s.x1, s.x2) - 2, x2: Math.max(s.x1, s.x2) + 2, y1: Math.min(s.y1, s.y2) - 2, y2: Math.max(s.y1, s.y2) + 2 }));
    const hit = (b, all) => all.some(o => b.x1 < o.x2 && b.x2 > o.x1 && b.y1 < o.y2 && b.y2 > o.y1);
    const inside = b => b.x1 >= m.l + 2 && b.x2 <= m.l + pw - 2 && b.y1 >= m.t && b.y2 <= m.t + ph - 2;
    const lh = fs + 5;
    [...steps].reverse().forEach(p => {
      const x = X(p.stack_tokens), y = Y(p.score), what = p.label || p.attempt_id;
      // The longest wording that fits wins; the number alone is the last resort.
      const texts = compact ? [] : [64, 32].map(n => `${circled(p.index)} ${clip(what, n)}`).filter((t, i, all) => all.indexOf(t) === i);
      let choice = null;
      for (const text of texts) {
        const w = textW(text) + 4, spots = [];
        for (let k = 0; k < 5; k++) { const lift = 9 + k * lh; spots.push([x - 8 - w, y - lift - lh, k > 0], [x + 8, y - lift - lh, k > 0], [x - w / 2, y - lift - lh, k > 0]); }
        spots.push([x - 10 - w, y - lh / 2, false], [x + 10, y + 8, false]);
        choice = spots.map(([x1, y1, lead]) => ({ b: { x1, x2: x1 + w, y1, y2: y1 + lh }, lead, text })).find(c => inside(c.b) && !hit(c.b, placed) && !hit(c.b, boxes) && !hit(c.b, lines));
        if (choice) break;
      }
      if (!choice) { const nw = textW(circled(p.index)) + 4; choice = { b: { x1: x - 8 - nw, x2: x - 8, y1: y - 9 - lh, y2: y - 9 }, text: circled(p.index) }; }
      placed.push(choice.b);
      if (choice.lead) mk('line', { x1: x, y1: y - 6, x2: Math.min(Math.max(x, choice.b.x1), choice.b.x2), y2: choice.b.y2, stroke: 'var(--muted)', 'stroke-width': .8 });
      mk('text', { x: choice.b.x1 + 2, y: choice.b.y1 + lh / 2 + 1, 'dominant-baseline': 'middle', 'font-size': fs, fill: 'var(--fg)' }, choice.text);
    });
    measure.remove();

    // Hover and keyboard focus show the full record.
    const describe = k => {
      if (k.kind === 'layer') { const a = k.a; return [`L${a.layer} · 第 ${a.round} 轮 · ${a.decision === 'commit' ? '提交修改 ' + (a.version || '') : a.decision === 'pass' ? '看过，不改' : a.decision}${a.auto ? '（超时自动）' : ''}`,
        `此时全栈 ${tokens(a.stack_tokens)} token · ${date(a.at)}`, a.note || '（没有记录说明）']; }
      const p = k.p;
      if (k.kind === 'pending') return [`${p.attempt_id} · ${p.state === 'failed' ? '评测失败，没有分数' : '已提交，评测中'}`, `提交时全栈 ${tokens(p.stack_tokens)} token`, p.rationale || '（没有记录理由）'];
      return [`${p.kind === 'reference' ? '参考' : circled(p.index)} ${p.attempt_id}${p.selected ? ' · 已选' : ''}`,
        `${fmt(p.score)}${p.kind === 'reference' ? ' · 起点' : p.improved ? ' · 刷新最佳' : p.improved === false ? ' · 未超过当时最佳 ' + fmt(p.best) : ''} · 提交时全栈 ${tokens(p.stack_tokens)} token${p.hours != null ? ' · 第 ' + p.hours.toFixed(1) + ' 小时' : ''}`,
        p.kind === 'reference' ? '未改动的起点' : clip(p.rationale, 600) || '（没有记录理由）'];
    };
    const show = k => {
      tip.replaceChildren(...describe(k).map((line, i) => node('div', line, i === 0 ? 'tip-title' : i === 1 ? 'muted' : undefined))); tip.hidden = false;
      const scale = chart.clientWidth / W, cw = chart.clientWidth, tw = tip.offsetWidth, th = tip.offsetHeight;
      let left = k.x * scale + 12, topPx = k.y * scale - th - 10;
      if (left + tw > cw) left = k.x * scale - tw - 12;
      if (left < 0) left = Math.max(0, Math.min(cw - tw, k.x * scale - tw / 2));
      if (topPx < 0) topPx = k.y * scale + 14;
      tip.style.left = left + 'px'; tip.style.top = topPx + 'px';
    };
    marks.forEach(k => { const c = mk('circle', { cx: k.x, cy: k.y, r: k.r, class: 'hit', tabindex: 0 });
      c.addEventListener('pointerenter', () => show(k)); c.addEventListener('focus', () => show(k));
      c.addEventListener('pointerleave', () => { tip.hidden = true; }); c.addEventListener('blur', () => { tip.hidden = true; }); });

    [['line', '━', '最佳值（阶梯）'], ['gain', '●', '刷新最佳'], ['plain', '×', '未刷新'], ['gain', '○', '评测中'], ['failed', '○', '评测失败'], ['commit', '▲', '上层提交修改'], ['plain', '△', '上层看过不改'], ['plain', '┄', '参考']]
      .forEach(([cls, glyph, label]) => { const item = node('span'); item.append(node('i', glyph, cls), label); $('steps-key').append(item); });
    $('steps-note').textContent = '横轴是每次提交那一刻全栈（所有层）已结算的 token。标注是 Agent 提交评测时自己写的理由的第一句；上层标记来自该层每次激活的决定和说明。悬停、聚焦或看下方列表可读全文；每 30 秒刷新。';

    // The same events as a list, in token order, with the full text.
    const entries = [...d.points.map(p => ({ t: p.stack_tokens, at: p.submitted_at, kind: 'point', p })), ...d.pending.map(p => ({ t: p.stack_tokens, at: p.submitted_at, kind: 'pending', p })),
      ...d.layers.map(a => ({ t: a.stack_tokens, at: a.at, kind: 'layer', a }))].sort((a, b) => a.t - b.t || a.at.localeCompare(b.at));
    entries.forEach(e => {
      const [title, meta] = describe(e), li = node('li'), head = node('div'), item = e.p || e.a;
      let glyph, cls = 'plain', what, full = e.kind === 'layer' ? item.note : item.rationale;
      if (e.kind === 'layer') { glyph = item.decision === 'commit' ? '▲' : '△'; cls = item.decision === 'commit' ? 'commit' : cls; what = title + (item.note ? '：' + clip(item.note, 140) : ''); }
      else if (e.kind === 'pending') { glyph = '○'; cls = item.state === 'failed' ? 'failed' : cls; what = item.label || item.attempt_id; }
      else if (item.kind === 'reference') { glyph = '参考'; what = '未改动的起点'; full = null; }
      else { glyph = circled(item.index); cls = item.improved ? 'gain' : cls; what = item.label || item.attempt_id; }
      head.append(node('span', glyph, 'mark ' + cls), node('span', what, 'what'));
      li.append(head, node('div', e.kind === 'layer' ? meta : e.kind === 'pending' ? `${title} · ${meta}` : `${item.attempt_id}${item.selected ? ' · 已选' : ''} · ${meta}`, 'muted'));
      if (full && full.length > (e.kind === 'layer' ? 140 : (what || '').length)) {
        const more = node('details');
        more.append(node('summary', '全文'), node('div', full + (e.kind !== 'layer' && item.changed_surface ? `\n\n修改对象：${item.changed_surface}` : ''), 'full'));
        li.append(more);
      }
      list.append(li);
    });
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
      $('error').hidden=true;$('connection').textContent='已更新 '+new Date().toLocaleTimeString()+' · 每 3 秒读取 · 只读文件观测';render();
      if(state.selected&&(state.stepsFor!==state.selected||Date.now()-(state.stepsAt||0)>30000))loadSteps();}}
    catch(e){error(e);$('connection').textContent='连接中断；显示最后成功观测';}finally{setTimeout(poll,3000);}}
  ['summary','raw','resources'].forEach(tab=>$('tab-'+tab).onclick=()=>{state.tab=tab;renderDetail();if(tab==='raw')loadSources();});
  $('filter').onchange=()=>{state.page=0;render();};$('search').oninput=()=>{state.page=0;render();};$('metric').onchange=()=>{state.metric=$('metric').value;$('score-receipt').hidden=true;renderScores();};
  $('previous').onclick=()=>{state.page--;render();};$('next').onclick=()=>{state.page++;render();};
  $('source').onchange=()=>{state.source=$('source').value;resetSource();};$('member').onchange=()=>{state.member=$('member').value;state.cursor=0;$('raw-rows').replaceChildren();nextRaw();};$('raw-next').onclick=nextRaw;
  $('follow').onclick=()=>{state.following=!state.following;$('follow').setAttribute('aria-pressed',String(state.following));$('follow').textContent=state.following?'暂停画面更新':'恢复画面更新';};
  new ResizeObserver(()=>renderScores()).observe($('chart'));
  let stepsWidth=0;new ResizeObserver(()=>{const w=$('steps-chart').clientWidth;if(w!==stepsWidth){stepsWidth=w;renderSteps();}}).observe($('steps-chart'));poll();
})();
