/* Local CAD workspace. Browser storage holds UI preferences only. */
'use strict';

(() => {
  const $ = id => document.getElementById(id);
  const STORAGE = 'brep-agent-preferences-v1';
  const ongoing = new Set(['queued', 'running', 'cancel_requested']);
  const retryable = new Set(['failed', 'cancelled', 'interrupted']);
  const states = {queued:'排队中', running:'运行中', cancel_requested:'正在取消',
    succeeded:'已完成', failed:'失败', cancelled:'已取消', interrupted:'已中断'};
  const stages = {snapshot_loaded:'读取识别快照', recognizing:'识别 STEP 几何', recognized:'识别完成',
    planning:'理解工艺问题', measuring:'核对几何证据', organizing:'整理引用与解释', reporting:'生成报告',
    annotation_unavailable:'人工标注无法读取', proposal_approved:'批准为草稿', proposal_rejected:'拒绝建议'};
  const patchLabels = {split:'拆分实例', merge:'合并实例', class:'更改类别'};
  const layerLabels = {query:'原始查询',geometry:'孔几何候选',confirmed:'已确认的人工标注'};
  const palette = ['#d98a39','#138b7b','#5289bb','#a16baa','#b86b60','#578e55'];
  const focusColor = '#edbe51';

  function readPreferences() {
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE));
      return saved && typeof saved === 'object' && !Array.isArray(saved) ? saved : {};
    }
    catch { return {}; }
  }
  const prefs = readPreferences();
  const state = {
    projects:[], project:null, task:null, runs:new Map(), proposals:new Map(), artifacts:new Map(),
    recognition:new Map(), current:null, reference:null, scope:'current', selected:new Set(),
    pinned:null, shown:null, viewKey:null, evidenceLayer:'model', drafts:[], selectedArtifact:null,
    busy:false, epoch:0, viewEpoch:0, draftEpoch:0, timer:null,
  };
  let viewer;

  function h(tag, classname = '', label = '') {
    const node = document.createElement(tag);
    if (classname) node.className = classname;
    node.textContent = label;
    return node;
  }
  function button(label, handler, classname = '') {
    const node = h('button', classname, label);
    node.type = 'button';
    node.onclick = handler;
    return node;
  }
  function note(id, text = '', error = false) {
    $(id).textContent = text;
    $(id).toggleAttribute('data-error', error);
  }
  function connection(on) {
    $('connection').dataset.online = String(on);
    $('connection').lastElementChild.textContent = on ? '本地工作区' : '连接中断';
  }
  function current(epoch) { return epoch === state.epoch; }
  function scoped(path, extra = {}) {
    return path + '?' + new URLSearchParams({project_id:state.project.id, ...extra});
  }
  function requestId() {
    return typeof crypto.randomUUID === 'function' ? crypto.randomUUID() :
      Array.from(crypto.getRandomValues(new Uint8Array(16)), x => x.toString(16).padStart(2, '0')).join('');
  }
  async function request(path, body) {
    const headers = {}, options = {headers, cache:'no-store', credentials:'same-origin'};
    if (body !== undefined) {
      options.method = 'POST';
      if (body instanceof FormData) options.body = body;
      else { headers['Content-Type'] = 'application/json'; options.body = JSON.stringify(body); }
    }
    const response = await fetch('/api/agent' + path, options);
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const error = new Error(typeof data.error === 'string' ? data.error : data.error?.message ||
        data.message || '请求未完成（' + response.status + '）');
      error.status = response.status;
      throw error;
    }
    return data;
  }
  function findPart(id) { return state.project?.parts?.find(item => item.id === id); }
  function artifactId(part) { return state.recognition.get(part?.id) || part?.recognition_artifact_id; }
  function activeRun() { return [...state.runs.values()].some(run => ongoing.has(run.state)); }
  function writePreferences() {
    try { localStorage.setItem(STORAGE, JSON.stringify(prefs)); } catch {}
  }
  function persist() {
    prefs.projectId = state.project?.id;
    if (state.project) {
      if (!prefs.projects || typeof prefs.projects !== 'object') prefs.projects = {};
      const location = {current:state.current, reference:state.reference, scope:state.scope};
      prefs.projects[state.project.id] = {...location, task:state.task?.id};
      if (state.task) {
        if (!prefs.tasks || typeof prefs.tasks !== 'object') prefs.tasks = {};
        prefs.tasks[state.task.id] = location;
      }
    }
    writePreferences();
  }
  function viewKey(id) { return [state.project?.id,state.task?.id || '',id].join('/'); }
  function rememberView(changes) {
    const key = state.viewKey;
    if (!key || !state.shown || key !== viewKey(state.shown.id)) return;
    if (!prefs.views || typeof prefs.views !== 'object') prefs.views = {};
    const previous = prefs.views[key];
    delete prefs.views[key];
    prefs.views[key] = {...previous,...changes};
    const entries = Object.keys(prefs.views);
    for (const expired of entries.slice(0,Math.max(0,entries.length - 75))) delete prefs.views[expired];
    writePreferences();
  }
  function applyLocation(location) {
    state.current = findPart(location.current)?.id || state.current;
    state.reference = location.reference === state.current ? null : findPart(location.reference)?.id || null;
    state.scope = location.scope === 'reference' && state.reference ? 'reference' : 'current';
  }
  function reset() {
    clearTimeout(state.timer);
    state.epoch++;
    state.viewEpoch++;
    state.busy = false;
    state.pinned = null;
    state.evidenceLayer = 'model';
    state.selected.clear();
    state.selectedArtifact = null;
    note('composer-status');
    return state.epoch;
  }
  function timestamp(value) {
    const date = new Date(value);
    return Number.isNaN(date.valueOf()) ? '' : date.toLocaleString('zh-CN',
      {month:'numeric',day:'numeric',hour:'2-digit',minute:'2-digit'});
  }
  function selectRecord(label, icon, selected, action) {
    const node = button('', action, 'record');
    const mark = h('i', '', icon);
    mark.setAttribute('aria-hidden', 'true');
    node.append(mark, h('span', '', label));
    node.title = label;
    if (selected) node.setAttribute('aria-current','true');
    return node;
  }
  function renderCatalog() {
    $('project-list').replaceChildren(...(state.projects.length ? state.projects.map(project =>
      selectRecord(project.name,'▱',state.project?.id === project.id,() => {
        if (state.project?.id !== project.id) openProject(project.id);
      })) : [h('p','list-empty','尚无项目')]));
    $('asset-section').hidden = $('task-section').hidden = !state.project;
    $('upload-step').disabled = $('new-task').disabled = state.busy;
    const parts = state.project?.parts || [];
    $('part-list').replaceChildren(...(parts.length ? parts.map(part => {
      const row = h('div','part-row');
      const pick = selectRecord(part.filename,'◇',false,() => choosePart('current', part.id));
      pick.className = 'part-pick';
      pick.setAttribute('aria-pressed',String(part.id === state.current));
      pick.setAttribute('aria-label','将 ' + part.filename + ' 设为当前零件');
      const ref = part.id === state.reference;
      const other = button(ref ? '已对照' : '对照',() => choosePart('reference', ref ? null : part.id),'role-button');
      other.setAttribute('aria-pressed',String(ref));
      other.setAttribute('aria-label',(ref ? '移除对照 ' : '设为对照 ') + part.filename);
      other.disabled = part.id === state.current;
      row.append(pick, other);
      return row;
    }) : [h('p','list-empty','导入 STEP 后可选择当前件和对照件。')]));
    const tasks = state.project?.tasks || [];
    $('task-list').replaceChildren(...(tasks.length ? [...tasks].reverse().map(task =>
      selectRecord(task.title,'≡',state.task?.id === task.id,() => openTask(task.id))) :
      [h('p','list-empty','识别或提交问题时会创建任务。')]));
  }
  function renderControls() {
    const part = findPart(state.current), busy = state.busy || activeRun();
    $('task-title').textContent = state.task?.title || (state.project ? '新任务' : '新建项目');
    $('project-crumb').textContent = state.project?.name || '工作空间';
    $('recognize').disabled = !part || busy;
    $('reload-task').disabled = !state.project || state.busy;
    $('question').disabled = !part;
    $('send-question').disabled = !part || busy || !$('question').value.trim();
    $('composer-context').textContent = part ? part.filename +
      (state.selected.size ? ' · 已选 ' + state.selected.size + ' 面' : '') : '请先导入 STEP';
    for (const prompt of $('composer-suggestions').children) {
      prompt.disabled = !part || (prompt.hasAttribute('data-needs-reference') && !state.reference);
    }
  }
  function renderAll() { renderCatalog(); renderControls(); renderTimeline(); }
  function choosePart(scope, id) {
    if (id && !findPart(id)) return;
    if (scope === 'current') {
      if (id !== state.current) { state.selected.clear(); state.selectedArtifact = null; $('question').value = ''; }
      state.current = id;
      if (state.reference === id) state.reference = null;
      readDrafts();
    } else {
      if (id === state.current) return;
      state.reference = id;
    }
    chooseScope(scope === 'reference' && id ? 'reference' : 'current');
    persist();
    renderAll();
  }
  async function openProject(id) {
    const epoch = reset();
    Object.assign(state,{project:null,task:null,current:null,reference:null,scope:'current',drafts:[]});
    for (const name of ['runs','proposals','artifacts','recognition']) state[name].clear();
    $('question').value = '';
    renderAll();
    drawDrafts();
    loadEvidence();
    if (!id) { persist(); return; }
    try {
      const {project} = await request('/projects/' + id);
      if (!current(epoch)) return;
      state.project = project;
      const saved = prefs.projects?.[id] || {};
      state.current = project.parts?.[0]?.id || null;
      applyLocation(saved);
      note('catalog-status');
      const task = project.tasks?.find(item => item.id === saved.task) || project.tasks?.at(-1);
      if (task) await openTask(task.id);
      else { persist(); renderAll(); loadEvidence(); readDrafts(); }
    } catch (error) { if (current(epoch)) note('catalog-status',error.message,true); }
  }
  async function openTask(id) {
    const task = state.project?.tasks?.find(row => row.id === id);
    if (!task) return;
    const epoch = reset();
    const saved = prefs.tasks?.[id];
    state.task = task;
    state.runs.clear();
    state.proposals.clear();
    state.recognition.clear();
    if (saved) applyLocation(saved);
    $('question').value = '';
    state.busy = true;
    placeholder('正在加载任务…');
    renderAll();
    try {
      const {task:latest} = await request(scoped('/tasks/' + id));
      if (!current(epoch)) return;
      state.task = latest;
      (latest.runs || []).forEach(rememberRun);
      const input = latest.runs?.at(-1)?.inputs;
      if (!saved && input) applyLocation({current:input.current_part_id,reference:input.reference_part_id});
      persist();
      renderAll();
      loadEvidence();
      readDrafts();
      await syncRuns([...state.runs.keys()],epoch);
      if (current(epoch)) schedulePoll();
    } catch (error) { if (current(epoch)) note('composer-status',error.message,true); }
    finally { if (current(epoch)) { state.busy = false; renderAll(); } }
  }
  async function reloadProject() {
    const epoch = state.epoch;
    const {project} = await request('/projects/' + state.project.id);
    if (!current(epoch)) return;
    state.project = project;
    renderAll();
    loadEvidence();
    readDrafts();
  }
  function rememberRun(run) {
    const old = state.runs.get(run.id);
    const events = new Map((old?.events || []).map(event => [event.id,event]));
    (run.events || []).forEach(event => events.set(event.id,event));
    state.runs.set(run.id,{...old,...run,events:[...events.values()].sort((a,b) => a.id - b.id)});
    for (const scope of ['current','reference']) {
      const part = run.inputs?.[scope + '_part_id'], asset = run.result?.[scope + '_artifact_id'];
      if (part && asset && findPart(part)) state.recognition.set(part,asset);
    }
  }
  async function syncRuns(ids, epoch) {
    const results = await Promise.allSettled(ids.map(id => request(scoped('/runs/' + id + '/events',
      {after:state.runs.get(id)?.events?.at(-1)?.id || 0}))));
    if (!current(epoch)) return;
    let updated = false;
    for (const result of results) {
      if (result.status === 'rejected') { note('composer-status',result.reason.message,true); continue; }
      const {run} = result.value, before = state.runs.get(run.id);
      if (!before || before.state !== run.state || run.events?.length
          || before.result?.current_artifact_id !== run.result?.current_artifact_id) {
        rememberRun(run);
        updated = true;
      }
    }
    if (updated) { renderTimeline(); renderControls(); loadEvidence(); }
    await hydrateProposals(epoch);
  }
  function schedulePoll() {
    clearTimeout(state.timer);
    if (!activeRun()) return;
    const epoch = state.epoch;
    state.timer = setTimeout(async () => {
      await syncRuns([...state.runs.values()].filter(run => ongoing.has(run.state)).map(run => run.id),epoch);
      if (current(epoch)) schedulePoll();
    },750);
  }
  async function mutate(fn, status = 'composer-status') {
    if (state.busy || !state.project) return;
    const epoch = state.epoch;
    state.busy = true;
    renderControls();
    try { await fn(epoch,state.project.id); }
    catch (error) { if (current(epoch)) note(status,error.message,true); }
    finally { if (current(epoch)) { state.busy = false; renderAll(); } }
  }
  function upload(file) {
    if (!file) return;
    if (!/\.(step|stp)$/i.test(file.name)) { note('catalog-status','请选择 STEP 文件。',true); return; }
    return mutate(async (epoch,id) => {
      note('catalog-status','正在导入 ' + file.name + '…');
      const data = new FormData();
      data.set('file',file,file.name);
      const {part} = await request('/projects/' + id + '/revisions',data);
      if (!current(epoch)) return;
      if (!findPart(part.id)) state.project.parts.push(part);
      if (!state.current) choosePart('current',part.id);
      else if (part.id !== state.current) choosePart('reference',part.id);
      note('catalog-status','已导入 ' + part.filename);
      await reloadProject();
    },'catalog-status');
  }
  function submit(kind) {
    const part = findPart(state.current), ref = findPart(state.reference);
    const question = $('question').value.trim();
    if (!part || activeRun() || (kind === 'analysis' && !question)) return;
    const selected = [...state.selected].sort((a,b) => a - b);
    return mutate(async (epoch,id) => {
      let task = state.task;
      if (!task) {
        const title = kind === 'recognize' ? '识别 ' + part.filename : question;
        ({task} = await request('/projects/' + id + '/tasks',{title:title.slice(0,64)}));
        if (!current(epoch)) return;
        state.project.tasks.push(task);
        const view = prefs.views?.[state.viewKey];
        state.task = task;
        if (view && state.shown) {
          state.viewKey = viewKey(state.shown.id);
          rememberView(view);
        }
        persist();
      }
      const inputs = {current_part_id:part.id};
      if (ref) inputs.reference_part_id = ref.id;
      if (kind === 'analysis') {
        inputs.question = question;
        if (artifactId(part)) {
          inputs.current_artifact_id = artifactId(part);
          if (selected.length && state.selectedArtifact === inputs.current_artifact_id) inputs.selected_face_ids = selected;
        }
        if (ref && artifactId(ref)) inputs.reference_artifact_id = artifactId(ref);
      }
      const {run} = await request('/tasks/' + task.id + '/runs',{project_id:id,kind,request_id:requestId(),inputs});
      if (!current(epoch)) return;
      rememberRun(run);
      if ($('question').value.trim() === question && state.current === part.id && kind === 'analysis') $('question').value = '';
      note('composer-status');
      renderTimeline();
      $('timeline').scrollTop = $('timeline').scrollHeight;
      schedulePoll();
    });
  }
  function changeRun(run,action) {
    if (action === 'retry' && activeRun()) return;
    return mutate(async (epoch,id) => {
      const {run:revised} = await request('/runs/' + run.id + '/' + action,
        {project_id:id,...(action === 'retry' ? {request_id:requestId()} : {})});
      if (current(epoch)) { rememberRun(revised); note('composer-status'); schedulePoll(); }
    });
  }

  function renderTimeline() {
    const scroll = $('timeline');
    const bottom = scroll.scrollHeight - scroll.clientHeight - scroll.scrollTop < 50;
    $('timeline-entries').replaceChildren(...[...state.runs.values()].map(runCard));
    $('workspace-empty').hidden = state.runs.size > 0;
    let title, message, label, action;
    if (!state.project) {
      title = '开始分析 STEP'; message = '创建项目并导入零件，随后可以查看几何证据、提出问题或比较对照件。';
      label = '新建项目'; action = () => showName('project');
    } else if (!state.current) {
      title = '导入要分析的零件'; message = '支持 .step 和 .stp。再次导入可添加对照件。';
      label = '导入 STEP'; action = () => $('step-file').click();
    } else {
      title = state.task ? '此任务尚未运行' : '准备分析零件';
      message = '可以先运行识别并选面，也可以直接提交工艺问题。';
      label = '运行识别'; action = () => submit('recognize');
    }
    $('empty-title').textContent = title;
    $('empty-instruction').textContent = message;
    $('empty-action').textContent = label;
    $('empty-action').onclick = action;
    $('empty-action').disabled = state.busy;
    if (bottom && state.runs.size) scroll.scrollTop = scroll.scrollHeight;
  }
  function runCard(run) {
    const card = h('article','run');
    card.dataset.runId = run.id;
    const question = h('div','turn user-turn');
    question.append(h('p','',run.inputs?.question || (run.kind === 'recognize' ? '运行 STEP 识别' : '分析工艺特征')));
    const job = h('div','turn');
    const heading = h('div','run-heading');
    const status = h('span','run-status',states[run.state] || run.state);
    status.dataset.state = run.state;
    heading.append(h('strong','',run.kind === 'recognize' ? '几何识别' : '工艺分析'),
      h('time','',timestamp(run.created_at)),status);
    job.append(heading);
    const messages = (run.events || []).filter(event => event.kind === 'stage'
      || event.kind === 'proposal_approved' || event.kind === 'proposal_rejected');
    if (messages.length) {
      const list = h('ol','run-steps');
      for (const event of messages) {
        const prefix = event.data?.scope ? (event.data.scope === 'reference' ? '对照件 · ' : '当前件 · ') : '';
        const count = event.data?.face_count;
        list.append(h('li','', prefix + (stages[event.stage || event.kind] || event.stage)
          + (Number.isInteger(count) ? '，' + count + ' 面' : '')));
      }
      job.append(list);
    }
    const error = typeof run.error === 'string' ? run.error : run.error?.message;
    if (error) job.append(h('p','run-failure',error));
    const actions = h('div','row-actions');
    if (['queued','running'].includes(run.state)) {
      const cancel = button('取消运行',() => changeRun(run,'cancel'));
      cancel.disabled = state.busy;
      actions.append(cancel);
    }
    if (retryable.has(run.state)) {
      const retry = button('重试',() => changeRun(run,'retry'));
      retry.disabled = activeRun() || state.busy;
      actions.append(retry);
    }
    if (run.result?.current_artifact_id) actions.append(button('查看当前快照',() => showSnapshot(run,'current')));
    if (run.result?.reference_artifact_id) actions.append(button('查看对照快照',() => showSnapshot(run,'reference')));
    job.append(actions);
    card.append(question,job);
    if (run.result?.response) card.append(answerCard(run));
    const proposal = state.proposals.get(run.result?.proposal_id);
    if (proposal) card.append(proposalCard(proposal));
    else if (run.result?.proposal_id) {
      const pending = h('div','proposal-card');
      pending.append(button('加载建议',() => hydrateProposals(state.epoch)));
      card.append(pending);
    }
    return card;
  }
  function answerCard(run) {
    const data = run.result.response, section = h('div','turn');
    const heading = h('div','answer-heading');
    heading.append(h('strong','','工艺证据'));
    const provenance = data.plan_provenance;
    if (provenance?.source) heading.append(h('span','run-status',provenance.source === 'local_model' ?
      '本地模型' + (provenance.model ? ' · ' + provenance.model : '') : '语义规则'));
    section.append(heading,h('p','answer',typeof data.answer === 'string' ? data.answer : '已生成分析结果。'));
    if (data.status === 'insufficient') section.append(h('p','status-text','证据不足'));
    const citations = h('div','citations'), links = new Map();
    const makeCitation = citation => {
      const label = (citation.scope === 'reference' ? '对照件' : '当前件') + ' · ' +
        (citation.label || citation.feature_id || '引用') + ' · ' + (citation.face_ids?.length || 0) + ' 面';
      const item = button(label,() => showSnapshot(run,citation.scope,citation));
      item.dataset.scope = citation.scope;
      if (citation.feature_id) item.title = citation.feature_id;
      return item;
    };
    for (const citation of data.citations || []) {
      if (citation.id) links.set(citation.id,citation);
      citations.append(makeCitation(citation));
    }
    if (data.explanation?.paragraphs?.length) {
      const details = h('details','facts');
      details.append(h('summary','','查看结构化解释'));
      for (const paragraph of data.explanation.paragraphs) {
        if (typeof paragraph.text !== 'string') continue;
        const refs = h('div','citations');
        for (const id of paragraph.citation_ids || []) if (links.has(id)) refs.append(makeCitation(links.get(id)));
        details.append(h('p','answer',paragraph.text),refs);
      }
      section.append(details);
    }
    section.append(citations);
    const features = Array.isArray(data.facts?.features) ? data.facts.features : [];
    const diagnosis = Array.isArray(data.facts?.diagnosis) ? data.facts.diagnosis : [];
    if (features.length || diagnosis.length) {
      const details = h('details','facts'), list = h('ul');
      for (const feature of features.slice(0,8)) {
        const p = feature.parameters || {};
        const units = [['diameter_mm','直径'],['depth_mm','深度'],['axis_offset_mm','轴偏置']]
          .filter(([name]) => Number.isFinite(p[name])).map(([name,label]) => label + ' ' + p[name] + ' mm');
        list.append(h('li','',[feature.label || feature.feature_id || feature.id || '加工特征',...units].join(' · ')));
      }
      for (const item of diagnosis.slice(0,8)) {
        const count = item.overlaps?.length || 0;
        list.append(h('li','','实体 #' + (item.solid_id ?? '未知') + ' · ' + count + ' 条面集交叠'));
      }
      details.append(h('summary','','查看测量与判定细节'),list);
      section.append(details);
    }
    const reports = h('div','row-actions');
    for (const format of ['markdown','json']) {
      const id = run.result['report_' + format + '_id'];
      if (id) reports.append(button(format === 'json' ? '下载 JSON' : '下载 Markdown',() => downloadReport(id,format,run.id)));
    }
    section.append(reports);
    return section;
  }
  async function hydrateProposals(epoch) {
    const ids = [...new Set([...state.runs.values()].map(run => run.result?.proposal_id).filter(id =>
      id && !state.proposals.has(id)))];
    if (!ids.length) return;
    const replies = await Promise.allSettled(ids.map(id => request(scoped('/proposals/' + id))));
    if (!current(epoch)) return;
    replies.forEach(reply => {
      if (reply.status === 'fulfilled') {
        const proposal = reply.value.proposal;
        if (proposal.project_id === state.project.id) state.proposals.set(proposal.id,proposal);
      }
    });
    renderTimeline();
  }
  function proposalCard(proposal) {
    const box = h('section','proposal-card'), patch = proposal.draft || {};
    box.dataset.proposalId = proposal.id;
    const labels = {pending:'待确认',approved:'已保存草稿',rejected:'已拒绝'};
    const status = h('p','',labels[proposal.status] || proposal.status);
    status.dataset.status = proposal.status;
    const before = patch.before?.length || 0, after = patch.after?.length || 0;
    box.append(h('h3','',patchLabels[patch.kind] || '标注建议'),status,
      h('p','',before + ' 个实例 → ' + after + ' 个实例 · 实体 #' + (patch.solid_id ?? '—')));
    const actions = h('div','row-actions');
    actions.append(button('预览差异',() => showProposal(proposal,'diff')));
    if (proposal.status === 'pending') {
      const approve = button('批准为草稿',() => decide(proposal,'approve'),'primary');
      const reject = button('拒绝',() => decide(proposal,'reject'));
      approve.disabled = reject.disabled = state.busy;
      actions.append(approve,reject);
    }
    if (proposal.draft_id) actions.append(button('查看草稿版本',() => {
      showProposal(proposal,'after');
      $('draft-history').open = true;
      readDrafts();
    }));
    box.append(actions);
    return box;
  }
  function decide(proposal,decision) {
    if (proposal.project_id !== state.project?.id || proposal.status !== 'pending') return;
    return mutate(async (epoch,id) => {
      try {
        const {proposal:revised} = await request('/proposals/' + proposal.id + '/decision',{
          project_id:id,decision,proposal_sha256:proposal.proposal_sha256,base_draft_id:proposal.base_draft_id ?? null,
        });
        if (!current(epoch)) return;
        state.proposals.set(revised.id,revised);
        if (state.pinned?.proposal?.id === revised.id) state.pinned.proposal = revised;
        note('composer-status',revised.status === 'approved' ? '已保存为待人工复核的草稿。' : '建议已拒绝。');
        await reloadProject();
        if (current(epoch) && proposal.run_id) await syncRuns([proposal.run_id],epoch);
      } catch (error) {
        if (current(epoch) && error.status === 409) {
          state.proposals.delete(proposal.id);
          await hydrateProposals(epoch);
        }
        throw error;
      }
    });
  }
  async function artifact(id) {
    const project = state.project.id, key = project + '/' + id;
    if (state.artifacts.has(key)) return state.artifacts.get(key);
    const response = await request(scoped('/artifacts/' + id));
    const value = response.artifact;
    if (value.project_id !== project || value.id !== id) throw new Error('快照不属于当前项目。');
    if (state.project?.id === project) state.artifacts.set(key,value);
    return value;
  }
  async function downloadReport(id,format,runId) {
    const epoch = state.epoch;
    try {
      const file = await artifact(id);
      if (!current(epoch)) return;
      if (file.kind !== 'report_' + format || file.run_id !== runId) throw new Error('报告与当前任务记录不匹配。');
      const body = format === 'json' ? JSON.stringify(file.payload,null,2) : file.payload;
      const url = URL.createObjectURL(new Blob([body],{type:format === 'json' ? 'application/json' : 'text/markdown;charset=utf-8'}));
      const link = h('a');
      link.href = url;
      link.download = 'cad-report-' + runId.slice(0,8) + (format === 'json' ? '.json' : '.md');
      document.body.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url),1000);
    } catch (error) { if (current(epoch)) note('composer-status',error.message,true); }
  }
  function showSnapshot(run,scope,citation) {
    if (!['current','reference'].includes(scope)) return;
    const id = run.result?.[scope + '_artifact_id'], part = findPart(run.inputs?.[scope + '_part_id']);
    if (!part || !id || citation && (citation.project_id !== state.project.id || citation.artifact_id !== id ||
        citation.part_sha256 !== part.part_sha256)) {
      note('evidence-caption','引用与当前项目记录中的 STEP 快照不匹配。',true);
      return;
    }
    state.scope = scope;
    state.pinned = {id,part,title:citation?.label || '历史识别快照',faces:citation?.face_ids};
    openEvidence();
    loadEvidence();
  }
  function showProposal(proposal,mode) {
    const part = findPart(proposal.part_id);
    if (!part || proposal.project_id !== state.project?.id || proposal.draft?.part_sha256 !== part.part_sha256) {
      note('evidence-caption','建议属于其他 STEP 版本。',true);
      return;
    }
    state.scope = 'current';
    state.pinned = {id:proposal.recognition_artifact_id,part,proposal,mode,title:patchLabels[proposal.draft.kind]};
    openEvidence();
    return loadEvidence();
  }
  function patchColors(patch,mode) {
    const colors = new Map(), rows = side => Array.isArray(patch[side]) ? patch[side] : [];
    if (mode === 'before' || mode === 'after') {
      rows(mode).forEach((group,i) => group.face_ids.forEach(id => colors.set(id,palette[i % palette.length])));
      return colors;
    }
    function membership(side) {
      const map = new Map();
      for (const group of rows(side)) {
        const key = group.class_id + ':' + [...group.face_ids].sort((a,b) => a - b).join(',');
        group.face_ids.forEach(id => map.set(id,key));
      }
      return map;
    }
    const before = membership('before'), after = membership('after');
    for (const id of new Set([...before.keys(),...after.keys()])) {
      if (!after.has(id)) colors.set(id,'#bc5b55');
      else if (!before.has(id)) colors.set(id,'#238f71');
      else if (before.get(id) !== after.get(id)) colors.set(id,'#d98a39');
    }
    return colors;
  }

  async function readDrafts() {
    const part = findPart(state.current), epoch = state.epoch, token = ++state.draftEpoch;
    state.drafts = [];
    drawDrafts();
    if (!part?.draft_id) return;
    try {
      const {drafts} = await request('/projects/' + state.project.id + '/drafts?' + new URLSearchParams({part_id:part.id}));
      if (current(epoch) && token === state.draftEpoch) { state.drafts = drafts; drawDrafts(); }
    } catch (error) {
      if (current(epoch) && token === state.draftEpoch) note('evidence-caption',error.message,true);
    }
  }
  function drawDrafts() {
    $('draft-history').hidden = !state.drafts.length;
    const head = findPart(state.current)?.draft_id;
    $('draft-entries').replaceChildren(...[...state.drafts].reverse().map(draft => {
      const row = h('div','draft-row');
      row.append(h('span','',timestamp(draft.created_at) + (head === draft.id ? ' · 当前' : '')));
      if (draft.proposal_id) row.append(button('查看',async () => {
        const epoch = state.epoch;
        try {
          const {proposal} = await request(scoped('/proposals/' + draft.proposal_id));
          if (current(epoch)) showProposal(proposal,'after');
        } catch (error) { if (current(epoch)) note('evidence-caption',error.message,true); }
      }));
      if (head && head !== draft.id) row.append(button('恢复为新版本',() => {
        if (findPart(state.current)?.draft_id !== head) return;
        mutate(async (epoch,id) => {
          await request('/drafts/' + draft.id + '/restore',{project_id:id,base_draft_id:head});
          if (current(epoch)) { note('composer-status','已从历史版本创建新草稿。'); await reloadProject(); }
        });
      }));
      return row;
    }));
  }
  function chooseScope(scope) {
    state.scope = scope;
    state.pinned = null;
    persist();
    loadEvidence();
  }
  function updateViewSelection() {
    const selectable = !state.pinned && state.scope === 'current' && state.shown?.part_id === state.current;
    const count = selectable ? state.selected.size : 0;
    $('view-selection').textContent = state.pinned?.faces ? '已引用 ' + state.pinned.faces.length + ' 面' :
      count ? '已选 ' + count + ' 面' : selectable ? '点击面可选中，按住 Shift 增选' : '';
    $('clear-focus').disabled = !count && !state.pinned;
  }
  function selectFace(id, extend) {
    if (!state.shown || state.scope !== 'current' || state.shown.part_id !== state.current || state.pinned
        || state.shown.id !== artifactId(findPart(state.current))) return;
    const selected = state.selected;
    if (!extend || state.selectedArtifact !== state.shown.id) selected.clear();
    if (selected.has(id)) selected.delete(id);
    else if (selected.size < 256) selected.add(id);
    state.selectedArtifact = state.shown.id;
    rememberView({selection:[...selected]});
    applyHighlight(state.shown.payload,null,selected);
    updateViewSelection();
    renderControls();
  }
  function placeholder(text) {
    if (state.shown) viewer?.load(null);
    state.shown = null;
    state.viewKey = null;
    $('view-message').textContent = text;
    $('view-placeholder').hidden = false;
    $('view-hud').hidden = true;
    $('fit-view').disabled = true;
    $('evidence-layers').hidden = true;
    updateViewSelection();
  }
  function applyHighlight(data,pinned,selected = []) {
    const annotated = data.human_annotation?.semantic_labels, features = data.semantic_graph?.features;
    const confirmed = Array.isArray(annotated) && annotated.length === data.num_faces;
    const graph = Array.isArray(features), selectedLayer = state.evidenceLayer;
    const layer = pinned || (selectedLayer === 'confirmed' ? !confirmed : !graph) ? 'model' : selectedLayer;
    $('evidence-layers').hidden = !!pinned || !(graph || confirmed);
    for (const control of $('evidence-layers').children) {
      const source = control.dataset.layer;
      control.hidden = source === 'confirmed' ? !confirmed : source !== 'model' && !graph;
      control.setAttribute('aria-pressed',String(source === layer));
    }
    const colors = pinned?.proposal ? patchColors(pinned.proposal.draft,pinned.mode) : new Map();
    if (layer === 'confirmed') annotated.forEach((value,id) => {
      if (Number.isInteger(value) && value >= 0 && value < 24) colors.set(id,'hsl(' + (value * .61803398875 % 1 * 360) + ',65%,55%)');
    });
    if (layer === 'query' || layer === 'geometry') {
      features.filter(feature => feature.source === layer).forEach((feature,i) => {
        for (const id of feature.face_ids || []) if (!colors.has(id)) colors.set(id,palette[i % palette.length]);
      });
    }
    const marked = new Set(colors.keys());
    for (const id of pinned?.faces || (pinned ? [] : selected)) colors.set(id,focusColor);
    if ([...colors.keys()].some(face => !Number.isInteger(face) || face < 0 || face >= data.num_faces)) {
      throw new Error('证据引用的面号超出此识别快照。');
    }
    viewer?.highlight(colors);
    const matched = new Set(data.mesh.map(face => face.face_id));
    const visible = [...(pinned ? colors.keys() : marked)].filter(face => matched.has(face)).length;
    note('evidence-caption',pinned ? (pinned.title || '几何证据') +
      (colors.size ? ' · ' + visible + ' 个高亮面' : '') : layerLabels[layer] ?
      layerLabels[layer] + ' · ' + visible + ' 个高亮面' : '');
  }
  async function loadEvidence() {
    const token = ++state.viewEpoch, pinned = state.pinned;
    const part = pinned?.part || findPart(state.scope === 'current' ? state.current : state.reference);
    const id = pinned?.id || artifactId(part);
    $('evidence-subtitle').textContent = part?.filename || '运行识别后查看零件';
    for (const item of $('model-tabs').children) item.setAttribute('aria-pressed',String(item.dataset.scope === state.scope));
    for (const item of $('proposal-tabs').children) item.setAttribute('aria-pressed',String(item.dataset.mode === pinned?.mode));
    $('proposal-view').hidden = !pinned?.proposal;
    $('proposal-legend').textContent = pinned?.mode === 'diff' ?
      '琥珀色表示实例归属或类别改变，绿色为新增面，红色为移出面。' : '颜色区分该版本中的实例面集。';
    updateViewSelection();
    if (!part || !id) {
      placeholder(part ? '此零件尚未运行识别' : state.scope === 'reference' ? '尚未添加对照件' : '尚无模型');
      note('evidence-caption');
      return;
    }
    if (state.shown?.id !== id) placeholder('正在加载几何快照…');
    try {
      const snapshot = await artifact(id);
      if (state.viewEpoch !== token) return;
      const data = snapshot.payload;
      if (snapshot.kind !== 'recognition' || snapshot.part_id !== part.id || data?.part_sha256 !== part.part_sha256
          || !Array.isArray(data.mesh)) throw new Error('快照与此 STEP 版本不匹配。');
      const key = viewKey(id), saved = prefs.views?.[key];
      if (!pinned && state.scope === 'current' && (state.selectedArtifact !== id || state.viewKey !== key)) {
        const selected = Array.isArray(saved?.selection) ? saved.selection.slice(0,256) : [];
        state.selected = new Set(selected.filter(face => Number.isInteger(face) && face >= 0 && face < data.num_faces));
        state.selectedArtifact = id;
      }
      const selected = state.scope === 'current' && state.selectedArtifact === id ? state.selected : [];
      viewer ||= makeViewer($('view-canvas'),selectFace,camera => rememberView({camera}));
      if (!viewer) placeholder('当前浏览器无法创建三维视图');
      else {
        if (state.shown?.id !== id) viewer.load(data);
        if (state.viewKey !== key) viewer.restore(saved?.camera);
        state.shown = snapshot;
        state.viewKey = key;
        $('view-placeholder').hidden = !!data.mesh.length;
        $('view-message').textContent = data.mesh.length ? '' : '此快照没有可渲染的面';
        $('view-hud').hidden = $('fit-view').disabled = !data.mesh.length;
        $('view-face-count').textContent = data.num_faces + ' 面';
      }
      applyHighlight(data,pinned,selected);
      updateViewSelection();
      renderControls();
    } catch (error) {
      if (state.viewEpoch === token) { placeholder('几何快照不可用'); note('evidence-caption',error.message,true); }
    }
  }
  function makeViewer(container,pick,saveCamera) {
    const T = window.THREE;
    if (!T?.OrbitControls) return null;
    let renderer;
    try { renderer = new T.WebGLRenderer({antialias:true,alpha:true}); } catch { return null; }
    const scene = new T.Scene(), group = new T.Group(), camera = new T.PerspectiveCamera(42,1,.01,10000);
    const orbit = new T.OrbitControls(camera,renderer.domElement), rays = new T.Raycaster();
    const lamp = new T.DirectionalLight(0xffffff,.82);
    lamp.position.set(1,2,3);
    scene.add(group,lamp,new T.HemisphereLight(0xffffff,0x779397,1.05));
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1,2));
    renderer.domElement.setAttribute('aria-label','STEP 三维几何');
    container.append(renderer.domElement);
    const objects = new Map(), draw = () => renderer.render(scene,camera);
    let scale = 1, pointer;
    const resize = () => {
      if (!container.clientWidth || !container.clientHeight) return;
      camera.aspect = container.clientWidth / container.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(container.clientWidth,container.clientHeight,false);
      draw();
    };
    const fit = () => {
      camera.near = Math.max(.001,scale / 10000);
      camera.far = scale * 100;
      camera.position.set(scale * .96,scale * .76,scale * 1.37).multiplyScalar(Math.max(1,1 / camera.aspect));
      camera.updateProjectionMatrix();
      orbit.target.set(0,0,0); orbit.update(); draw();
    };
    orbit.addEventListener('change',draw);
    const rememberCamera = () => saveCamera({position:camera.position.toArray(),target:orbit.target.toArray()});
    orbit.addEventListener('end',rememberCamera);
    new ResizeObserver(resize).observe(container);
    renderer.domElement.addEventListener('pointerdown',event => { pointer = [event.clientX,event.clientY]; });
    renderer.domElement.addEventListener('click',event => {
      if (!pointer || Math.hypot(event.clientX - pointer[0],event.clientY - pointer[1]) > 5) return;
      const rect = renderer.domElement.getBoundingClientRect();
      rays.setFromCamera(new T.Vector2((event.clientX - rect.left) / rect.width * 2 - 1,
        -(event.clientY - rect.top) / rect.height * 2 + 1),camera);
      const hit = rays.intersectObjects([...objects.values()],false)[0];
      if (hit) pick(hit.object.userData.faceId,event.shiftKey);
    });
    return {
      fit() { fit(); rememberCamera(); },
      restore(pose) {
        if (!pose || ![pose.position,pose.target].every(row => Array.isArray(row) && row.length === 3 && row.every(Number.isFinite))) return;
        camera.position.fromArray(pose.position);
        orbit.target.fromArray(pose.target);
        orbit.update(); draw();
      },
      load(data) {
        for (const mesh of objects.values()) { group.remove(mesh); mesh.geometry.dispose(); mesh.material.dispose(); }
        objects.clear();
        group.position.set(0,0,0);
        for (const face of data?.mesh || []) {
          if (!Number.isInteger(face.face_id) || objects.has(face.face_id) ||
              !face.vertices?.length || !face.triangles?.length) continue;
          const geometry = new T.BufferGeometry();
          geometry.setAttribute('position',new T.Float32BufferAttribute(face.vertices.flat(),3));
          geometry.setIndex(face.triangles.flat());
          geometry.computeVertexNormals();
          const material = new T.MeshPhongMaterial({color:'#a3babc',side:T.DoubleSide,shininess:24});
          const mesh = new T.Mesh(geometry,material);
          mesh.userData.faceId = face.face_id;
          group.add(mesh);
          objects.set(face.face_id,mesh);
        }
        group.updateMatrixWorld(true);
        const box = new T.Box3().setFromObject(group);
        if (!box.isEmpty()) {
          group.position.copy(box.getCenter(new T.Vector3())).multiplyScalar(-1);
          scale = Math.max(...box.getSize(new T.Vector3()).toArray(),1);
        }
        resize(); fit();
      },
      highlight(colors) {
        for (const [id,mesh] of objects) {
          const color = colors.get(id), ghost = colors.size > 0 && !color;
          mesh.material.color.set(color || '#9cafb0');
          mesh.material.emissive.set(color ? '#242217' : '#000000');
          if (mesh.material.transparent !== ghost) { mesh.material.transparent = ghost; mesh.material.needsUpdate = true; }
          mesh.material.opacity = ghost ? .23 : 1;
          mesh.material.depthWrite = !ghost;
        }
        draw();
      },
    };
  }
  function openEvidence() {
    $('agent-grid').classList.remove('evidence-collapsed');
    $('evidence-body').hidden = false;
    $('collapse-evidence').setAttribute('aria-expanded','true');
    $('collapse-evidence').setAttribute('aria-label','收起几何证据');
    $('collapse-evidence').textContent = '−';
  }
  const grid = $('agent-grid'), handle = $('evidence-resizer'), wideLayout = matchMedia('(min-width: 861px)');
  let drag;
  function setCatalog(collapsed) {
    grid.classList.toggle('catalog-collapsed',collapsed);
    $('catalog-content').hidden = collapsed;
    const toggle = $('collapse-catalog'), label = collapsed ? '展开项目栏' : '收起项目栏';
    toggle.setAttribute('aria-expanded',String(!collapsed));
    toggle.setAttribute('aria-label',label);
    toggle.title = label;
    toggle.textContent = collapsed ? '»' : '«';
  }
  function widthLimits() {
    const style = getComputedStyle(grid), rail = document.querySelector('.catalog').offsetWidth;
    const occupied = rail + Number.parseFloat(style.paddingLeft) + Number.parseFloat(style.paddingRight) +
      Number.parseFloat(style.columnGap) * 2;
    const minimum = 290;
    return [minimum,Math.max(minimum,Math.min(800,grid.clientWidth - occupied - 275))];
  }
  function announceWidth() {
    if (!wideLayout.matches || $('evidence-body').hidden) return;
    const [min,max] = widthLimits();
    const value = $('evidence').offsetWidth;
    handle.setAttribute('aria-valuemin',String(min));
    handle.setAttribute('aria-valuemax',String(Math.max(max,value)));
    handle.setAttribute('aria-valuenow',String(value));
    handle.setAttribute('aria-valuetext',value + ' 像素');
  }
  function setEvidenceWidth(width) {
    if (!wideLayout.matches || !Number.isFinite(width)) return;
    const [min,max] = widthLimits();
    const value = Math.min(max,Math.max(min,Math.round(width)));
    grid.style.setProperty('--evidence-width',value + 'px');
    announceWidth();
    return value;
  }
  function saveWidth(value) {
    if (Number.isFinite(value)) { prefs.evidenceWidth = value; writePreferences(); }
  }
  function showName(kind) {
    if (state.busy || kind === 'task' && !state.project) return;
    const dialog = $('name-dialog');
    dialog.dataset.kind = kind;
    $('name-title').textContent = kind === 'project' ? '新建项目' : '新建任务';
    $('name-label').textContent = kind === 'project' ? '项目名称' : '任务名称';
    $('record-name').value = '';
    note('name-status');
    dialog.showModal();
    $('record-name').focus();
  }
  async function createRecord(event) {
    event.preventDefault();
    const dialog = $('name-dialog'), name = $('record-name').value.trim(), epoch = state.epoch;
    if (!name || $('save-name').disabled) return;
    $('save-name').disabled = true;
    try {
      if (dialog.dataset.kind === 'project') {
        const {project} = await request('/projects',{name});
        state.projects = [project,...state.projects];
        dialog.close();
        await openProject(project.id);
      } else {
        const {task} = await request('/projects/' + state.project.id + '/tasks',{title:name});
        if (!current(epoch)) return;
        state.project.tasks.push(task);
        dialog.close();
        await openTask(task.id);
      }
    } catch (error) { note('name-status',error.message,true); }
    finally { $('save-name').disabled = false; }
  }

  $('new-project').onclick = () => showName('project');
  $('new-task').onclick = () => showName('task');
  $('upload-step').onclick = () => $('step-file').click();
  $('step-file').onchange = event => {
    const [file] = event.target.files;
    event.target.value = '';
    upload(file);
  };
  $('name-form').onsubmit = createRecord;
  $('close-name').onclick = () => $('name-dialog').close();
  $('recognize').onclick = () => submit('recognize');
  $('reload-task').onclick = async () => {
    try {
      const epoch = state.epoch, task = state.task?.id, question = $('question').value;
      await reloadProject();
      if (task && current(epoch)) {
        await openTask(task);
        if (state.task?.id === task && !$('question').value) $('question').value = question;
        renderControls();
      }
    } catch (error) { note('composer-status',error.message,true); }
  };
  $('composer').onsubmit = event => { event.preventDefault(); submit('analysis'); };
  $('question').oninput = renderControls;
  $('question').onkeydown = event => {
    if (event.key === 'Enter' && (event.ctrlKey || event.metaKey) && !event.isComposing) {
      event.preventDefault(); submit('analysis');
    }
  };
  $('composer-suggestions').onclick = event => {
    const prompt = event.target.closest('[data-prompt]')?.dataset.prompt;
    if (prompt) { $('question').value = prompt; $('question').focus(); renderControls(); }
  };
  $('model-tabs').onclick = event => {
    const scope = event.target.closest('[data-scope]')?.dataset.scope;
    if (scope) chooseScope(scope);
  };
  $('proposal-tabs').onclick = event => {
    const mode = event.target.closest('[data-mode]')?.dataset.mode;
    if (mode && state.pinned?.proposal) showProposal(state.pinned.proposal,mode);
  };
  $('close-proposal-preview').onclick = () => chooseScope('current');
  $('clear-focus').onclick = () => {
    if (!state.pinned) { state.selected.clear(); rememberView({selection:[]}); }
    chooseScope(state.scope);
    renderControls();
  };
  $('fit-view').onclick = () => viewer?.fit();
  $('collapse-catalog').onclick = () => {
    prefs.catalogCollapsed = !grid.classList.contains('catalog-collapsed');
    setCatalog(prefs.catalogCollapsed);
    if (!grid.classList.contains('evidence-expanded')) setEvidenceWidth(prefs.evidenceWidth);
    writePreferences();
  };
  $('evidence-layers').onclick = event => {
    const layer = event.target.closest('[data-layer]')?.dataset.layer;
    if (layer) { state.evidenceLayer = layer; loadEvidence(); }
  };
  $('expand-evidence').onclick = () => {
    openEvidence();
    const expanded = grid.classList.toggle('evidence-expanded');
    if (expanded) grid.style.removeProperty('--evidence-width');
    else setEvidenceWidth(prefs.evidenceWidth);
    $('expand-evidence').setAttribute('aria-pressed',String(expanded));
    $('expand-evidence').setAttribute('aria-label',expanded ? '还原几何证据面板' : '展开几何证据');
  };
  $('collapse-evidence').onclick = () => {
    if ($('evidence-body').hidden) { openEvidence(); return; }
    $('agent-grid').classList.remove('evidence-expanded');
    $('agent-grid').classList.add('evidence-collapsed');
    $('expand-evidence').setAttribute('aria-pressed','false');
    $('collapse-evidence').setAttribute('aria-expanded','false');
    $('collapse-evidence').setAttribute('aria-label','显示几何证据');
    $('collapse-evidence').textContent = '+';
    $('evidence-body').hidden = true;
  };
  handle.onpointerdown = event => {
    if (event.button !== 0 || !wideLayout.matches) return;
    drag = {x:event.clientX,width:$('evidence').offsetWidth};
    handle.setPointerCapture(event.pointerId);
    handle.setAttribute('data-dragging','');
    event.preventDefault();
  };
  handle.onpointermove = event => {
    if (drag) drag.value = setEvidenceWidth(drag.width + drag.x - event.clientX);
  };
  handle.onlostpointercapture = () => {
    saveWidth(drag?.value);
    drag = null;
    handle.removeAttribute('data-dragging');
  };
  handle.onkeydown = event => {
    const [min,max] = widthLimits(), width = $('evidence').offsetWidth;
    const targets = {ArrowLeft:width + 24,ArrowRight:width - 24,Home:min,End:max};
    if (Object.hasOwn(targets,event.key)) { event.preventDefault(); saveWidth(setEvidenceWidth(targets[event.key])); }
  };
  window.addEventListener('resize',() => {
    if (!grid.classList.contains('evidence-expanded')) setEvidenceWidth(prefs.evidenceWidth);
    announceWidth();
  });
  new ResizeObserver(announceWidth).observe($('evidence'));
  window.addEventListener('offline',() => connection(false));

  async function boot() {
    setCatalog(prefs.catalogCollapsed === true);
    setEvidenceWidth(prefs.evidenceWidth);
    renderAll();
    fetch('/api/model',{cache:'no-store',credentials:'same-origin'}).then(response => response.ok ? response.json() : {})
      .then(({agent_workspace_storage:location}) => {
        if (typeof location === 'string' && location) {
          $('storage-location').textContent = '本地存储 · ' + location;
          $('storage-location').hidden = false;
        }
      }).catch(() => {});
    try {
      const {projects} = await request('/projects');
      state.projects = projects;
      connection(true);
      await openProject((projects.find(project => project.id === prefs.projectId) || projects[0])?.id);
    } catch (error) { connection(false); note('catalog-status',error.message,true); }
  }
  boot();
})();
