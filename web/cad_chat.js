/* Workbench-only view state for semantic conversations. */
'use strict';

const cadChat = {
  enabled: false, model: '', modelState: 'configured', generation: 0, referenceGeneration: 0, conversationId: null,
  turns: [], request: null, reference: null, referenceView: null, referenceBusy: false,
  currentFocus: new Set(),
};
const cadEvidenceColor = '#ffab36';
const cadSources = {query: '原始查询', geometry: '几何候选', external: '外牙几何'};
const cadSimilarityComponents = {dimensions: '尺寸比例', face_profile: '曲面与面角色', relations: '已验证关系'};
const cadRatios = {
  depth_to_diameter: '深径比', mouth_to_bore: '孔口与主孔直径比', mouth_depth_fraction: '孔口段深度占比',
  slot_length_to_diameter: '槽长与直径比', thread_root_to_crest: '螺纹小径与大径比',
  pitch_to_diameter: '螺距与直径比', offset_to_diameter: '轴线偏置与直径比',
};
const cadPrompts = {
  inspect: '解释当前选中特征的类型、尺寸和判定依据。',
  connection: '根据开口、过渡面和孔壁，判断当前选中的孔道是否与其他孔道连通。',
  similar: '在对照件里找与当前选中特征最相似的特征，并说明相似度来自哪些证据。',
  compare: '比较当前选中的特征与对照件的【特征编号】，给出共有尺寸及其差值。',
};
const cadRelations = {
  face_overlap: '面集交叠', intersects: '孔壁相交', opens_into: '开口连通',
  connected_blind_branch: '连通盲支路', coaxial_fastener_clearance: '紧固件同轴间隙',
  possible_mating_thread: '疑似配合',
};

function cadChatMessage(message, error = false) {
  $('cad-chat-status').textContent = message;
  $('cad-chat-status').toggleAttribute('data-error', error);
}

function updateCadChatControls() {
  const ready = cadChat.enabled && Boolean(state.data?.cad_chat_snapshot_id);
  $('open-cad-chat').hidden = !ready;
  $('cad-chat-current').textContent = ready ? `当前件 · ${state.data.part}` : '';
  $('send-cad-chat').disabled = !ready || cadChat.request !== null;
  $('choose-cad-reference').disabled = !ready || cadChat.referenceBusy;
  $('choose-cad-reference').textContent = cadChat.reference ? '更换对照 STEP' : '添加对照 STEP';
  $('export-cad-chat').disabled = !cadChat.turns.length;
  for (const button of $('cad-chat-prompts').querySelectorAll('button')) {
    button.disabled = !ready || cadChat.request !== null;
    if (button.hasAttribute('data-needs-reference')) button.hidden = !cadChat.reference;
  }
  const provider = $('cad-chat-provider');
  const model = cadChat.model ? ` · ${cadChat.model}` : '';
  const statuses = {
    configured: '已配置本地模型', local_model: '本地模型已解读', grounded: '本轮已返回工艺证据', unavailable: '本地模型暂不可用',
  };
  provider.dataset.state = cadChat.modelState;
  provider.textContent = ready ? statuses[cadChat.modelState] + model : '';
}

function showCadChat(show) {
  $('cad-chat').hidden = !show;
  $('cad-chat').closest('.workspace').classList.toggle('cad-chat-open', show);
  $('open-cad-chat').setAttribute('aria-expanded', String(show));
}

function resetCadChatContext() {
  cadChat.generation++;
  cadChat.request?.abort();
  cadChat.request = null;
  cadChat.turns = [];
  cadChat.conversationId = null;
  cadChat.modelState = 'configured';
  cadChat.currentFocus.clear();
  cadChat.referenceView?.highlight([]);
  $('cad-chat-log').replaceChildren();
  $('cad-chat-question').value = '';
  cadChatMessage('');
  updateCadChatControls();
}

function acceptCadChatCurrent() {
  if (!cadChat.enabled) return;
  cadChat.referenceGeneration++;
  cadChat.referenceBusy = false;
  $('cad-reference-status').textContent = '';
  resetCadChatContext();
  if (!state.data?.cad_chat_snapshot_id) showCadChat(false);
}

function createCadReferenceView(container) {
  if (!window.THREE || !THREE.OrbitControls) return null;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#eaf0f3');
  const faces = new THREE.Group();
  scene.add(faces, new THREE.HemisphereLight(0xffffff, 0x78909a, 1.0));
  const lamp = new THREE.DirectionalLight(0xffffff, .8);
  lamp.position.set(1, 2, 3);
  scene.add(lamp);
  const camera = new THREE.PerspectiveCamera(42, 1, .01, 100000);
  const renderer = new THREE.WebGLRenderer({antialias: true});
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  container.appendChild(renderer.domElement);
  const orbit = new THREE.OrbitControls(camera, renderer.domElement);
  const render = () => renderer.render(scene, camera);
  orbit.addEventListener('change', render);
  const resize = () => {
    if (!container.clientWidth || !container.clientHeight) return;
    camera.aspect = container.clientWidth / container.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(container.clientWidth, container.clientHeight);
    render();
  };
  new ResizeObserver(resize).observe(container);
  return {
    load(data) {
      disposeGroup(faces);
      faces.position.set(0, 0, 0);
      for (const mesh of data?.mesh || []) {
        const object = createFaceMesh(mesh);
        if (object) {
          object.material.color.set('#9eabb6');
          faces.add(object);
        }
      }
      resize();
      const box = new THREE.Box3().setFromObject(faces);
      if (box.isEmpty()) return;
      faces.position.copy(box.getCenter(new THREE.Vector3())).multiplyScalar(-1);
      const scale = Math.max(...box.getSize(new THREE.Vector3()).toArray(), 1);
      camera.near = scale / 10000;
      camera.far = scale * 100;
      camera.position.set(scale * .95, scale * .75, scale * 1.35).multiplyScalar(Math.max(1, 1 / camera.aspect));
      camera.updateProjectionMatrix();
      orbit.target.set(0, 0, 0);
      orbit.update();
      render();
    },
    highlight(ids) {
      const focused = new Set(ids);
      for (const object of faces.children) {
        const active = focused.has(object.userData.faceId);
        object.material.color.set(active ? cadEvidenceColor : '#9eabb6');
        object.material.emissive.set(active ? '#673900' : '#000000');
        object.material.transparent = focused.size > 0 && !active;
        object.material.opacity = object.material.transparent ? .20 : 1;
        object.material.depthWrite = !object.material.transparent;
      }
      render();
    },
  };
}

async function uploadCadReference(file) {
  if (!file || cadChat.referenceBusy) return;
  if (!/\.(step|stp)$/i.test(file.name)) {
    cadChatMessage('请选择 STEP 文件。', true);
    return;
  }
  const generation = ++cadChat.referenceGeneration;
  cadChat.referenceBusy = true;
  updateCadChatControls();
  cadChatMessage(`正在识别对照件 ${file.name}…`);
  try {
    const form = new FormData();
    form.append('file', file);
    const response = await fetch('/api/infer', {method: 'POST', body: form});
    const result = await response.json();
    if (generation !== cadChat.referenceGeneration) return;
    if (!response.ok || !result.cad_chat_snapshot_id) throw new Error(result.error || '未生成对照件识别记录。');
    cadChat.reference = result;
    $('cad-reference').hidden = false;
    $('cad-reference-name').textContent = `对照件 · ${result.part}`;
    $('cad-reference-status').textContent = '';
    try {
      cadChat.referenceView ??= createCadReferenceView($('cad-reference-viewport'));
      cadChat.referenceView?.load(result);
    } catch (error) {
      $('cad-reference-status').textContent = '对照件三维视图不可用。';
    }
    if (!cadChat.referenceView || !result.mesh?.length) {
      $('cad-reference-status').textContent = '对照件三维视图不可用，仍可查询工艺特征。';
    }
    resetCadChatContext();
    refreshScene();
    cadChatMessage('对照件已就绪。可输入两个特征的编号进行比较。');
  } catch (error) {
    if (generation === cadChat.referenceGeneration) cadChatMessage(`对照件识别失败。${error.message}`, true);
  } finally {
    if (generation === cadChat.referenceGeneration) {
      cadChat.referenceBusy = false;
      updateCadChatControls();
    }
  }
}

function verifiedCadCitation(citation) {
  if (!citation || typeof citation !== 'object') return false;
  const part = citation.scope === 'current' ? state.data : citation.scope === 'reference' ? cadChat.reference : null;
  const digest = part?.provenance?.part_sha256 || part?.part_sha256;
  return Boolean(digest) && digest === citation.part_sha256
    && Array.isArray(citation.face_ids) && citation.face_ids.length > 0
    && citation.face_ids.every(id => Number.isInteger(id) && id >= 0 && id < part.num_faces);
}

function highlightCadCitation(citation) {
  if (!verifiedCadCitation(citation)) return;
  if (citation.scope === 'current') {
    cadChat.currentFocus = new Set(citation.face_ids);
    refreshScene();
    if (review.active) {
      cadChatMessage(`当前件 · ${citation.feature_id} · 退出复核后可查看证据面`);
      return;
    }
  } else {
    cadChat.referenceView?.highlight(citation.face_ids);
  }
  cadChatMessage(`${citation.scope === 'current' ? '当前件' : '对照件'} · ${citation.feature_id} · ${citation.face_ids.length} 个证据面`);
}

function cadFactText(fact) {
  const slot = fact.scope === 'reference' ? '对照件' : '当前件';
  const detail = [slot, cadSources[fact.source] || fact.source, `面 ${fact.face_ids.join('、')}`];
  if (typeof fact.parameters?.is_through === 'boolean') {
    const scope = fact.parameters.scope === 'reference_bore_only' ? '参考孔段 ' : '';
    detail.push(scope + (fact.parameters.is_through ? '贯通' : '盲孔'));
  }
  if (fact.operation?.operations?.length) detail.push(`建议工序 ${fact.operation.operations.join('、')}`);
  return `${fact.label}（${fact.feature_id}） · ${detail.join(' · ')}`;
}

function cadCitationButton(citation) {
  const button = document.createElement('button');
  button.type = 'button';
  button.dataset.scope = citation.scope;
  const slot = citation.scope === 'current' ? '当前' : '对照';
  const label = `${slot} · ${citation.label} ${citation.feature_id}`;
  button.textContent = label;
  button.setAttribute('aria-label', label);
  const source = cadSources[citation.source] || '证据';
  const detail = document.createElement('small');
  detail.textContent = `${source} · ${citation.face_ids.length} 个面`;
  button.title = `高亮 ${detail.textContent}`;
  button.append(detail);
  button.onclick = () => highlightCadCitation(citation);
  return button;
}

function verifiedCadExplanation(explanation, citations) {
  if (!['local_model', 'grounded'].includes(explanation?.mode) || !Array.isArray(explanation.paragraphs)) return null;
  const citationIds = new Set(citations.map(citation => citation.id));
  const paragraphs = explanation.paragraphs.filter(paragraph =>
    typeof paragraph?.text === 'string' && paragraph.text.trim() && Array.isArray(paragraph.citation_ids)
    && paragraph.citation_ids.every(id => typeof id === 'string' && citationIds.has(id)));
  if (!paragraphs.length) return null;
  return {mode: explanation.mode, ...(typeof explanation.model === 'string' && {model: explanation.model}),
    paragraphs: paragraphs.map(({text, citation_ids}) => ({text, citation_ids: [...new Set(citation_ids)]}))};
}

function renderCadExplanation(explanation, citations) {
  const block = document.createElement('section');
  block.className = 'cad-explanation';
  block.dataset.mode = explanation.mode;
  const heading = document.createElement('h3');
  heading.className = 'cad-turn-heading';
  const model = explanation.model || cadChat.model;
  heading.textContent = explanation.mode === 'local_model'
    ? `本地模型解读${model ? ` · ${model}` : ''}` : '工艺证据说明';
  block.append(heading);
  const byId = new Map(citations.map(citation => [citation.id, citation]));
  for (const paragraph of explanation.paragraphs) {
    const section = document.createElement('div');
    section.className = 'cad-explanation-paragraph';
    const text = document.createElement('p');
    text.textContent = paragraph.text;
    section.append(text);
    if (paragraph.citation_ids.length) {
      const links = document.createElement('div');
      links.className = 'cad-chat-citations';
      links.append(...paragraph.citation_ids.map(id => cadCitationButton(byId.get(id))));
      section.append(links);
    }
    block.append(section);
  }
  return block;
}

function appendCadRelations(container, fact) {
  for (const relation of fact.relations || []) {
    const label = cadRelations[relation.type];
    if (!label) continue;
    const target = relation.target ? ` · ${relation.target}` : '';
    const faces = [...new Set([...(relation.target_face_ids || []), ...(relation.evidence?.opening_face_ids || []),
      ...(relation.evidence?.transition_face_ids || [])])];
    const citation = {scope: fact.scope, part_sha256: fact.part_sha256, feature_id: relation.id,
      source: fact.source, label: relation.verified ? label : `${label}（候选）`, face_ids: faces};
    if (verifiedCadCitation(citation)) {
      const buttons = document.createElement('div');
      buttons.className = 'cad-chat-citations';
      buttons.append(cadCitationButton(citation));
      container.append(buttons);
    } else {
      const row = document.createElement('p');
      row.textContent = `${citation.label}${target}`;
      container.append(row);
    }
  }
}

function cadSimilarityDetails(facts) {
  if (!facts?.similarities?.length) return null;
  const details = document.createElement('details');
  details.className = 'disclosure cad-similarity';
  const summary = document.createElement('summary');
  summary.textContent = '相似度比较依据';
  details.append(summary);
  const percent = value => `${(value * 100).toFixed(1)}%`;
  for (const match of facts.similarities) {
    const title = document.createElement('p');
    const slot = match.scope === 'reference' ? '对照件' : '当前件';
    title.textContent = `${slot} ${match.feature_id} · 相似度 ${percent(match.score)} · 证据覆盖 ${percent(match.coverage)}`;
    const components = document.createElement('p');
    components.textContent = Object.entries(match.components || {}).map(([name, value]) => {
      const weight = facts.weights?.[name];
      const weightText = Number.isFinite(weight) ? `（权重 ${percent(weight)}）` : '';
      return `${cadSimilarityComponents[name] || name} ${percent(value)}${weightText}`;
    }).join(' · ');
    details.append(title, components);
    if (match.compared_dimensions?.length) {
      const dimensions = document.createElement('p');
      dimensions.textContent = match.compared_dimensions.map(name => cadRatios[name] || name).join('、');
      details.append(dimensions);
    }
  }
  return details;
}

function appendCadTurn(turn) {
  const log = $('cad-chat-log');
  const wrapper = document.createElement('article');
  wrapper.className = 'cad-chat-turn';
  for (const [kind, content] of [['question', turn.question], ['response', turn.response.answer]]) {
    const text = document.createElement('p');
    text.className = kind;
    text.textContent = content;
    wrapper.append(text);
  }
  const citations = turn.response.citations || [];
  const explanation = turn.response.explanation;
  if (explanation) wrapper.append(renderCadExplanation(explanation, citations));
  const linked = new Set(explanation?.paragraphs.flatMap(paragraph => paragraph.citation_ids) || []);
  const remainingCitations = citations.filter(citation => !linked.has(citation.id));
  const allMatches = turn.response.action === 'find' && turn.response.facts?.matched_face_ids;
  const shown = new Set(citations.filter(citation => citation.scope === 'current').flatMap(citation => citation.face_ids));
  const resultPart = citations.find(citation => citation.scope === 'current')?.part_sha256;
  const highlightAll = Array.isArray(allMatches) && resultPart && allMatches.some(faceId => !shown.has(faceId));
  if (remainingCitations.length || highlightAll) {
    const list = document.createElement('div');
    list.className = 'cad-chat-citations';
    list.append(...remainingCitations.map(cadCitationButton));
    if (highlightAll) {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = `高亮全部 ${allMatches.length} 个匹配面`;
      button.onclick = () => highlightCadCitation({
        scope: 'current', part_sha256: resultPart, feature_id: '全部匹配',
        source: turn.response.facts.source, face_ids: allMatches,
      });
      list.append(button);
    }
    wrapper.append(list);
  }
  const similarity = cadSimilarityDetails(turn.response.facts);
  if (similarity) wrapper.append(similarity);
  const facts = turn.response.facts?.features || [];
  if (facts.length) {
    const details = document.createElement('details');
    const summary = document.createElement('summary');
    summary.textContent = '尺寸与判定证据';
    details.className = 'disclosure';
    details.append(summary);
    for (const fact of facts) {
      const row = document.createElement('p');
      row.textContent = cadFactText(fact);
      details.append(row);
      row.insertAdjacentHTML('afterend', holeParameters(fact.parameters) + holeEvidence(fact.evidence));
      appendCadRelations(details, fact);
    }
    wrapper.append(details);
  }
  log.append(wrapper);
  log.scrollTop = log.scrollHeight;
}

async function sendCadQuestion(event) {
  event.preventDefault();
  const input = $('cad-chat-question');
  const question = input.value.trim();
  const snapshot = state.data?.cad_chat_snapshot_id;
  const reference = cadChat.reference?.cad_chat_snapshot_id ?? null;
  if (!snapshot || !question || cadChat.request) return;
  const selection = [...(cadChat.currentFocus.size ? cadChat.currentFocus : state.selected)];
  const request = new AbortController();
  const generation = cadChat.generation;
  cadChat.request = request;
  updateCadChatControls();
  cadChatMessage('正在调用本地模型并核对工艺证据…');
  try {
    const response = await fetch('/api/cad-chat', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, signal: request.signal,
      body: JSON.stringify({snapshot_id: snapshot, reference_snapshot_id: reference,
        conversation_id: cadChat.conversationId, question, selected_face_ids: selection}),
    });
    const result = await response.json();
    if (generation !== cadChat.generation) return;
    if (!response.ok) {
      if (result.code === 'conversation_expired') cadChat.conversationId = null;
      if (['planner_unavailable', 'planner_timeout', 'model_missing'].includes(result.code)) cadChat.modelState = 'unavailable';
      throw new Error(result.error || '模型对话暂不可用。');
    }
    if (result.snapshot_id !== snapshot || result.reference_snapshot_id !== reference) return;
    cadChat.conversationId = result.conversation_id;
    const citations = (result.citations || []).filter(verifiedCadCitation);
    const explanation = verifiedCadExplanation(result.explanation, citations);
    cadChat.modelState = explanation?.mode || 'grounded';
    const reportResult = {status: result.status, action: result.action, answer: result.answer,
      facts: result.facts, citations, focus_face_ids: result.focus_face_ids};
    if (explanation) reportResult.explanation = explanation;
    const turn = {question, selected_face_ids: selection, response: reportResult};
    cadChat.turns.push(turn);
    appendCadTurn(turn);
    if (input.value.trim() === question) input.value = '';
    if (result.focus_face_ids?.length) {
      cadChat.currentFocus = new Set(result.focus_face_ids);
      refreshScene();
    }
    if (result.action === 'compare' && result.status === 'ok') {
      const referenceFaces = citations.filter(citation => citation.scope === 'reference');
      cadChat.referenceView?.highlight(referenceFaces.flatMap(citation => citation.face_ids));
    }
    cadChatMessage('');
  } catch (error) {
    if (generation === cadChat.generation && error.name !== 'AbortError') cadChatMessage(error.message, true);
  } finally {
    if (generation === cadChat.generation) {
      cadChat.request = null;
      updateCadChatControls();
    }
  }
}

function initCadChatHandlers() {
  $('open-cad-chat').onclick = () => { showCadChat(true); $('cad-chat-question').focus(); };
  $('close-cad-chat').onclick = () => { showCadChat(false); $('open-cad-chat').focus(); };
  $('choose-cad-reference').onclick = () => $('cad-reference-file').click();
  $('cad-reference-file').onchange = event => {
    const file = event.target.files[0];
    event.target.value = '';
    uploadCadReference(file);
  };
  $('clear-cad-reference').onclick = () => {
    cadChat.referenceGeneration++;
    cadChat.referenceBusy = false;
    cadChat.reference = null;
    cadChat.referenceView?.load(null);
    $('cad-reference').hidden = true;
    resetCadChatContext();
    refreshScene();
  };
  $('cad-chat-form').onsubmit = sendCadQuestion;
  $('cad-chat-prompts').onclick = event => {
    const prompt = cadPrompts[event.target.closest('[data-cad-prompt]')?.dataset.cadPrompt];
    if (!prompt) return;
    const input = $('cad-chat-question');
    input.value = prompt;
    input.focus();
    const referenceId = '【特征编号】';
    const placeholder = prompt.indexOf(referenceId);
    if (placeholder >= 0) input.setSelectionRange(placeholder, placeholder + referenceId.length);
    if (!cadChat.currentFocus.size && !state.selected.size) cadChatMessage('请先在三维视图选中特征。');
  };
  $('clear-cad-highlight').onclick = () => {
    cadChat.currentFocus.clear();
    cadChat.referenceView?.highlight([]);
    if (state.data) refreshScene();
    cadChatMessage('');
  };
  $('export-cad-chat').onclick = () => {
    const part = data => data && {filename: data.part, sha256: data.provenance?.part_sha256 || data.part_sha256,
      checkpoint: data.ckpt, assembly_scope: data.assembly_scope};
    download({schema_version: 'brep-cad-chat-report-v1', exported_at: new Date().toISOString(),
      current_part: part(state.data), reference_part: part(cadChat.reference), units: {length: 'mm', angle: 'deg'},
      turns: cadChat.turns}, `${state.data.part}.cad-chat.json`);
  };
}
