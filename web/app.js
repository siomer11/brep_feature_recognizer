/* Local diagnostic workbench. Geometry and every overlay share parser face IDs. */
'use strict';
const $ = id => document.getElementById(id);
const stageNames = {geometry:'01 / 几何解析',local:'02 / 局部感知',encoding:'03 / 拓扑编码',prediction:'04 / 识别结果',errors:'05 / 误差诊断'};
const state = {data:null,taxonomy:[],methods:[],holeMode:false,unifiedMode:false,stage:'prediction',selected:new Set(),activeFace:null,lastFile:null,queueId:null,labels:[],members:[],ignored:new Set(),similarity:'face_context',solids:[],solidByFace:new Map(),solidById:new Map()};
const escapeHtml = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function colorFor(i){const hue=((i*.61803398875)%1)*360;return `hsl(${hue},65%,55%)`;}
function className(i){return state.holeMode&&i===24?'非孔面':state.taxonomy.find(c=>c.class_id===i)?.cn || `类别 ${i}`;}
function methodColor(instance) {
  const index = state.methods.findIndex(method => method.method_id === instance.method_id);
  return colorFor(index >= 0 ? index + 1 : 0);
}
function instanceColor(instance, index) {
  switch ($('color-mode').value) {
    case 'method': return methodColor(instance);
    case 'semantic': return colorFor(instance.class_id);
    default: return instance.color || colorFor(instance.instance_id ?? index);
  }
}
function stageName() {
  if (state.holeMode && state.stage === 'encoding') return '03 / 孔拓扑';
  if (state.holeMode && state.stage === 'errors') return '05 / 判定依据';
  return stageNames[state.stage];
}
function currentSource(){return $('result-source').value;}
function draftInstances(){
  const groups=new Map();
  state.members.forEach((instanceId,faceId)=>{if(instanceId!==null&&state.labels[faceId]!==null&&state.labels[faceId]!==24){if(!groups.has(instanceId))groups.set(instanceId,{instance_id:instanceId,class_id:state.labels[faceId],face_ids:[],color:colorFor(instanceId)});groups.get(instanceId).face_ids.push(faceId);}});
  return [...groups.values()].sort((a,b)=>a.instance_id-b.instance_id);
}
function currentInstances(){
  if(!state.data)return [];
  if(currentSource()==='annotation')return draftInstances();
  if(currentSource()==='truth')return state.data.ground_truth?.instances||[];
  return state.data.instances||[];
}
function currentLabel(id){
  if(currentSource()==='annotation')return state.labels[id];
  if(currentSource()==='truth')return state.data.ground_truth?.semantic_labels[id];
  return state.data.per_face[id].class_id;
}
function getMembership(){const map=new Map();currentInstances().forEach((inst,index)=>inst.face_ids.forEach(id=>map.set(id,{inst,index})));return map;}

const solidTypes = {workpiece:'工件', fastener:'外螺纹紧固件', other:'其他实体'};
function solidName(solid) {
  return solid.name || `实体 #${solid.solid_id}`;
}
function configureAssembly(data) {
  state.solids = state.holeMode || state.unifiedMode ? (data.solids || []) : [];
  state.solidById = new Map(state.solids.map(solid => [String(solid.solid_id), solid]));
  state.solidByFace = new Map();
  for (const solid of state.solids) {
    for (const id of solid.face_ids || []) {
      state.solidByFace.set(id, state.solidByFace.has(id) ? null : solid);
    }
  }
  for (const face of data.per_face) {
    const solid = state.solidById.get(String(face.solid_id));
    if (solid) state.solidByFace.set(face.face_id, solid);
  }

  const fastenerCount = state.solids.filter(solid => solid.kind === 'fastener').length;
  $('assembly-panel').hidden = state.solids.length <= 1 && !state.solids.some(solid => solid.external_threads?.length);
  $('fastener-filter').hidden = fastenerCount === 0;
  $('hide-fasteners').checked = state.holeMode && fastenerCount > 0 && fastenerCount < state.solids.length;
  $('solid-count').textContent = `${state.solids.length} 个实体`;
  $('solid-filter').replaceChildren(new Option('全部实体', ''));
  for (const solid of state.solids) {
    const type = solidTypes[solid.kind];
    const description = state.unifiedMode ? `${solid.num_instances} 个实例` : solid.num_holes > 0 ? `${solid.num_holes} 个孔` : type;
    const modeledThread = solid.external_threads?.some(profile => profile.evidence === 'modeled_external_thread');
    const label = [solidName(solid), description, modeledThread && '含建模外螺纹'].filter(Boolean).join(' · ');
    $('solid-filter').add(new Option(label, String(solid.solid_id)));
  }
  updateAssemblyStatus();
}
function updateAssemblyStatus() {
  const activeSolid = state.solidById.get($('solid-filter').value);
  $('locate-external-threads').hidden = !activeSolid?.external_threads?.some(profile => profile.face_ids.length);
  const hiddenCount = $('hide-fasteners').checked ? state.solids.filter(solid => solid.kind === 'fastener').length : 0;
  $('assembly-status').textContent = activeSolid ? `当前显示 ${solidName(activeSolid)}` : hiddenCount > 0
    ? `已隐藏 ${hiddenCount} 个外螺纹紧固件` : '当前显示全部实体';
}
function faceAllowed(id) {
  if (!state.solids.length) return true;
  const solid = state.solidByFace.get(id);
  const filter = $('solid-filter').value;
  if (filter && filter !== String(solid?.solid_id)) return false;
  return !$('hide-fasteners').checked || solid?.kind !== 'fastener';
}
function externalThreadAt(faceId) {
  return state.solidByFace.get(faceId)?.external_threads?.find(profile => profile.face_ids.includes(faceId));
}

const externalHighlight = '#127b90';
function listedInstances() {
  return currentInstances().map((instance,index)=>({instance,index}))
    .filter(({instance})=>instance.face_ids.some(faceAllowed));
}
function refreshAssemblyFilter() {
  if (!state.data) return;
  state.selected = new Set([...state.selected].filter(faceAllowed));
  if (!state.selected.has(state.activeFace)) state.activeFace = state.selected.values().next().value ?? null;
  updateAssemblyStatus();
  refreshSelection();
}

let scene,camera,renderer,controls,world,meshGroup,overlayGroup,raycaster;
let faceMeshes=[],extent=100,center=[0,0,0];
function init3D(){
  if(!window.THREE||!THREE.OrbitControls){$('dependency-error').hidden=false;return;}
  try{
    scene=new THREE.Scene();scene.background=new THREE.Color('#eaf0f3');
    camera=new THREE.PerspectiveCamera(42,1,.01,100000);
    renderer=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.localClippingEnabled=true;
    $('viewport').appendChild(renderer.domElement);
    controls=new THREE.OrbitControls(camera,renderer.domElement);controls.enableDamping=true;
    scene.add(new THREE.HemisphereLight(0xffffff,0x78909a,.9));
    const lamp=new THREE.DirectionalLight(0xffffff,.8);lamp.position.set(1,2,3);scene.add(lamp);
    world=new THREE.Group();meshGroup=new THREE.Group();overlayGroup=new THREE.Group();world.add(meshGroup,overlayGroup);scene.add(world);
    raycaster=new THREE.Raycaster();camera.position.set(100,80,130);
    const resize=()=>{const w=$('viewport').clientWidth,h=$('viewport').clientHeight,aspect=w/h;camera.position.multiplyScalar(Math.max(1,1/aspect)/Math.max(1,1/camera.aspect));camera.aspect=aspect;camera.updateProjectionMatrix();renderer.setSize(w,h);};
    new ResizeObserver(resize).observe($('viewport'));resize();
    let down=null;
    renderer.domElement.addEventListener('pointerdown',e=>{down=[e.clientX,e.clientY];});
    renderer.domElement.addEventListener('click',e=>{
      if(down&&Math.hypot(e.clientX-down[0],e.clientY-down[1])>5)return;
      const rect=renderer.domElement.getBoundingClientRect();
      raycaster.setFromCamera(new THREE.Vector2((e.clientX-rect.left)/rect.width*2-1,-(e.clientY-rect.top)/rect.height*2+1),camera);
      const hits=raycaster.intersectObjects(faceMeshes.filter(m=>m.visible),false);
      const hit=hits.find(h=>!$('clipping').checked||h.point.z>=Number($('clip-position').value)*extent*.6);
      if(hit)selectFace(hit.object.userData.faceId,e.shiftKey);
    });
    (function animate(){requestAnimationFrame(animate);controls.update();renderer.render(scene,camera);})();
  }catch(error){$('dependency-error').hidden=false;$('dependency-error').textContent='无法创建三维视图：'+error.message;}
}
function disposeGroup(group){if(!group)return;while(group.children.length){const obj=group.children[0];group.remove(obj);obj.traverse(child=>{child.geometry?.dispose();if(child.material){(Array.isArray(child.material)?child.material:[child.material]).forEach(m=>m.dispose());}});}}
function buildGeometry(){
  if(!meshGroup)return;
  disposeGroup(meshGroup);disposeGroup(overlayGroup);faceMeshes=[];
  for(const mesh of state.data.mesh||[]){
    if(!mesh?.vertices?.length)continue;
    const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.Float32BufferAttribute(mesh.vertices.flat(),3));geometry.setIndex(mesh.triangles.flat());geometry.computeVertexNormals();
    const material=new THREE.MeshPhongMaterial({color:mesh.color||'#b5c4cc',side:THREE.DoubleSide,shininess:28});
    const object=new THREE.Mesh(geometry,material);object.userData.faceId=mesh.face_id;meshGroup.add(object);faceMeshes.push(object);
  }
  fitCamera();
}
function fitCamera(){
  if(!camera)return;
  const box = new THREE.Box3();
  const allowed = faceMeshes.filter(mesh=>faceAllowed(mesh.userData.faceId));
  for(const mesh of allowed.length ? allowed : faceMeshes){
    if (!mesh.geometry.boundingBox) mesh.geometry.computeBoundingBox();
    box.union(mesh.geometry.boundingBox);
  }
  if(!box.isEmpty()){
    center=box.getCenter(new THREE.Vector3()).toArray();
    extent=Math.max(...box.getSize(new THREE.Vector3()).toArray(),1);
    world.position.set(...center.map(x=>-x));
  }
  camera.near=Math.max(extent/10000,.0001);camera.far=extent*100;
  camera.position.set(extent*.95,extent*.75,extent*1.35).multiplyScalar(Math.max(1,1/camera.aspect));
  camera.updateProjectionMatrix();controls.target.set(0,0,0);controls.update();
}
function lineSegments(segments,color,opacity=1){
  if(!segments.length||!overlayGroup)return;
  const geometry=new THREE.BufferGeometry().setFromPoints(segments.flat().map(v=>new THREE.Vector3(...v)));
  const line=new THREE.LineSegments(geometry,new THREE.LineBasicMaterial({color,transparent:opacity<1,opacity,depthTest:false}));line.renderOrder=2;overlayGroup.add(line);
}
function dots(points,color,size){if(!points.length||!overlayGroup)return;const geometry=new THREE.BufferGeometry().setFromPoints(points.map(v=>new THREE.Vector3(...v)));const object=new THREE.Points(geometry,new THREE.PointsMaterial({color,size,depthTest:false}));object.renderOrder=3;overlayGroup.add(object);}
const decisionProbeTypes = {
  opening: ['#147d67', '支持开口'],
  clear: ['#bd7730', '未遇材料，边界未支持开口'],
  blocked: ['#c54e4b', '探测点被材料阻挡']
};
function decisionProbeType(probe) {
  if (!probe.outside_clear) return 'blocked';
  return probe.aperture_supported ? 'opening' : 'clear';
}
function errorFaceSets(){
  const data=state.data,report=data?.errors;
  const groups={falsePositive:new Set(),falseNegative:new Set(),split:new Set(),merge:new Set()};
  if(!report)return groups;
  const add=(set,instances,indices)=>{(indices||[]).forEach(i=>(instances[i]?.face_ids||[]).forEach(id=>set.add(id)));};
  add(groups.falsePositive,data.instances,report.false_positive_indices);add(groups.falseNegative,data.ground_truth.instances,report.false_negative_indices);
  add(groups.split,data.ground_truth.instances,report.split_gt_indices);add(groups.merge,data.instances,report.merge_pred_indices);
  return groups;
}
function refreshScene(){
  if(!state.data)return;
  const membership=getMembership(),errorSets=errorFaceSets();
  const similarity=state.data.diagnostics?.embedding_similarity?.[state.similarity]?.[state.activeFace];
  const showExternal = (state.holeMode || state.unifiedMode) && (state.stage === 'prediction' || state.stage === 'errors');
  for(const mesh of faceMeshes){
    const id=mesh.userData.faceId,label=currentLabel(id),entry=membership.get(id),selected=state.selected.has(id);
    let color=label===null||label<0?'#c7d0d6':label===24?'#788391':colorFor(label);
    const colorMode = $('color-mode').value;
    if(colorMode==='instance'||colorMode==='method')color=entry?instanceColor(entry.inst,entry.index):'#788391';
    if(state.stage==='geometry')color=colorFor(state.data.per_face[id].surface_type);
    if(state.stage==='local')color=selected?'#efaa4a':'#bdcbd2';
    if(state.stage==='encoding'&&similarity){const t=Math.max(0,Math.min(1,(similarity[id]+1)/2));color=new THREE.Color().setHSL(.6*(1-t),.63,.55);}
    if(state.stage==='errors'&&state.data.errors){color='#a7c6b7';if(errorSets.falsePositive.has(id))color='#d75b55';if(errorSets.falseNegative.has(id))color='#e9aa46';if(errorSets.split.has(id))color='#935dc1';if(errorSets.merge.has(id))color='#327eb9';}
    const selectedExternal = showExternal && selected && externalThreadAt(id);
    if (selectedExternal) color = externalHighlight;
    mesh.material.color.set(color);mesh.material.emissive.set(selected?'#173d35':'#000000');
    mesh.material.transparent=$('transparent-stock').checked&&label===24&&!selectedExternal;mesh.material.opacity=mesh.material.transparent ? 0.16 : 1;mesh.material.depthWrite=!mesh.material.transparent;
    mesh.material.clippingPlanes=$('clipping').checked?[new THREE.Plane(new THREE.Vector3(0,0,1),-Number($('clip-position').value)*extent*.6)]:[];
    mesh.visible=faceAllowed(id)&&(!$('isolate').checked||state.selected.size===0||selected);
  }
  disposeGroup(overlayGroup);
  const diagnostic=state.data.diagnostics,face=diagnostic?.faces?.find(f=>f.face_id===state.activeFace);
  if(face&&(state.stage==='geometry'||state.stage==='local')){
    const origin=face.lrf.origin;
    face.lrf.axes.forEach((axis,i)=>lineSegments([[origin,origin.map((x,j)=>x+axis[j]*extent*.12)]],['#d75252','#2d9c6a','#447ece'][i]));
    if(state.stage==='geometry'){
      dots(face.uv_points||[],'#e18235',extent*.008);
      for(const wire of face.boundary_wires||[]){
        const segments=(wire.polylines||[]).flatMap(points=>points.slice(1).map((p,i)=>[points[i],p]));
        lineSegments(segments,wire.kind==='inner'?'#be4f97':'#167b83');
      }
    }
    if(state.stage==='local'){
      lineSegments((face.ray_segments||[]).filter(r=>r.hit).map(r=>[r.origin,r.end]),'#c68a29',.7);
      lineSegments((face.ray_segments||[]).filter(r=>!r.hit).map(r=>[r.origin,r.end]),'#66a9bd',.3);
      dots((face.ray_segments||[]).filter(r=>r.hit).map(r=>r.end),'#be682e',extent*.007);
      lineSegments((face.probe_rays||[]).map(r=>[r.origin,r.end]),'#9b50b2',.65);
      dots((face.probe_rays||[]).filter(r=>r.hit).map(r=>r.end),'#773b8d',extent*.009);
      for (const [type, [color]] of Object.entries(decisionProbeTypes)) {
        dots((face.decision_probes || []).filter(probe=>decisionProbeType(probe)===type).map(probe=>probe.point), color, extent*.013);
      }
    }
  }
  if(state.stage==='encoding'&&diagnostic){
    const centroids=new Map(state.data.per_face.map(f=>[f.face_id,f.centroid]));
    const segments=pairs=>(pairs||[]).filter(([i,j])=>state.activeFace===null||i===state.activeFace||j===state.activeFace).filter(([i,j])=>centroids.has(i)&&centroids.has(j)&&faceAllowed(i)&&faceAllowed(j)).map(([i,j])=>[centroids.get(i),centroids.get(j)]);
    lineSegments(segments(diagnostic.physical_edges),'#347f7c',state.holeMode?.42:.85);
    lineSegments(segments(diagnostic.geometric_edges),'#c98d44',.85);
    if(state.holeMode)lineSegments(segments(diagnostic.hole_edges),'#7257bf');
  }
  const caption = state.stage === 'local' && diagnostic?.fov_omitted ? ' · 孔端轴向探测' : '';
  $('view-caption').textContent=stageName()+caption+(currentSource()==='truth'?' · 真值':currentSource()==='annotation'?' · 人工草稿':'');
  renderLegend();
}
function renderLegend(){
  let items=[];
  if(state.stage==='geometry')items=[['#167b83','外环'],['#be4f97','内环'],...new Set(state.data.per_face.filter(f=>faceAllowed(f.face_id)).map(f=>f.surface_type))].map(item=>Array.isArray(item)?item:[colorFor(item),`曲面类型 ${item}`]);
  else if(state.stage==='local')items=[['#d75252','LRF X'],['#2d9c6a','LRF Y'],['#447ece','LRF Z'],
    ...(state.data.diagnostics?.fov_omitted ? Object.values(decisionProbeTypes) : [['#c68a29','FoV 命中'],['#66a9bd','FoV 未命中'],['#9b50b2','截面探针']])];
  else if(state.stage==='encoding')items=state.holeMode
    ? [['#347f7c','物理共边'],...(state.data.diagnostics?.geometric_edges?.length ? [['#c98d44','共轴候选']] : []),['#7257bf','同孔内共边']]
    : [['#347f7c','物理共边'],['#c98d44','几何关系'],['#d74747','高特征相似度']];
  else if(state.stage==='errors'&&state.data.errors)items=[['#d75b55','误检'],['#e9aa46','漏检'],['#935dc1','拆分'],['#327eb9','合并']];
  else if($('color-mode').value==='method'){
    const represented = new Map(listedInstances().map(({instance}) => [instance.method_id, instance]));
    items=[...represented.values()].map(instance => [methodColor(instance), instance.method_cn || '待定']).concat([['#788391','非孔面']]);
  }
  else if($('color-mode').value==='instance')items=listedInstances().slice(0,12).map(({instance,index})=>[instanceColor(instance,index),`实例 ${instance.instance_id??index}`]);
  else items=[...new Set(state.data.per_face.filter(f=>faceAllowed(f.face_id)).map(f=>currentLabel(f.face_id)))].filter(i=>i!==null&&i>=0).slice(0,12).map(i=>[i===24?'#788391':colorFor(i),className(i)]);
  if ((state.holeMode || state.unifiedMode) && (state.stage === 'prediction' || state.stage === 'errors') &&
      [...state.selected].some(externalThreadAt)) items.push([externalHighlight, '选中外牙面']);
  $('legend').innerHTML=items.map(([color,label])=>`<span><i class="swatch" style="background:${color}"></i>${escapeHtml(label)}</span>`).join('');
}
function selectFace(id,multi=false){
  if(!faceAllowed(id))return;
  if(!multi)state.selected.clear();
  if(multi&&state.selected.has(id))state.selected.delete(id);else state.selected.add(id);
  state.activeFace=state.selected.has(id)?id:state.selected.values().next().value??null;
  refreshSelection();
}
function refreshSelection(){renderLists();refreshScene();renderDetails();renderAnnotationProgress();}
const threadLabels = {
  modeled_internal_thread: '建模内螺纹',
  possible_internal_thread: '疑似内螺纹',
  possible_mating_thread: '疑似配合螺纹'
};
const clearanceLabel = '同轴间隙证据';
function renderInstanceRow(instance, index) {
  const active = instance.face_ids.filter(faceAllowed).every(id => state.selected.has(id));
  const color = state.holeMode ? instanceColor(instance, index) : instance.color || colorFor(instance.instance_id ?? index);
  const name = instance.class_cn || className(instance.class_id);
  const label = state.holeMode ? `孔 #${instance.instance_id ?? index}` : `实例 ${instance.instance_id ?? index} · ${name}`;
  const threadLabel = state.holeMode ? threadLabels[instance.thread?.status] : null;
  const threadBadge = threadLabel && instance.thread.status !== 'modeled_internal_thread'
    ? `<span class="thread-tag">${threadLabel}</span>`
    : instance.fastener_relation?.status === 'coaxial_fastener_clearance'
      ? `<span class="thread-tag clearance-tag">${clearanceLabel}</span>` : '';
  return `<button class="instance-row ${active?'selected':''}" data-instance="${index}"><i class="swatch" style="background:${escapeHtml(color)}"></i><span class="instance-text">${escapeHtml(label)}${threadBadge}</span><small>${instance.face_ids.length} 面</small></button>`;
}
function renderHoleGroups(instances) {
  const byMethod = new Map();
  instances.forEach(({instance, index}) => {
    if (!byMethod.has(instance.method_id)) {
      byMethod.set(instance.method_id, {name:instance.method_cn || '待定', color:methodColor(instance), subtypes:new Map(), count:0});
    }
    const method = byMethod.get(instance.method_id);
    method.count++;
    if (!method.subtypes.has(instance.class_id)) method.subtypes.set(instance.class_id, []);
    method.subtypes.get(instance.class_id).push({instance,index});
  });
  const ordered = state.methods.map(method => byMethod.get(method.method_id)).filter(Boolean);
  const known = new Set(ordered);
  ordered.push(...[...byMethod.values()].filter(method => !known.has(method)));
  return ordered.map(method => {
    const children = [...method.subtypes.values()].map(rows =>
      `<div class="hole-subgroup"><div class="hole-subgroup-title">${escapeHtml(rows[0].instance.class_cn || className(rows[0].instance.class_id))}<span>${rows.length}</span></div>${rows.map(({instance,index})=>renderInstanceRow(instance,index)).join('')}</div>`
    ).join('');
    return `<details class="hole-group" open><summary><i class="swatch" style="background:${escapeHtml(method.color)}"></i>${escapeHtml(method.name)}<small>${method.count} 个孔</small></summary>${children}</details>`;
  }).join('');
}
function renderLists(){
  const instances=listedInstances();$('instance-count').textContent=instances.length;
  const collapsed = new Set([...$('instance-list').querySelectorAll('details:not([open])')].map(group => group.querySelector('summary').textContent));
  const rows = state.holeMode
    ? renderHoleGroups(instances)
    : instances.map(({instance,index})=>renderInstanceRow(instance,index)).join('');
  $('instance-list').innerHTML=rows||`<p class="muted">${state.holeMode?'当前显示范围没有已识别的孔。':'当前结果没有实例。'}</p>`;
  for (const group of $('instance-list').querySelectorAll('details')) {
    group.open = !collapsed.has(group.querySelector('summary').textContent);
  }
  const query=$('face-search').value.toLowerCase();
  $('face-list').innerHTML=state.data.per_face.filter(f=>faceAllowed(f.face_id)&&`${f.face_id} ${f.en} ${f.cn}`.toLowerCase().includes(query)).map(f=>`<button class="face-row ${state.selected.has(f.face_id)?'selected':''}" data-face="${f.face_id}"><span>#${f.face_id}</span><span>${escapeHtml(currentLabel(f.face_id)===null||currentLabel(f.face_id)<0?'未确认':className(currentLabel(f.face_id)))}</span><span class="${Number.isFinite(f.conf)&&f.conf<.9?'low':''}">${currentSource()==='prediction'&&Number.isFinite(f.conf)?f.conf.toFixed(2):''}</span></button>`).join('');
}
function holeParameters(parameters) {
  const descriptors = {
    diameter_mm:['直径','mm'], depth_mm:['深度','mm'], length_mm:['长度','mm'], width_mm:['宽度','mm'],
    radius_mm:['半径','mm'], major_diameter_mm:['大端直径','mm'], minor_diameter_mm:['小端直径','mm'],
    included_angle_deg:['夹角','°'], angle_deg:['角度','°'], slot_length_mm:['长圆孔总长','mm'],
    counterbore_diameter_mm:['扩孔直径','mm'], counterbore_depth_mm:['扩孔深度','mm'],
    bottom_tip_angle_deg:['钻尖夹角','°'], countersink_angle_deg:['埋头夹角','°'],
    bottom_depth_min_mm:['孔底最浅深度','mm'], bottom_depth_max_mm:['孔底最深深度','mm'],
    taper_angle_deg:['锥壁夹角','°'], chamfer_size_mm:['倒角径向宽度','mm'], fillet_radius_mm:['孔口圆角半径','mm']
  };
  const entries = Object.entries(parameters || {}).filter(([, value]) => Number.isFinite(value));
  const format = value => Number.isFinite(value) ? value.toLocaleString('zh-CN',{maximumFractionDigits:3}) : '—';
  let html = parameters?.scope === 'reference_bore_only' ? '<p class="muted">总览尺寸对应参考孔道。各孔道尺寸见下表。</p>' : '';
  if (entries.length) html += '<dl class="hole-parameters">' + entries.map(([key,value]) => {
    if (key === 'reference_bore_face_id') return '';
    const [label, unit] = descriptors[key] || [key, ''];
    return `<div><dt>${escapeHtml(label)}</dt><dd>${format(value)}${unit ? ' '+unit : ''}</dd></div>`;
  }).join('') + '</dl>';
  const surfaces = {cylinder:'圆柱面', cone:'圆锥面', torus:'圆环面', axisymmetric_blend:'轴对称过渡面'};
  if (parameters?.segments?.length) {
    const showAngles = parameters.segments.some(segment => Number.isFinite(segment.included_angle_deg));
    const rows = parameters.segments.map(segment =>
      `<tr><td>${escapeHtml(surfaces[segment.surface] || segment.surface)}</td><td>${format(segment.start_mm)}</td><td>${format(segment.end_mm)}</td><td>${format(segment.min_diameter_mm)}</td><td>${format(segment.max_diameter_mm)}</td>${showAngles ? `<td>${format(segment.included_angle_deg)}</td>` : ''}</tr>`
    ).join('');
    html += `<details class="hole-dimensions"><summary>孔段尺寸（${parameters.segments.length} 段）</summary><div class="hole-table-wrap"><table><thead><tr><th>曲面</th><th>起点 mm</th><th>终点 mm</th><th>最小直径 mm</th><th>最大直径 mm</th>${showAngles ? '<th>锥面夹角 °</th>' : ''}</tr></thead><tbody>${rows}</tbody></table></div></details>`;
  }
  if (parameters?.axes?.length) {
    const rows = parameters.axes.map((bore,index) => {
      const varying = Number.isFinite(bore.min_diameter_mm) && Number.isFinite(bore.max_diameter_mm) &&
        Math.abs(bore.max_diameter_mm - bore.min_diameter_mm) > 1e-5;
      const diameter = varying ? `${format(bore.min_diameter_mm)}～${format(bore.max_diameter_mm)}` : format(bore.diameter_mm);
      return `<tr><td>${index+1}</td><td>${diameter}</td><td>${format(bore.depth_mm)}</td><td>${(bore.axis_vector||[]).map(format).join(', ')}</td></tr>`;
    }).join('');
    const segments = parameters.axes.map((bore,index) => bore.segments?.length
      ? `<details class="hole-dimensions"><summary>孔道 ${index+1} 的分段尺寸</summary>${holeParameters({segments:bore.segments})}</details>` : '').join('');
    html += `<details class="hole-dimensions"><summary>相交孔道（${parameters.axes.length} 支）</summary><div class="hole-table-wrap"><table><thead><tr><th>孔道</th><th>孔径范围 mm</th><th>轴向跨度 mm</th><th>轴向向量</th></tr></thead><tbody>${rows}</tbody></table></div>${segments}</details>`;
  }
  return html;
}
function holeEvidence(evidence) {
  if (!evidence) return '';
  const facts = [
    ['开口数', evidence.opening_count],
    ['开口相邻面', evidence.opening_face_ids],
    ['连续孔壁面', evidence.connected_wall_face_ids],
    ['轴对称过渡面', evidence.blend_transition_face_ids],
    ['内部锥形过渡面', evidence.internal_conical_transition_face_ids],
    ['轴向探针', evidence.axial_probe?.map(probe => probe.outside_clear ? '无阻挡' : '有阻挡').join(' / ')]
  ].filter(([,value]) => value != null && (!Array.isArray(value) || value.length));
  const details = facts.length ? '<dl class="hole-parameters">'+facts.map(([label,value]) =>
    `<div><dt>${label}</dt><dd>${escapeHtml(Array.isArray(value)?value.map(id=>`#${id}`).join('、'):value)}</dd></div>`
  ).join('')+'</dl>' : '';
  const notes = {
    noncoaxial_cylinder_walls_share_intersection_edges: '不同轴线的圆柱孔壁在交线处相接。',
    noncoaxial_conical_walls_share_intersection_edges: '不同轴线的孔壁通过实际交线连通，其中包含锥形孔壁。',
    coaxial_cylinders_connected_by_internal_conical_transition: '不同直径的共轴圆柱孔段由内部锥面连接，孔口通畅或孔底封闭已核验。',
    two_equal_radius_semicircular_ends_and_two_tangent_planar_walls: '两端为等半径半圆，与两侧平面孔壁相切。',
    coaxial_diameter_changes_connected_by_concentric_annular_shoulders: '不同直径的共轴孔壁由同心环形台阶相连。',
    cylindrical_bore_ends_at_a_measured_conical_apex: '圆柱孔壁在锥尖处终止。',
    small_conical_mouth_under_radial_and_axial_chamfer_thresholds: '孔口锥面的径向宽度和轴向深度在倒角判定范围内。',
    entry_cone_expands_the_cylindrical_bore: '入口锥面从圆柱孔壁向外扩张。',
    conical_main_wall_with_two_axial_openings: '主孔壁为锥面，轴向两端均有开口。',
    toroidal_mouth_is_coaxial_with_the_bore: '孔口圆环面与主孔共轴。',
    cylindrical_bore_ends_at_a_planar_bottom: '圆柱孔壁在平面孔底终止。',
    closed_planar_bottom_with_multiple_axial_levels: '多级平面在轴向构成封闭孔底。',
    two_axial_openings_match_the_trimmed_cylindrical_wall: '轴向两端开口与裁剪后的圆柱孔壁相接。',
    helical_bore_boundaries_match_on_two_radii: '孔壁两个不同半径处的螺旋边界具有一致的导程。',
    surrounding_material_confirms_internal_thread: '螺旋孔壁的径向外侧有实体材料。',
    axisymmetric_blend_bounded_by_two_coaxial_circular_edges: '轴对称过渡面连接两侧共轴的圆形截面。'
  };
  const reasons = (Array.isArray(evidence) ? evidence : evidence.notes) || [];
  return details + (reasons.length ? '<ul class="hole-evidence">'+reasons.map(reason=>`<li>${escapeHtml(notes[reason] || reason)}</li>`).join('')+'</ul>' : '');
}
function millimeterDetails(fields) {
  const values = fields.filter(([, value]) => Number.isFinite(value)).map(([label, value]) =>
    `<div><dt>${label}</dt><dd>${value.toLocaleString('zh-CN',{maximumFractionDigits:3})} mm</dd></div>`
  ).join('');
  return values ? `<dl class="hole-parameters">${values}</dl>` : '';
}
function threadDetails(thread) {
  const title = threadLabels[thread?.status];
  if (!title) return '';
  const mating = thread.status === 'possible_mating_thread';
  const fields = mating ? [
    ['紧固件外螺纹大径', thread.fastener_major_diameter_mm],
    ['紧固件外螺纹小径', thread.fastener_minor_diameter_mm],
    ['紧固件外螺纹螺距', thread.fastener_pitch_mm],
    ['轴向重合长度', thread.overlap_mm]
  ] : [
    ['螺纹大径', thread.major_diameter_mm],
    ['螺纹小径', thread.minor_diameter_mm],
    ['螺距', thread.pitch_mm],
    ['导程', thread.lead_mm],
    ['螺纹长度', thread.length_mm]
  ];
  const fastener = mating ? state.solidById.get(String(thread.fastener_solid_id)) : null;
  const hint = mating
    ? `${fastener ? solidName(fastener) : `实体 #${thread.fastener_solid_id ?? '—'}`} 的外螺纹与此孔同轴并有轴向重叠。以下为紧固件尺寸，孔内螺纹规格待核对。`
    : thread.status === 'modeled_internal_thread'
      ? '尺寸根据 STEP 中显式建模的内螺纹几何估算。'
      : '几何具有部分螺纹迹象，孔型与尺寸需复查。';
  return `<section class="thread-details"><h3>${title}</h3><p>${escapeHtml(hint)}</p>${millimeterDetails(fields)}</section>`;
}
function clearanceDetails(relation) {
  if (relation?.status !== 'coaxial_fastener_clearance') return '';
  const fastener = state.solidById.get(String(relation.fastener_solid_id));
  const name = fastener ? solidName(fastener) : `实体 #${relation.fastener_solid_id ?? '—'}`;
  const dimensions = millimeterDetails([
    ['孔壁直径', relation.bore_diameter_mm], ['紧固件外螺纹大径', relation.fastener_major_diameter_mm],
    ['轴向重合长度', relation.overlap_mm]
  ]);
  return `<section class="thread-details"><h3>${clearanceLabel}</h3><p>此孔与${escapeHtml(name)}同轴，且孔壁直径大于对应外螺纹大径。</p>${dimensions}</section>`;
}
function externalThreadDetails(profile) {
  const modeled = profile.evidence === 'modeled_external_thread';
  const title = modeled ? '建模外螺纹' : '环形简化外牙';
  const details = millimeterDetails([
    ['外螺纹大径', profile.major_diameter_mm], ['外螺纹小径', profile.minor_diameter_mm],
    ['导程', profile.lead_mm], ['牙间轴向距离', profile.pitch_mm], ['外牙几何长度', profile.length_mm]
  ]);
  return `<section class="thread-details"><h3>${title}</h3><p>尺寸由该实体的外牙轮廓估算。</p>${details}</section>`;
}
const subtypeStatusLabels = {
  no_trained_subtype_head:'当前权重缺少经监督的孔子类头', model_unconfirmed:'查询分类头选择未确认',
  below_threshold:'子类分数低于验证集阈值', untrained_subtype:'当前权重缺少候选子类监督',
  incompatible_taxonomy:'通用类别与子类的标签口径不同'
};
const holeConflictLabels = {
  taxonomy_scope:'通用类别与孔子类口径不同', face_set_difference:'查询与几何测量覆盖的面集合有差异',
  ambiguous_rule_overlap:'查询与多个几何区域重叠，或一个几何区域被多个查询覆盖',
  rule_parent_taxonomy_conflict:'几何形状或通盲状态与通用类别存在冲突',
  neural_rule_subtype_difference:'查询子类与几何判据有差异',
  internal_thread_geometry_unconfirmed:'内部螺旋牙形证据不足',
  internal_thread_geometry_missing:'缺少可对应的孔内螺旋牙形'
};
const inputEvidenceLabels = {
  cylinder:'圆柱面', cone:'圆锥面', torus:'圆环面', plane:'平面', inward_radial_cosine:'法向径向分量',
  has_inner_wire:'面含内环', adjacent_inner_wire:'相邻内环', axial_clear_end_fraction:'轴端通畅比例',
  axial_aperture_end_fraction:'轴端开口比例', radial_material_support:'径向材料支撑比例',
  annular_step:'环形台阶', internal_conical_transition:'内部锥形过渡', revolved_transition:'回转过渡',
  planar_bottom:'平面封底', helical_spline_edge:'螺旋样条边', compatible_helical_flank:'一致导程牙侧'
};
function unifiedHoleDetails(hole, observation) {
  let html = '';
  if (hole) {
    const status = subtypeStatusLabels[hole.subtype.status];
    html += `<p>查询孔子类 <strong>${escapeHtml(hole.subtype.label)}</strong>${status ? ` · ${status}` : ''}</p>`;
    if (Number.isFinite(hole.subtype.score) && hole.subtype.status === 'neural_subtype') {
      html += `<p>子类分数 ${hole.subtype.score.toFixed(3)}</p>`;
    }
    if (hole.conflicts.length) html += '<ul class="hole-evidence">' + hole.conflicts.map(
      name => `<li>${escapeHtml(holeConflictLabels[name] || name)}</li>`).join('') + '</ul>';
    const measure = hole.geometry;
    if (measure) {
      html += `<p>几何测量参考 <strong>${escapeHtml(measure.rule_subtype_label)}</strong> · 面集 IoU ${measure.iou.toFixed(3)}</p>`;
      html += holeParameters(measure.parameters) + threadDetails(measure.thread) + clearanceDetails(measure.fastener_relation);
      if (state.stage === 'errors') html += holeEvidence(measure.evidence);
    }
    const method = hole.machining_suggestion;
    if (method) html += `<p>按实测几何建议 <strong>${escapeHtml(method.method_cn)}</strong> · ${escapeHtml(method.operations.join(' → '))}</p>`;
  }
  if (observation && state.stage === 'errors') {
    const thread = threadLabels[observation.thread_status] ||
      (observation.fastener_status === 'coaxial_fastener_clearance' ? clearanceLabel : '');
    html += `<p>选中面几何复核 <strong>${escapeHtml(observation.subtype)}</strong>${thread ? ` · ${thread}` : ''}</p>`;
  }
  return html;
}
function renderDetails(){
  const data=state.data,id=state.activeFace;
  if(!data)return;
  const fovOmitted = data.diagnostics?.fov_omitted;
  if(id===null){$('detail-title').textContent='选中面诊断';$('details').innerHTML='<p class="muted">点击一个面查看阶段详情；Shift 点击可多选。</p>';
    if (state.stage === 'local' && fovOmitted) $('details').innerHTML += '<p>大型装配省略 FoV 射线采样。选择孔面查看轴向判定探测点。</p>';
    $('info3d').textContent='尚未选择面';return;}
  const f=data.per_face[id],diagnostic=data.diagnostics?.faces?.find(x=>x.face_id===id);
  $('detail-title').textContent=`面 #${id} · 已选 ${state.selected.size} 面`;
  const instance = getMembership().get(id)?.inst;
  const label = currentLabel(id) === null || currentLabel(id) < 0 ? '未确认' : className(currentLabel(id));
  const faceName = state.holeMode && instance ? (instance.class_cn || label) : label;
  const confidence = !state.holeMode && Number.isFinite(f.conf) ? ` · ${state.unifiedMode?'查询类别分数':'语义得分'} ${f.conf.toFixed(3)}（未校准）` : '';
  $('info3d').textContent=`面 #${id} · ${faceName}${confidence}`;
  let html=`<div class="diagnostic-grid"><div><span>曲面类型 </span><b>${f.surface_type}</b></div><div><span>${state.holeMode?'孔特征 ':'预测类别 '}</span><b>${escapeHtml(f.cn)}</b></div><div><span>实例 </span><b>${instance?.instance_id??'未分配'}</b></div><div><span>面 ID </span><b>${id}</b></div></div>`;
  const solid = state.solidByFace.get(id);
  if (solid) html += `<p>所属实体 <strong>${escapeHtml(solidName(solid))}</strong> · ${escapeHtml(solidTypes[solid.kind] || '实体')}</p>`;
  if(state.holeMode && instance && (state.stage==='prediction'||state.stage==='errors')){
    html += `<p>建议加工方法：<strong>${escapeHtml(instance.method_cn || '待定')}</strong></p>`+holeParameters(instance.parameters);
    if (instance.suggested_operations?.length) html += `<p>工序参考：${escapeHtml(instance.suggested_operations.join(' → '))}</p>`;
    html += threadDetails(instance.thread) + clearanceDetails(instance.fastener_relation);
  }
  if (state.unifiedMode && currentSource()==='prediction' && (state.stage==='prediction'||state.stage==='errors')) {
    html += unifiedHoleDetails(instance?.hole, diagnostic?.hole_rule_observation);
  }
  if ((state.holeMode || state.unifiedMode) && (state.stage==='prediction'||state.stage==='errors')) {
    const profile = externalThreadAt(id);
    if (profile) html += externalThreadDetails(profile);
  }
  if(state.stage==='geometry')html+=`<p>${fovOmitted ? '显示局部参考系。大型装配省略 UV 采样。' : `显示局部参考系与有效 UV 采样（${diagnostic?.uv_points?.length??0} 点）。`} 实际边界环 ${diagnostic?.boundary_wires?.length??0} 个（青色外环 / 紫色内环）。</p>`;
  if(state.stage==='local'&&diagnostic){
    if (fovOmitted) {
      html += '<p>大型装配省略 FoV 射线与截面采样。三维视图显示此孔的轴向判定探测点。</p>';
      const probes = diagnostic.decision_probes || [];
      html += probes.length ? `<ul class="hole-evidence">${probes.map((probe,i)=>`<li>孔轴端 ${i+1} · ${decisionProbeTypes[decisionProbeType(probe)][1]}</li>`).join('')}</ul>`
        : '<p class="muted">此面无孔端轴向探测记录。</p>';
    } else {
      const rays=diagnostic.ray_segments||[];
      html+=`<p>FoV：${rays.length} 条射线 / ${rays.filter(r=>r.hit).length} 次命中。截面探针：${diagnostic.probe_rays?.length??0} 条射线；向量：${diagnostic.probe_samples?.length??0} 维。</p>`;
      html+=(diagnostic.gate_weights||[]).map((weight,i)=>`<div class="gate-row"><span>${['几何','边界环 / LRF','UV 网格','FoV','截面探针'][i]}</span><div class="gate-track"><div class="gate-fill" style="width:${weight*100}%"></div></div><span>${(weight*100).toFixed(1)}%</span></div>`).join('');
      const samples=diagnostic.probe_samples||[], low=Math.min(0,...samples), high=Math.max(1,...samples);
      if(samples.length)html+=`<p class="muted">实际 64 维截面探针值（纵轴 ${low.toFixed(2)}～${high.toFixed(2)}）</p><svg viewBox="0 0 320 55" width="100%" height="55" role="img" aria-label="截面探针特征向量"><polyline fill="none" stroke="#3b8f83" stroke-width="1.5" points="${samples.map((v,i)=>`${i*320/Math.max(1,samples.length-1)},${50-(v-low)/(high-low)*45}`).join(' ')}"/></svg>`;
      if(!state.holeMode)html+='<p class="muted">门控权重描述模态融合，不代表因果解释。</p>';
    }
    if (diagnostic.hole_input_evidence) {
      const measurements = Object.entries(diagnostic.hole_input_evidence).map(([key,value]) =>
        `<div><dt>${escapeHtml(inputEvidenceLabels[key] || key)}</dt><dd>${value === null ? '未测量' : value.toFixed(3)}</dd></div>`);
      html += `<details class="hole-dimensions"><summary>融合层的孔几何输入</summary><dl class="hole-parameters">${measurements.join('')}</dl></details>`;
    }
  }
  if(state.stage==='encoding'){
    if (state.holeMode) {
      const coaxial = data.diagnostics?.geometric_edges?.length ? ' 橙色虚拟边标示共轴候选。' : '';
      html += `<p>紫色连线标示同一孔实例内部的物理共边。${coaxial}</p>`;
    }
    if(!state.holeMode){
      const dfsIndex = data.diagnostics?.dfs_order?.indexOf(id) ?? -1;
      html += `<p>DFS 序号 ${dfsIndex < 0 ? '未知' : dfsIndex}。图连线按实际物理边和几何关系分色。</p>`;
      html+='<div class="similarity-buttons">';
      for(const [key,label] of [['face_tokens','面 Token'],['gat_tokens','GAT 编码'],['face_context','全局上下文']])html+=`<button data-similarity="${key}" ${key===state.similarity?'class="selected"':''}>${label}</button>`;
      html+='</div><p class="muted">颜色为与选中面的余弦相似度，不是阶段分类准确率。</p>';
      if(data.diagnostics?.similarity_omitted)html+='<p class="error-note">大零件已省略全量相似度矩阵。</p>';
    }
    const relations = data.diagnostics?.hole_relation_inputs;
    if (relations) {
      const coaxial = relations.fields.indexOf('coaxial');
      const targets = relations.edge_index[1].filter((target,row) =>
        relations.edge_index[0][row] === id && relations.values[row][coaxial + relations.fields.length] &&
        relations.values[row][coaxial]);
      if (targets.length) html += `<p>融合层共轴证据面 ${targets.map(target=>`#${target}`).join('、')}</p>`;
    }
  }
  if(state.stage==='errors'){
    if(state.holeMode){
      html += instance ? holeEvidence(instance.evidence) : '<p class="muted">此面未归入已识别的孔实例。</p>';
    }
    else if(data.errors)html+=`<div class="metric-strip"><div><b>${(data.errors.pq*100).toFixed(1)}%</b>PQ</div><div><b>${(data.errors.f1_50*100).toFixed(1)}%</b>F1@0.5</div><div><b>${(data.errors.f1_exact*100).toFixed(1)}%</b>精确集合 F1</div></div><p>合并 ${data.errors.merge_pred_indices.length} / 拆分 ${data.errors.split_gt_indices.length}。切换真值与预测保留相机。</p>`;
    else html+='<p class="error-note">请提供完整且经确认的实例真值 JSON。部分标注可以查看，但不计算完整准确率。</p>';
  }
  $('details').innerHTML=html;
}
function renderAnnotationProgress(){
  const confirmed=state.labels.filter(x=>x!==null).length;
  $('annotation-progress').textContent=`已确认 ${confirmed} / ${state.labels.length} 面 · 歧义 ${state.ignored.size} · 待确认 ${state.labels.length-confirmed-state.ignored.size}`;
}
function annotate(action){
  if(!state.data||!state.selected.size){$('status').textContent='请先选择需要标注的面。';return;}
  const category=Number($('annotation-class').value),instanceId=Number($('annotation-id').value);
  if(action==='instance'&&(!Number.isSafeInteger(instanceId)||instanceId<0)){ $('status').textContent='实例 ID 必须是非负整数。';return; }
  if(action==='instance'&&state.members.some((id,i)=>id===instanceId&&!state.selected.has(i)&&state.labels[i]!==category)){ $('status').textContent='该实例 ID 已用于其他类别，请更换实例 ID。';return; }
  state.selected.forEach(id=>{
    state.ignored.delete(id);state.members[id]=null;
    state.labels[id]=action==='instance'?category:action==='stock'?24:null;
    if(action==='instance')state.members[id]=instanceId;
    if(action==='ignored')state.ignored.add(id);
  });
  if(action==='instance')$('annotation-id').value=Math.max(instanceId,...state.members.filter(i=>i!==null))+1;
  $('result-source').value='annotation';refreshSelection();
  $('status').textContent='已更新人工草稿；导出 JSON 保存标注。';
}
function download(data,name,type='application/json'){
  const url=URL.createObjectURL(new Blob([typeof data==='string'?data:JSON.stringify(data,null,2)],{type}));
  const link=document.createElement('a');link.href=url;link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function annotationDocument(){
  const unlabeled=state.labels.flatMap((label,id)=>label===null&&!state.ignored.has(id)?[id]:[]);
  return {schema_version:'brep-instance-annotation-v1',part:state.data.part,part_sha256:state.data.part_sha256,
    num_faces:state.data.num_faces,semantic_labels:state.labels,instances:draftInstances().map(({instance_id,class_id,face_ids})=>({instance_id,class_id,face_ids})),
    ignored_face_ids:[...state.ignored].sort((a,b)=>a-b),unlabeled_face_ids:unlabeled,
    annotation_complete:unlabeled.length===0&&state.ignored.size===0};
}
function exportAnnotation(){
  if(state.data)download(annotationDocument(),state.data.part.replace(/\.(step|stp)$/i,'')+'.annotation.json');
}
function formatTimings(timings) {
  const labels = {preprocessing_ms:'解析与感知',graph_ms:'拓扑构建',model_decode_ms:'识别',presentation_ms:'视图准备'};
  return Object.entries(timings || {}).map(([key,value]) => `${escapeHtml(labels[key] || key)} ${(value/1000).toFixed(2)}s`).join(' · ');
}
function acceptResult(data){
  state.data=data;state.selected.clear();state.activeFace=null;state.labels=Array(data.num_faces).fill(null);state.members=Array(data.num_faces).fill(null);state.ignored=new Set();
  configureAssembly(data);
  if(data.ground_truth){
    state.labels=data.ground_truth.semantic_labels.map(v=>v===null||v<0?null:v);
    data.ground_truth.instances.forEach((instance,index)=>instance.face_ids.forEach(id=>state.members[id]=instance.instance_id??index));
    state.ignored=new Set(data.ground_truth.ignored_face_ids||[]);
  }
  $('truth-control').hidden=state.holeMode;$('result-source').querySelector('[value="truth"]').disabled=!data.ground_truth;
  $('save-annotation').hidden=!data.annotation_queue;
  $('result-source').value='prediction';$('annotation-id').value=Math.max(-1,...state.members.filter(x=>x!==null))+1;
  $('empty-view').hidden=true;
  const timings=formatTimings(data.timings);
  const description=state.unifiedMode
    ? `查询实例 · ${data.capabilities?.geometry_fusion?'已加载几何融合权重':'查询权重兼容模式'} · ${data.capabilities?.trained_subtype_ids?.length?'含孔子类监督':'孔子类待监督'}`
    : state.holeMode?'加工方法建议 · 孔特征小类'
    : data.instance_method==='semantic_connected_components'?'实例为语义连通分量基线。':`实例模型：${escapeHtml(data.model_variant)}`;
  const domain = data.capabilities?.training_source === 'parametric_box_and_cutters' ? ' · 参数化孔样本权重' : '';
  $('summary').innerHTML=`<div class="summary-name">${escapeHtml(data.part)}</div><div class="summary-stats"><div><b>${data.num_faces}</b><span>面片</span></div><div><b>${data.instances.length}</b><span>${state.holeMode?'识别孔数':'实例 / 候选'}</span></div><div><b>${(data.elapsed_ms/1000).toFixed(2)}</b><span>分析秒数</span></div></div><div class="summary-foot">${escapeHtml(data.ckpt)}<br>${description}${domain}<br>${timings}</div>`;
  buildGeometry();refreshSelection();
  $('status').textContent=`已完成 ${data.part}。点击一个面查看阶段诊断。`;
}
async function upload(file){
  if(!file||!file.name.toLowerCase().match(/\.(step|stp)$/)){$('status').textContent='请选择 STEP 文件。';return;}
  state.lastFile=file;state.queueId=null;setBusy(true);$('status').textContent=`正在分析 ${file.name}，较大零件需要更长时间…`;
  try{
    const body=new FormData();body.append('file',file);
    if(!state.holeMode && $('truth-file').files[0])body.append('ground_truth',$('truth-file').files[0]);
    const response=await fetch('/api/infer',{method:'POST',body});
    const data=await response.json();if(!response.ok||data.error)throw new Error(data.error||response.statusText);
    acceptResult(data);
  }catch(error){$('status').textContent='分析失败：'+error.message;}finally{setBusy(false);}
}
function setBusy(value){['drop','open-queue','save-annotation','file','truth-file','annotation-queue'].forEach(id=>$(id).disabled=value);}
async function loadQueue(importTruth=false){
  const id=importTruth?state.queueId:$('annotation-queue').value;
  if(!id)return;
  state.lastFile=null;state.queueId=id;setBusy(true);$('status').textContent='正在读取实际零件并生成阶段诊断…';
  try{
    const request={id};
    if(importTruth&&$('truth-file').files[0])request.ground_truth=JSON.parse(await $('truth-file').files[0].text());
    else $('truth-file').value='';
    const response=await fetch('/api/annotation-queue/infer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(request)});
    const data=await response.json();if(!response.ok)throw Error(data.error||response.statusText);
    acceptResult(data);
    $('status').textContent=`已打开 ${data.annotation_queue.source}/${data.part} · ${data.annotation_queue.split==='dev'?'开发诊断候选':'锁定验收候选'}。请人工确认面归属。`;
  }catch(error){$('status').textContent='队列读取失败：'+error.message;}finally{setBusy(false);}
}
async function refreshQueue(){
  try{
    const response=await fetch('/api/annotation-queue');if(!response.ok)return;
    const data=await response.json();$('queue-panel').hidden=!data.candidates.length;
    const selected=$('annotation-queue').value;
    $('annotation-queue').innerHTML=data.candidates.map(item=>`<option value="${escapeHtml(item.id)}">${item.saved?'[已有草稿] ':''}${item.split==='dev'?'开发':'验收'} · ${escapeHtml(item.source)}/${escapeHtml(item.filename)} · ${item.num_faces} 面</option>`).join('');
    if(selected)$('annotation-queue').value=selected;
  }catch(error){console.warn('标注队列暂不可用',error);}
}
async function saveQueueAnnotation(){
  if(!state.data?.annotation_queue)return;
  setBusy(true);
  try{
    const response=await fetch('/api/annotation-queue/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:state.data.annotation_queue.id,ground_truth:annotationDocument()})});
    const result=await response.json();if(!response.ok)throw Error(result.error||response.statusText);
    $('status').textContent=`已保存 ${result.filename}；${result.complete?'所有面已标注，仍需人工复核确认':'当前为部分草稿，继续补齐未确认面'}。`;
    await refreshQueue();
  }catch(error){$('status').textContent='保存失败：'+error.message;}finally{setBusy(false);}
}

$('drop').onclick=()=>$('file').click();$('file').onchange=()=>upload($('file').files[0]);
$('truth-file').onchange=()=>{if(state.lastFile)upload(state.lastFile);else if(state.queueId)loadQueue(true);};
$('open-queue').onclick=()=>loadQueue();$('save-annotation').onclick=saveQueueAnnotation;
['dragenter','dragover'].forEach(type=>$('drop').addEventListener(type,e=>{e.preventDefault();$('drop').classList.add('hover');}));
['dragleave','drop'].forEach(type=>$('drop').addEventListener(type,e=>{e.preventDefault();$('drop').classList.remove('hover');}));
$('drop').addEventListener('drop',e=>{if(!$('drop').disabled)upload(e.dataTransfer.files[0]);});
$('stages').onclick=e=>{const button=e.target.closest('[data-stage]');if(!button)return;state.stage=button.dataset.stage;document.querySelectorAll('[data-stage]').forEach(b=>b.classList.toggle('active',b===button));if(state.data){refreshScene();renderDetails();}};
['color-mode','result-source','transparent-stock','isolate','clipping'].forEach(id=>$(id).onchange=()=>{$('clip-position').disabled=!$('clipping').checked;if(state.data)refreshSelection();});
$('clip-position').oninput=()=>refreshScene();$('reset-camera').onclick=()=>{fitCamera();refreshScene();};
$('solid-filter').onchange=()=>{
  const solid = state.solidById.get($('solid-filter').value);
  if (solid?.kind === 'fastener') $('hide-fasteners').checked = false;
  refreshAssemblyFilter();
};
$('hide-fasteners').onchange=()=>{
  const solid = state.solidById.get($('solid-filter').value);
  if ($('hide-fasteners').checked && solid?.kind === 'fastener') $('solid-filter').value = '';
  refreshAssemblyFilter();
};
$('locate-external-threads').onclick=()=>{
  const solid = state.solidById.get($('solid-filter').value);
  const faces = solid?.external_threads?.flatMap(profile=>profile.face_ids).filter(faceAllowed) || [];
  if (!faces.length) return;
  state.selected = new Set(faces);
  state.activeFace = faces[0];
  if (state.stage !== 'prediction') document.querySelector('[data-stage="prediction"]').click();
  refreshSelection();
};
$('face-search').oninput=()=>{if(state.data)renderLists();};
$('face-list').onclick=e=>{const button=e.target.closest('[data-face]');if(button)selectFace(Number(button.dataset.face),e.shiftKey);};
$('instance-list').onclick=e=>{const button=e.target.closest('[data-instance]');if(!button)return;const instance=currentInstances()[Number(button.dataset.instance)];const faces=instance.face_ids.filter(faceAllowed);state.selected=new Set(faces);state.activeFace=faces[0]??null;refreshSelection();};
$('details').onclick=e=>{const button=e.target.closest('[data-similarity]');if(button){state.similarity=button.dataset.similarity;refreshScene();renderDetails();}};
$('assign-instance').onclick=()=>annotate('instance');$('mark-stock').onclick=()=>annotate('stock');$('mark-ignored').onclick=()=>annotate('ignored');$('clear-annotation').onclick=()=>annotate('clear');$('export-annotation').onclick=exportAnnotation;
$('download-result').onclick=()=>{if(state.data)download(state.data,state.data.part+'.result.json');};
$('screenshot').onclick=()=>{if(!renderer||!state.data)return;renderer.render(scene,camera);const link=document.createElement('a');link.href=renderer.domElement.toDataURL('image/png');link.download=state.data.part+'.'+state.stage+'.png';link.click();};
function enableHoleMode() {
  state.holeMode = true;
  document.body.classList.add('hole-mode');
  document.title = 'B-Rep 孔特征识别工作台';
  $('workspace-title').textContent = '孔特征识别工作台';
  $('empty-title').textContent = '查看孔特征与加工方法';
  $('instance-title').textContent = '按建议加工方法分组';
  $('background-label').textContent = '非孔面透明';
  $('encoding-stage-label').textContent = '孔拓扑';
  $('evidence-stage-label').textContent = '判定依据';
  $('general-state').hidden = true;
  $('hole-scope').hidden = false;
  $('upload-gt').hidden = true;
  $('annotation-panel').hidden = true;
  $('transparent-stock').checked = true;
  const colorOptions = $('color-mode');
  colorOptions.querySelector('[value="semantic"]').textContent = '孔特征小类';
  colorOptions.querySelector('[value="method"]').hidden = false;
  colorOptions.value = 'method';
}
$('drop').disabled = true;
$('file').disabled = true;
fetch('/api/model').then(r=>{if(!r.ok)throw Error(r.statusText);return r.json();}).then(model=>{
  state.taxonomy=model.taxonomy;$('model-tag').textContent=`${model.ckpt} · ${model.model_variant} · ${model.device}`;
  state.unifiedMode = model.model_variant === 'unified';
  if (state.unifiedMode) {
    $('workspace-title').textContent = '统一加工特征识别工作台';
    $('evidence-stage-label').textContent = '证据与误差';
  }
  if (model.model_variant === 'hole') {
    state.methods = model.methods;
    enableHoleMode();
  } else {
    $('annotation-class').innerHTML=model.taxonomy.filter(c=>c.class_id!==24).map(c=>`<option value="${c.class_id}">${escapeHtml(c.cn)}</option>`).join('');
    $('instance-capability').textContent=model.model_variant==='semantic'?'当前：语义分类＋连通分量基线':'当前：已加载 '+model.model_variant+' 实例权重';
    refreshQueue();
  }
  $('drop').disabled = false;
  $('file').disabled = false;
}).catch(error=>{$('model-tag').textContent='引擎连接失败：'+error.message;});
init3D();
