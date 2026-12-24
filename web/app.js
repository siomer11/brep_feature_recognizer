/* Local diagnostic workbench. Geometry and every overlay share parser face IDs. */
'use strict';
const $ = id => document.getElementById(id);
const stageNames = {geometry:'几何解析',local:'局部感知',encoding:'拓扑编码',prediction:'识别结果',errors:'误差诊断'};
const state = {data:null,taxonomy:[],methods:[],holeMode:false,unifiedMode:false,stage:'prediction',selected:new Set(),activeFace:null,lastFile:null,queueId:null,labels:[],members:[],ignored:new Set(),similarity:'face_context',solids:[],solidByFace:new Map(),solidById:new Map()};
const queue = {candidates:[],busy:false,previewDefault:false};
const candidateDisplay = {layer:'query',byFace:new Map(),selectedIndex:null,active:false,transparent:false,
  sharedTransparent:true,baseTransparent:false,group:null};
const candidateFamilies = {
  hole:['孔','#2563eb'],slot:['槽','#009f89'],pocket:['型腔','#e9831b'],
  step:['台阶','#8b51e6'],chamfer:['倒角','#dc3f72'],round:['圆角','#55a12b']
};
const review = {schema:null,subtypes:[],threads:[],exterior:null,provisional:new Map(),reviewedProvisional:new Set(),confirmed:false,dirty:false,started:false,active:false,resumeFace:null,recognitionView:null,saveError:''};
const faceGeometryRequests=new WeakMap();
const provisionalSourceNames = {relaxed_section_candidate:'孔候选放宽核对',analytic_round_bore:'圆壁与轴向空腔推断',
  exterior_stock_guess:'依据外表记录试填基面',background_placeholder:'基面占位，待逐面分类',
  invalid_topology_placeholder:'拓扑异常，基面占位',visual_mesh_review:'三维及双向剖切复核'};
const provisionalColors = {visual_mesh_review:'#18846f',background_placeholder:'#c58429',
  invalid_topology_placeholder:'#a84c42',relaxed_section_candidate:'#695baa',
  analytic_round_bore:'#4278a3',exterior_stock_guess:'#68898d'};
const provisionalPriority = ['invalid_topology_placeholder','background_placeholder','exterior_stock_guess',
  'relaxed_section_candidate','analytic_round_bore','visual_mesh_review'];
function setProvisionalSources(sources){
  review.provisional=new Map(Object.entries(sources||{}).flatMap(([source,ids])=>ids.map(id=>[id,source])));
}
function showingProvisionalSources(){
  return state.stage==='prediction'&&currentSource()!=='prediction'&&$('color-mode').value==='provisional';
}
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
  if (state.holeMode && state.stage === 'encoding') return '孔拓扑';
  if (state.holeMode && state.stage === 'errors') return '判定依据';
  return stageNames[state.stage];
}
function setStage(stage){
  state.stage=stage;
  for(const button of $('stages').querySelectorAll('[data-stage]')){
    const active=button.dataset.stage===stage;
    button.classList.toggle('active',active);
    button.setAttribute('aria-pressed',String(active));
  }
}
function currentSource(){return $('result-source').value;}
function geometryView(){return candidateDisplay.shared || state.data?.diagnostics?.hole_geometry_view;}
function graphCandidates(data){
  if(!data.semantic_graph || !Array.isArray(data.feature_candidates))return null;
  const graph=data.semantic_graph, raw=data.diagnostics?.hole_geometry_view;
  const candidates=graph.features.filter(f=>['geometry','candidate'].includes(f.source)).map(f=>{
    const hole=f.source==='geometry';
    const original=hole?raw?.candidates.find(c=>'geometry:'+c.candidate_id===f.id):null;
    return {...original,...f,candidate_id:f.id,subtype_label:f.label,subtype_id:f.category_id,
      method_cn:f.operation?.method_cn,query_overlaps:hole?data.instances.flatMap(inst=>{
        const shared=inst.face_ids.filter(id=>f.face_ids.includes(id)).length;
        return shared?[{instance_id:inst.instance_id,class_id:inst.class_id,intersection_faces:shared,
          iou:shared/(inst.face_ids.length+f.face_ids.length-shared)}]:[];
      }):f.evidence.final};
  });
  return {candidates, suggested:graph.active_source==='geometry'};
}
function acceptsFamily(instance){
  return !candidateDisplay.shared||!$('candidate-family').value||instance.kind===$('candidate-family').value;
}
function canSwitchLayers(){
  return Boolean((state.unifiedMode||state.plateMode) && geometryView() && !review.active && !state.data.annotation_preview &&
    state.stage==='prediction' && currentSource()==='prediction');
}
function displayingCandidates(){return canSwitchLayers() && candidateDisplay.layer==='geometry';}
function highlightCandidateSet(){
  if(!candidateDisplay.shared||!displayingCandidates())return;
  const faces=new Set(),families=new Map(),entries=listedInstances(),targets=new Set();
  for(const {instance} of entries){
    if(state.plateMode)for(const match of instance.evidence.final)targets.add(match.instance_id);
    if(!families.has(instance.kind))families.set(instance.kind,{count:0,faces:new Set()});
    const group=families.get(instance.kind);
    group.count++;
    for(const id of instance.face_ids){
      if(faceAllowed(id)){faces.add(id);group.faces.add(id);}
    }
  }
  cadChat.currentFocus.clear();
  candidateDisplay.group={faces,families,count:entries.length,targets};
  candidateDisplay.selectedIndex=null;
  state.selected=faces;
  state.activeFace=null;
}
function restoreCandidateSet(){
  highlightCandidateSet();
  refreshSelection();
}
function candidateLabel(candidate){return candidate?.subtype_label || '孔型未确认';}
function candidateNumber(candidate){
  if(!candidateDisplay.shared)return '#'+candidate.candidate_id;
  return String(candidate.candidate_id).replace(/^candidate:plate:/,'片段 #').replace(/^candidate:profile:/,'提议 #')
    .replace(/^geometry:/,'几何 #').replace(/^candidate:/,'候选 #');
}
function candidateColor(candidate,index){
  return $('color-mode').value==='instance' ? colorFor(index + 1)
    : candidateDisplay.group && candidateFamilies[candidate.kind] ? candidateFamilies[candidate.kind][1]
    : Number.isInteger(candidate.subtype_id) ? colorFor(candidate.subtype_id + 1) : '#865b79';
}
function candidateForFace(id){
  const entries=candidateDisplay.byFace.get(id)?.filter(item=>acceptsFamily(item.inst));
  return entries?.find(entry=>entry.index===candidateDisplay.selectedIndex) || entries?.[0];
}
function updateRecognitionLayer(){
  const show=canSwitchLayers(), geometry=displayingCandidates(), view=geometryView();
  if(state.contacts&&(!show||geometry||state.activeFace!==null||state.contacts.faces!==state.selected)){
    if(state.contacts.faces===state.selected&&state.activeFace===null)state.selected=new Set();
    state.contacts=null;
  }
  if(candidateDisplay.group&&(!geometry||state.selected!==candidateDisplay.group.faces)){
    if(state.selected===candidateDisplay.group.faces)state.selected=new Set();
    candidateDisplay.group=null;
  }
  if(geometry&&!candidateDisplay.active&&candidateDisplay.shared&&candidateDisplay.selectedIndex===null&&!state.selected.size){
    highlightCandidateSet();
  }
  $('candidate-family').hidden=!(geometry&&candidateDisplay.shared);
  $('highlight-candidates').hidden=$('candidate-family').hidden;
  $('highlight-candidates').disabled=Boolean(candidateDisplay.group)||!geometry||!listedInstances().length;
  $('recognition-layers').hidden=!show;
  if (show) {
    $('query-layer').textContent=`原始查询 · ${state.data.instances.length}`;
    $('geometry-layer').textContent=`孔几何候选 · ${view.candidates.length}`;
    $('query-layer').setAttribute('aria-pressed',String(!geometry));
    $('geometry-layer').setAttribute('aria-pressed',String(geometry));
    const notes={
      unresolved_round_hole_masks:'查询孔掩码与几何孔道缺少一一对应，实例归属待核验。',
      no_query_instances:'本次查询未检出加工实例，几何测量提供了孔候选。'
    };
    const alignment = view.alignment;
    const coverage = alignment && alignment.matched_count < alignment.candidate_count
      ? `同实体孔候选一一对应 ${alignment.matched_count}/${alignment.candidate_count} 组，其余候选待复核。` : '';
    $('layer-note').textContent=notes[view.reason] || coverage ||
      (geometry?'按 STEP 孔壁和开口测量分组。':'按模型查询的通用类别与面掩码显示。');
    $('layer-note').toggleAttribute('data-conflict',Boolean(notes[view.reason] || coverage));
  }
  if (geometry!==candidateDisplay.active) {
    const transparent=$('transparent-stock');
    if (geometry){
      candidateDisplay.baseTransparent=transparent.checked;
      candidateDisplay.layerTransparency=candidateDisplay.shared?'sharedTransparent':'transparent';
      transparent.checked=candidateDisplay[candidateDisplay.layerTransparency];
    }else{
      candidateDisplay[candidateDisplay.layerTransparency]=transparent.checked;
      transparent.checked=candidateDisplay.baseTransparent;
    }
    candidateDisplay.active=geometry;
  }
  if(!state.unifiedMode&&!state.plateMode)return;
  const modes=$('color-mode');
  modes.querySelector('[value="semantic"]').textContent=geometry?'候选孔型':'语义类别';
  modes.querySelector('[value="instance"]').textContent=geometry?'独立候选':'独立实例';
  $('background-label').textContent=geometry?'透视孔道':'透明基体';
  // Dedicated hole metrology starts opaque. Multi-family inspection starts
  // with transparent stock so internal candidates are visible as a group.
  const transparency=$('transparent-stock').closest('label');
  const parent=geometry?$('recognition-layers'):$('render-controls');
  if(transparency.parentNode!==parent){
    parent.insertBefore(transparency,geometry?$('layer-note'):$('isolate').closest('label'));
  }
  $('instance-title').textContent=geometry?'孔几何候选':show?'原始查询实例':'加工特征';
  if(show&&candidateDisplay.shared){
    $('query-layer').textContent='最终识别 · '+state.data.instances.length;
    $('geometry-layer').textContent='加工候选 · '+view.candidates.length;
    $('instance-title').textContent=geometry?'加工候选':'最终识别';
    $('background-label').textContent=geometry?'透视候选':'透明基体';
    modes.querySelector('[value="semantic"]').textContent=geometry?'候选类别':'语义类别';
    $('layer-note').textContent=geometry?'候选可重叠。点选面查看全部关联候选。':'显示网络复判结果，候选不计入实例数。';
    if(state.plateMode){
      $('layer-note').textContent=geometry?'几何片段按独立底面和通壁分组，类别来自网络复判。':'网络决定片段续接和类别。点击面查看关联证据。';
    } else if(state.data.profile_route){
      const skipped=state.data.profile_route.scopes.filter(row=>row.status!=='reviewed').length;
      const count=state.data.instances.filter(inst=>inst.profile_review?.needs_review).length;
      $('layer-note').textContent=geometry?'几何候选和面关联提议可重叠。点击面查看归属变化。'
        : (skipped?skipped+' 个大实体沿用综合候选。':'轮廓与面关联复判。')+(count?count+' 个实例待复核。':'点击实例查看网络证据。');
    }
    if(geometry&&candidateDisplay.group){
      const {count,faces,targets}=candidateDisplay.group;
      const family=candidateFamilies[$('candidate-family').value]?.[0]||'';
      $('layer-note').textContent=count?'已高亮 '+count+' 个'+family+'候选 · '+faces.size+' 张面':'当前筛选没有候选';
      if(targets.size)$('layer-note').textContent+=' · '+targets.size+' 个实例';
      modes.querySelector('[value="semantic"]').textContent='候选大类';
    }
  }
  if(show){
    $('summary-count').textContent=geometry?(candidateDisplay.shared?listedInstances().length:view.candidates.length):state.data.instances.length;
    $('summary-count-label').textContent=geometry?(candidateDisplay.shared?'加工候选':'几何候选'):state.plateMode?'识别实例':'查询实例';
  }else if($('summary-count')){
    $('summary-count').textContent=currentInstances().length;
    $('summary-count-label').textContent=currentSource()==='annotation'?'草稿实例':currentSource()==='truth'?'参考实例':'查询实例';
  }
  const solidCounts=new Map();
  for(const item of currentInstances()){
    if(geometry&&!acceptsFamily(item))continue;
    const solids=item.solid_id!=null?[item.solid_id]:new Set(item.face_ids.map(id=>state.solidByFace.get(id)?.solid_id));
    for(const id of solids)solidCounts.set(id,(solidCounts.get(id)||0)+1);
  }
  for(const option of $('solid-filter').options){
    const solid=state.solidById.get(option.value);
    if(!solid)continue;
    const count=solidCounts.get(solid.solid_id)||0;
    option.textContent=`${solidName(solid)} · ${count} 个${geometry?'候选':'实例'}${solid.external_threads?.some(item=>item.evidence==='modeled_external_thread')?' · 含建模外螺纹':''}`;
  }
}
function draftInstances(){
  const groups=new Map();
  state.members.forEach((instanceId,faceId)=>{if(instanceId!==null&&state.labels[faceId]!==null&&state.labels[faceId]!==24){if(!groups.has(instanceId))groups.set(instanceId,{instance_id:instanceId,class_id:state.labels[faceId],face_ids:[],color:colorFor(instanceId)});groups.get(instanceId).face_ids.push(faceId);}});
  return [...groups.values()].sort((a,b)=>a.instance_id-b.instance_id);
}
function currentInstances(){
  if(!state.data)return [];
  if(displayingCandidates())return geometryView().candidates;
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
  state.solids = state.holeMode || state.unifiedMode || state.plateMode ? (data.solids || []) : [];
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
    .filter(({instance})=>(!displayingCandidates()||acceptsFamily(instance))&&instance.face_ids.some(faceAllowed));
}
function refreshAssemblyFilter() {
  if (!state.data) return;
  if(candidateDisplay.group)highlightCandidateSet();
  else {
    state.selected = new Set([...state.selected].filter(faceAllowed));
    if (!state.selected.has(state.activeFace)) state.activeFace = state.selected.values().next().value ?? null;
  }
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
    const resize=()=>{const w=$('viewport').clientWidth,h=$('viewport').clientHeight;if(!w||!h)return;camera.aspect=w/h;camera.updateProjectionMatrix();renderer.setSize(w,h);};
    new ResizeObserver(resize).observe($('viewport'));resize();
    let down=null;
    renderer.domElement.addEventListener('pointerdown',e=>{down=[e.clientX,e.clientY];});
    renderer.domElement.addEventListener('click',e=>{
      if(down&&Math.hypot(e.clientX-down[0],e.clientY-down[1])>5)return;
      const rect=renderer.domElement.getBoundingClientRect();
      raycaster.setFromCamera(new THREE.Vector2((e.clientX-rect.left)/rect.width*2-1,-(e.clientY-rect.top)/rect.height*2+1),camera);
      const hits=raycaster.intersectObjects(faceMeshes.filter(m=>m.visible),false);
      const inClip=hits.filter(h=>!$('clipping').checked||h.point.z>=Number($('clip-position').value)*extent*.6);
      const hit=(displayingCandidates()&&$('transparent-stock').checked&&inClip.find(h=>candidateForFace(h.object.userData.faceId)))||inClip[0];
      if(hit)selectFace(hit.object.userData.faceId,e.shiftKey);
    });
    (function animate(){requestAnimationFrame(animate);controls.update();renderer.render(scene,camera);})();
  }catch(error){$('dependency-error').hidden=false;$('dependency-error').textContent='无法创建三维视图：'+error.message;}
}
function disposeGroup(group){if(!group)return;while(group.children.length){const obj=group.children[0];group.remove(obj);obj.traverse(child=>{child.geometry?.dispose();if(child.material){(Array.isArray(child.material)?child.material:[child.material]).forEach(m=>m.dispose());}});}}
function createFaceMesh(mesh){
  if(!mesh?.vertices?.length)return null;
  const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.Float32BufferAttribute(mesh.vertices.flat(),3));geometry.setIndex(mesh.triangles.flat());geometry.computeVertexNormals();
  const material=new THREE.MeshPhongMaterial({color:mesh.color||'#b5c4cc',side:THREE.DoubleSide,shininess:28});
  const object=new THREE.Mesh(geometry,material);object.userData.faceId=mesh.face_id;
  return object;
}
function buildGeometry(){
  if(!meshGroup)return;
  disposeGroup(meshGroup);disposeGroup(overlayGroup);faceMeshes=[];
  for(const mesh of state.data.mesh||[]){
    const object=createFaceMesh(mesh);
    if(object){meshGroup.add(object);faceMeshes.push(object);}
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
  if(candidateDisplay.shared&&!box.isEmpty()){
    // Fit the projected outline, including the near side of a thick part.
    // A fixed distance relative to the longest edge wastes most of a wide
    // viewport when the part is a thin plate.
    const viewport=$('viewport');
    const aspect=viewport.clientWidth/viewport.clientHeight;
    if(Number.isFinite(aspect)&&aspect>0)camera.aspect=aspect;
    const direction=camera.position.clone().normalize();
    if(state.plateMode){
      const axis=state.data.plate_inspection?.axis;
      if(axis)direction.fromArray(axis);
      else direction.set(0,0,1);
      direction.add(new THREE.Vector3(.26,.32,0)).normalize();
    }
    const right=new THREE.Vector3().crossVectors(camera.up,direction).normalize();
    const up=new THREE.Vector3().crossVectors(direction,right);
    const halfY=Math.tan(camera.fov*Math.PI/360)*.83,halfX=halfY*camera.aspect;
    const point=new THREE.Vector3(),origin=new THREE.Vector3(...center);
    let distance=extent*.35;
    for(const mesh of allowed.length?allowed:faceMeshes){
      const attr=mesh.geometry.attributes.position;
      for(let i=0;i<attr.count;i++){
        point.fromBufferAttribute(attr,i).sub(origin);
        distance=Math.max(distance,point.dot(direction)+Math.max(
          Math.abs(point.dot(right))/halfX,Math.abs(point.dot(up))/halfY));
      }
    }
    camera.position.copy(direction).multiplyScalar(distance);
  }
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
const ruleComparisonColors = {both:['#2b9e87','查询和几何均覆盖'], query:['#bc633a','仅查询判为孔'],
  rule:['#466fba','仅几何覆盖'], neither:['#788391','其他面']};
function ruleFaceComparison(){
  const data=state.data;
  if(!state.unifiedMode||state.stage!=='errors'||currentSource()!=='prediction'||data.errors||!data.diagnostics?.rule_geometry_summary)return null;
  const parents=new Set((data.hole_crosswalk||[]).filter(row=>['many_to_many','no_compatible_subtype'].includes(row.status)).flatMap(row=>row.general_class_ids));
  const query=new Set(data.instances.filter(item=>parents.has(item.class_id)).flatMap(item=>item.face_ids));
  const view=geometryView();
  const rule=new Set(view ? view.candidates.flatMap(candidate=>candidate.face_ids)
    : data.diagnostics.faces.filter(face=>face.hole_rule_observation).map(face=>face.face_id));
  return id=>query.has(id) ? (rule.has(id)?'both':'query') : (rule.has(id)?'rule':'neither');
}
async function requestSelectedFaceGeometry(){
  const data=state.data, faceId=state.activeFace;
  if(faceId===null||!data?.annotation_queue||!data.diagnostics?.lazy_face_geometry||
     !['geometry','local'].includes(state.stage)||data.diagnostics.faces.some(face=>face.face_id===faceId))return;
  let requests=faceGeometryRequests.get(data);
  if(!requests){requests=new Map();faceGeometryRequests.set(data,requests);}
  if(requests.has(faceId))return;
  requests.set(faceId,{pending:true});
  const repaint=()=>{
    if(state.data===data&&state.activeFace===faceId&&['geometry','local'].includes(state.stage)){
      refreshScene();renderDetails();
    }
  };
  try{
    const response=await fetch('/api/annotation-queue/face-geometry',{
      method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({id:data.annotation_queue.id,face_id:faceId})
    });
    const result=await response.json();
    if(!response.ok||result.face?.face_id!==faceId)throw Error(result.error||'返回的面号与当前选择不符。');
    if(state.data!==data)return;
    data.diagnostics.faces.push(result.face);
    requests.delete(faceId);
  }catch(error){
    requests.set(faceId,{error:error.message});
  }
  repaint();
}
function refreshScene(){
  if(!state.data)return;
  requestSelectedFaceGeometry();
  const membership=getMembership(),errorSets=errorFaceSets();
  const compareFace=ruleFaceComparison();
  const showSources=showingProvisionalSources();
  const geometry=displayingCandidates();
  const similarity=state.data.diagnostics?.embedding_similarity?.[state.similarity]?.[state.activeFace];
  const showExternal = (state.holeMode || state.unifiedMode) && (state.stage === 'prediction' || state.stage === 'errors');
  const reviewing=review.active&&review.provisional.size>0&&state.selected.size>0&&reviewSelectionIds().length>0;
  const cadFocused=!review.active&&cadChat.currentFocus.size>0;
  for(const mesh of faceMeshes){
    const id=mesh.userData.faceId,label=currentLabel(id),entry=geometry?candidateForFace(id):membership.get(id),selected=state.selected.has(id);
    let color=label===null||label<0?'#c7d0d6':label===(state.data.background_class_id??24)?'#788391':colorFor(label);
    const colorMode = $('color-mode').value;
    if(colorMode==='instance'||colorMode==='method')color=entry?instanceColor(entry.inst,entry.index):'#788391';
    if(geometry)color=entry?candidateColor(entry.inst,entry.index):'#788391';
    if(state.stage==='geometry')color=colorFor(state.data.per_face[id].surface_type);
    if(state.stage==='local')color=selected?'#efaa4a':'#bdcbd2';
    if(state.stage==='encoding'&&Number.isFinite(similarity?.[id])){const t=Math.max(0,Math.min(1,(similarity[id]+1)/2));color=new THREE.Color().setHSL(.6*(1-t),.63,.55);}
    if(state.stage==='errors'&&state.data.errors){color='#a7c6b7';if(errorSets.falsePositive.has(id))color='#d75b55';if(errorSets.falseNegative.has(id))color='#e9aa46';if(errorSets.split.has(id))color='#935dc1';if(errorSets.merge.has(id))color='#327eb9';}
    const compared=compareFace?.(id);
    if(compared)color=ruleComparisonColors[compared][0];
    if(showSources)color=provisionalColors[review.provisional.get(id)]||'#93a2ac';
    const batch = (geometry && candidateDisplay.group) || state.contacts;
    if(state.contacts)color=selected?candidateFamilies[entry?.inst.family]?.[1]||'#0d927e':'#788391';
    const selectedExternal = !batch && showExternal && selected && externalThreadAt(id);
    if (selectedExternal) color = externalHighlight;
    const plainSelection=selected&&!batch&&!reviewing&&!selectedExternal&&state.stage==='prediction';
    mesh.material.color.set(reviewing&&selected?'#ffae38':plainSelection?'#0d927e':color);
    mesh.material.emissive.set(selected?(reviewing?'#663900':'#173d35'):'#000000');
    if(batch&&selected)mesh.material.emissive.copy(mesh.material.color).multiplyScalar(.22);
    const backgroundFace = geometry ? !entry : compared ? compared === 'neither' : label === (state.data.background_class_id??24) || label == null || label < 0;
    mesh.material.transparent=reviewing?!selected:state.contacts?!selected:($('transparent-stock').checked&&backgroundFace&&!selected);
    mesh.material.opacity=mesh.material.transparent?(reviewing?.10:.16):1;mesh.material.depthWrite=!mesh.material.transparent;
    mesh.material.clippingPlanes=$('clipping').checked?[new THREE.Plane(new THREE.Vector3(0,0,1),-Number($('clip-position').value)*extent*.6)]:[];
    mesh.visible=faceAllowed(id)&&(!$('isolate').checked||state.selected.size===0||selected);
    if(cadFocused){
      const cited=cadChat.currentFocus.has(id);
      mesh.material.transparent=!cited;
      mesh.material.opacity=cited?1:.20;
      mesh.material.depthWrite=cited;
      if(cited){
        mesh.visible=true;
        mesh.material.clippingPlanes=[];
        mesh.material.color.set(cadEvidenceColor);
        mesh.material.emissive.set('#673900');
      }
    }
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
  $('view-caption').hidden=state.stage==='prediction'&&currentSource()!=='truth';
  $('view-caption').textContent=stageName()+caption+(currentSource()==='truth'?' · 真值':currentSource()==='annotation'?' · 人工草稿':'');
  renderLegend(compareFace);
}
function renderLegend(compareFace){
  let items=[];
  if(state.stage==='geometry')items=[['#167b83','外环'],['#be4f97','内环'],...new Set(state.data.per_face.filter(f=>faceAllowed(f.face_id)).map(f=>f.surface_type))].map(item=>Array.isArray(item)?item:[colorFor(item),`曲面类型 ${item}`]);
  else if(state.stage==='local')items=[['#d75252','LRF X'],['#2d9c6a','LRF Y'],['#447ece','LRF Z'],
    ...(state.data.diagnostics?.fov_omitted ? Object.values(decisionProbeTypes) : [['#c68a29','FoV 命中'],['#66a9bd','FoV 未命中'],['#9b50b2','截面探针']])];
  else if(state.stage==='encoding'&&state.plateMode)items=[['#347f7c','物理共边']];
  else if(state.stage==='encoding')items=state.holeMode
    ? [['#347f7c','物理共边'],...(state.data.diagnostics?.geometric_edges?.length ? [['#c98d44','共轴候选']] : []),['#7257bf','同孔内共边']]
    : [['#347f7c','物理共边'],...(state.data.annotation_preview?[]:[['#c98d44','几何关系'],['#d74747','高特征相似度']])];
  else if(state.stage==='errors'&&state.data.errors)items=[['#d75b55','误检'],['#e9aa46','漏检'],['#935dc1','拆分'],['#327eb9','合并']];
  else if(compareFace)items=Object.values(ruleComparisonColors);
  else if(state.contacts){
    const kinds=new Set(state.contacts.rows.map(row=>row.family));
    items=[...kinds].map(k=>[candidateFamilies[k][1],candidateFamilies[k][0]]).concat([['#788391','组外面']]);
  }
  else if(displayingCandidates()){
    const entries=listedInstances(), byInstance=$('color-mode').value==='instance';
    const labels=new Map();
    for(const {instance,index} of entries){
      const name=byInstance?candidateNumber(instance):
        candidateDisplay.group?candidateFamilies[instance.kind]?.[0]||candidateLabel(instance):candidateLabel(instance);
      labels.set(name,[candidateColor(instance,index),name]);
    }
    items=[...labels.values()].slice(0,12).concat([['#788391','其余面']]);
  }
  else if(showingProvisionalSources())items=[...new Set(review.provisional.values())]
    .map(source=>[provisionalColors[source],provisionalSourceNames[source]]).concat([['#93a2ac','其他面']]);
  else if($('color-mode').value==='method'){
    const represented = new Map(listedInstances().map(({instance}) => [instance.method_id, instance]));
    items=[...represented.values()].map(instance => [methodColor(instance), instance.method_cn || '待定']).concat([['#788391','非孔面']]);
  }
  else if($('color-mode').value==='instance')items=listedInstances().slice(0,12).map(({instance,index})=>[instanceColor(instance,index),`实例 ${instance.instance_id??index}`]);
  else items=[...new Set(state.data.per_face.filter(f=>faceAllowed(f.face_id)).map(f=>currentLabel(f.face_id)))].filter(i=>i!==null&&i>=0).slice(0,12).map(i=>[i===(state.data.background_class_id??24)?'#788391':colorFor(i),className(i)]);
  if ((state.holeMode || state.unifiedMode) && (state.stage === 'prediction' || state.stage === 'errors') &&
      [...state.selected].some(externalThreadAt)) items.push([externalHighlight, '选中外牙面']);
  if(!review.active&&cadChat.currentFocus.size)items.push([cadEvidenceColor,'对话证据面']);
  $('legend').innerHTML=items.map(([color,label])=>`<span><i class="swatch" style="background:${color}"></i>${escapeHtml(label)}</span>`).join('');
}
function selectFace(id,multi=false){
  if(!faceAllowed(id))return;
  cadChat.currentFocus.clear();
  candidateDisplay.selectedIndex=null;
  candidateDisplay.group=null;
  state.contacts=null;
  if(!multi)state.selected.clear();
  if(multi&&state.selected.has(id))state.selected.delete(id);else state.selected.add(id);
  state.activeFace=state.selected.has(id)?id:state.selected.values().next().value??null;
  refreshSelection();
}
function refreshSelection(){
  updateRecognitionLayer();
  const colorMode=$('color-mode');
  let sourceOption=colorMode.querySelector('[value="provisional"]');
  if(!sourceOption){sourceOption=new Option('试标来源','provisional');colorMode.add(sourceOption);}
  sourceOption.hidden=!review.provisional.size||currentSource()==='prediction';
  if(sourceOption.hidden&&sourceOption.selected)colorMode.value='semantic';
  renderLists();refreshScene();renderDetails();renderAnnotationProgress();
}
const threadLabels = {
  modeled_internal_thread: '建模内螺纹',
  possible_internal_thread: '疑似内螺纹',
  possible_mating_thread: '疑似配合螺纹'
};
const clearanceLabel = '同轴间隙证据';
function renderInstanceRow(instance, index) {
  const active = displayingCandidates()&&candidateDisplay.selectedIndex!==null
    ? candidateDisplay.selectedIndex===index : instance.face_ids.filter(faceAllowed).every(id => state.selected.has(id));
  const flag=(instance.profile_review||instance.evidence?.profile_review)?.needs_review
    ? '<span class="thread-tag">待复核</span>':'';
  if(displayingCandidates()){
    return `<button class="instance-row ${active?'selected':''}" aria-pressed="${active}" data-instance="${index}" title="${escapeHtml(instance.candidate_id)}"><i class="swatch" style="background:${candidateColor(instance,index)}"></i><span class="instance-text">${escapeHtml(candidateNumber(instance))} · ${escapeHtml(candidateLabel(instance))}${flag}</span><small>${instance.face_ids.length} 面</small></button>`;
  }
  const color = instanceColor(instance, index);
  const name = instance.class_cn || className(instance.class_id);
  const label = state.holeMode ? `孔 #${instance.instance_id ?? index}` : `实例 ${instance.instance_id ?? index} · ${name}`;
  const threadLabel = state.holeMode ? threadLabels[instance.thread?.status] : null;
  const threadBadge = threadLabel && instance.thread.status !== 'modeled_internal_thread'
    ? `<span class="thread-tag">${threadLabel}</span>`
    : instance.fastener_relation?.status === 'coaxial_fastener_clearance'
      ? `<span class="thread-tag clearance-tag">${clearanceLabel}</span>` : '';
  return `<button class="instance-row ${active?'selected':''}" aria-pressed="${active}" data-instance="${index}"><i class="swatch" style="background:${escapeHtml(color)}"></i><span class="instance-text">${escapeHtml(label)}${flag}${threadBadge}</span><small>${instance.face_ids.length} 面</small></button>`;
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
  $('instance-list').innerHTML=rows||`<p class="muted">${displayingCandidates()?'当前显示范围没有匹配候选。':state.holeMode?'当前显示范围没有已识别的孔。':'当前结果没有实例。'}</p>`;
  for (const group of $('instance-list').querySelectorAll('details')) {
    group.open = !collapsed.has(group.querySelector('summary').textContent);
  }
  if($('face-panel').open)renderFaceList();
}
function renderFaceList(){
  const query=$('face-search').value.trim().toLowerCase();
  const prediction=currentSource()==='prediction';
  $('face-list').innerHTML=state.data.per_face.filter(face=>faceAllowed(face.face_id)).map(face=>{
    const id=face.face_id, label=currentLabel(id);
    const geometry=displayingCandidates(), entry=geometry?candidateForFace(id):null;
    const name=geometry?(entry?candidateLabel(entry.inst):'候选外面'):label==null||label<0?'未确认':className(label);
    const search=geometry?`${id} ${name}`:prediction?`${id} ${face.en} ${name}`:`${id} ${name} ${provisionalSourceNames[review.provisional.get(id)]||''}`;
    if(!search.toLowerCase().includes(query))return '';
    const score=prediction&&!geometry&&Number.isFinite(face.conf)?face.conf.toFixed(2):'';
    return `<button class="face-row ${state.selected.has(id)?'selected':''}" data-face="${id}"><span>#${id}</span><span>${escapeHtml(name)}</span><span class="${score&&face.conf<.9?'low':''}">${score}</span></button>`;
  }).join('');
}
function holeParameters(parameters) {
  const descriptors = {
    diameter_mm:['直径','mm'], depth_mm:['深度','mm'], length_mm:['长度','mm'], width_mm:['宽度','mm'],
    radius_mm:['半径','mm'], major_diameter_mm:['大端直径','mm'], minor_diameter_mm:['小端直径','mm'],
    min_diameter_mm:['最小直径','mm'], max_diameter_mm:['最大直径','mm'],
    included_angle_deg:['夹角','°'], angle_deg:['角度','°'], slot_length_mm:['长圆孔总长','mm'],
    counterbore_diameter_mm:['扩孔直径','mm'], counterbore_depth_mm:['扩孔深度','mm'],
    bottom_tip_angle_deg:['钻尖夹角','°'], countersink_angle_deg:['埋头夹角','°'],
    bottom_depth_min_mm:['孔底最浅深度','mm'], bottom_depth_max_mm:['孔底最深深度','mm'],
    taper_angle_deg:['锥壁夹角','°'], chamfer_size_mm:['倒角径向宽度','mm'], fillet_radius_mm:['孔口圆角半径','mm'],
    axis_offset_mm:['轴线偏置','mm'], min_diameter_mm:['最小直径','mm'], max_diameter_mm:['最大直径','mm'],
    pitch_mm:['螺距','mm'], major_diameter_mm:['外牙大径','mm'], minor_diameter_mm:['外牙小径','mm']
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
    const channelLabel=Number.isFinite(parameters.axis_offset_mm)?'偏置孔道':'相交孔道';
    html += `<details class="hole-dimensions"><summary>${channelLabel}（${parameters.axes.length} 支）</summary><div class="hole-table-wrap"><table><thead><tr><th>孔道</th><th>孔径范围 mm</th><th>轴向跨度 mm</th><th>轴向向量</th></tr></thead><tbody>${rows}</tbody></table></div>${segments}</details>`;
  }
  return html;
}
function holeEvidence(evidence) {
  if (!evidence) return '';
  const facts = [
    ['开口数', evidence.opening_count],
    ['开口相邻面', evidence.opening_face_ids],
    ['连续孔壁面', evidence.connected_wall_face_ids],
    ['整周孔壁面', evidence.circumferential_wall_face_ids],
    ['与支孔相交的壁面', evidence.intersection_wall_face_ids],
    ['孔口延伸面', evidence.mouth_continuation_face_ids],
    ['套筒端面', evidence.shoulder_face_ids],
    ['套筒外壁证据面', evidence.convex_sleeve_face_ids],
    ['贯通的轴向探测线', evidence.unobstructed_axial_rays],
    ['贯通的偏置探测线', evidence.unobstructed_offset_rays],
    ['偏置过渡面', evidence.transition_face_ids],
    ['轴对称过渡面', evidence.blend_transition_face_ids],
    ['内部锥形过渡面', evidence.internal_conical_transition_face_ids],
    ['轴向探针', evidence.axial_probe?.map(probe => probe.outside_clear ? '无阻挡' : '有阻挡').join(' / ')]
  ].filter(([,value]) => value != null && (!Array.isArray(value) || value.length));
  const details = facts.length ? '<dl class="hole-parameters">'+facts.map(([label,value]) =>
    `<div><dt>${label}</dt><dd>${escapeHtml(Array.isArray(value)?value.map(id=>`#${id}`).join('、'):value)}</dd></div>`
  ).join('')+'</dl>' : '';
  const notes = {
    hole_subtype_unconfirmed: '已取得孔壁和开口证据，孔型仍待确认。',
    coaxial_inner_aperture_and_outer_cone_joined_by_protruding_sleeve: '共轴孔段经套筒端面、外壁与锥面相接，两端开口之间的中心及偏置探测线均贯通。',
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
    eccentric_opening_in_a_material_supported_shoulder: '有实体材料支撑的台阶上存在完整偏置开口。',
    finite_clearance_rays_connect_the_apertures: '开口之间有限长度的探测线均处于孔腔。',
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
  subtype_calibration_required:'当前权重已有子类监督，可信验证仍待完成', uncalibrated_subtype:'候选子类缺少可信验证的正确识别记录',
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
    if (hole.conflicts.length) {
      const conflicts='<ul class="hole-evidence">'+hole.conflicts.map(
        name=>`<li>${escapeHtml(holeConflictLabels[name]||name)}</li>`).join('')+'</ul>';
      html+=state.stage==='errors'?conflicts:`<details class="hole-dimensions"><summary>${hole.conflicts.length} 项证据差异</summary>${conflicts}</details>`;
    }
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
    html += `<p>选中面所在孔系的规则观测 <strong>${escapeHtml(observation.subtype)}</strong>${thread ? ` · ${thread}` : ''}</p>`;
  }
  return html;
}
function revisionInfo(previous,final,decision){
  const list=items=>items.map(i=>escapeHtml(i.label||className(i.class_id))+' · 面 '+escapeHtml(i.face_ids.join('、'))).join('，')||'无对应实例';
  return '<p><strong>'+escapeHtml(decision)+'</strong></p><p>初判　'+list(previous)+'</p><p>复判　'+list(final)+'</p>';
}
function plateEvidence(evidence) {
  if(!evidence)return '';
  const m=evidence.measures;
  const pairs=evidence.links.map(x=>escapeHtml(x.a)+' ↔ '+escapeHtml(x.b)+'　'+x.score.toFixed(3));
  const alternatives=evidence.alternatives.map(x=>escapeHtml(x.name)+' '+x.score.toFixed(3));
  const dimensions=(evidence.dimension_labels||[]).map(d=>escapeHtml(d.name)+' '+escapeHtml(d.value));
  const limits=(evidence.limiting_floors||[]).map(end=>{
    const names=end.instance_ids.map(i=>escapeHtml(state.data.instances.find(r=>r.instance_id===i)?.class_cn)+' #'+escapeHtml(i));
    return names.join('、')+' 偏距 '+escapeHtml(end.offset_mm)+' mm';
  });
  const count=evidence.connected_instance_ids?.length||0;
  return '<p>独立片段 '+escapeHtml(evidence.patches.join('、'))+'</p>'+
    (pairs.length?'<p>网络续接 '+pairs.join('，')+'</p>':'')+
    '<p>轴向跨度 '+m.axial_span_mm.toFixed(3)+' mm　底面面积 '+m.floor_area_mm2.toFixed(2)+' mm²</p>'+
    (dimensions.length?'<p>'+dimensions.join('　')+'</p>':'')+
    (limits.length?'<p>'+limits.join('　')+'</p>':'')+
    (evidence.dimensions?.cutaway_mm?'<p class="muted">名义切深按板厚推算，轴向跨度为相交后实际保留的孔壁长度。</p>':'')+
    (evidence.measurement_notes||[]).map(s=>'<p class="error-note">'+escapeHtml(s)+'</p>').join('')+
    (count>1?'<button type="button" data-contact="'+escapeHtml(evidence.group_id)+'">高亮连通组 · '+count+' 个实例</button>':'')+
    '<p>冻结轮廓初判 '+escapeHtml(evidence.prior)+'</p><p>复判 '+alternatives.join('，')+'</p>'+
    '<p class="muted">网络分数未经概率校准。</p>'+
    (evidence.needs_review?'<p class="error-note">建议复核　'+escapeHtml(evidence.review_reasons.join('，'))+'</p>':'');
}
function profileEvidence(ev){
  if(!ev)return '';
  const methods={fused:'网络融合',conditional:'轮廓条件复判',retained:'保留候选初判'};
  const reasons={weak_membership:'面归属支持偏低',low_support:'类别支持偏低',disagreement:'网络判断有分歧',
    close_votes:'前两类接近',no_query_capacity:'实例位置不足',conflict:'面集冲突，保留原分组'};
  const name=k=>escapeHtml(className(k));
  const rank=ev.alternatives.map(a=>name(a.class_id)+' '+a.score.toFixed(3)).join('，');
  const changes=[];
  for(const [key,title] of [['join','合并面对'],['cut','分开面对'],['add','补入加工面'],['release','退回毛坯面']]){
    const entry=ev.membership?.[key];
    if(entry?.count)changes.push(title+' × '+escapeHtml(entry.count)+'，平均支持 '+entry.mean.toFixed(3));
  }
  return '<p><strong>轮廓与面关联 · '+escapeHtml(methods[ev.classification_source]||'网络复判')+'</strong></p>'+
    (ev.needs_review?'<p class="error-note">待复核　'+ev.review_reasons.map(k=>escapeHtml(reasons[k]||k)).join('，')+'</p>':'')+
    (Number.isInteger(ev.previous_class)?'<p>原候选类别　'+name(ev.previous_class)+'</p>':'')+
    '<p>轮廓网络首选 '+name(ev.contour_class)+'　面关联网络首选 '+name(ev.semantic_class)+'</p>'+
    '<p>融合排序　'+rank+'</p>'+changes.map(text=>'<p>'+text+'</p>').join('')+
    '<p class="muted">网络分数未经概率校准。</p>';
}
function candidateEvidence(evidence) {
  const lines=[];
  if(evidence.origins?.includes('profile_links'))lines.push(evidence.independent?'几何与面关联网络':'面关联网络');
  else if(typeof evidence.independent==='boolean')lines.push(evidence.independent?'独立几何候选':'网络面集复核');
  if(Number.isFinite(evidence.semantic_support))lines.push('逐面语义支持 '+evidence.semantic_support.toFixed(3));
  if(!evidence.conditional&&Number.isFinite(evidence.reject_score))lines.push('面集拒绝分数 '+evidence.reject_score.toFixed(3));
  return lines.length?'<p>'+lines.join(' · ')+'</p>':'';
}
function candidateLinks(id,skip){
  const entries=(candidateDisplay.byFace.get(id)||[]).filter(e=>e.index!==skip);
  return entries.length?'<p>关联候选 '+entries.map(e=>'<button type="button" data-candidate="'+e.index+'">'+
    escapeHtml(candidateLabel(e.inst))+' · '+escapeHtml(e.inst.candidate_id)+'</button>').join(' ')+'</p>':'';
}
function geometryCandidateDetails(id){
  const entry=candidateForFace(id), candidate=entry?.inst, solid=state.solidByFace.get(id);
  const label=candidate?candidateLabel(candidate):'候选外面';
  $('detail-title').textContent=candidate?`${candidateDisplay.shared?'加工候选':'孔几何候选'} ${candidateNumber(candidate)} · ${label}`:`面 #${id} · ${label}`;
  $('info3d').hidden=false;
  $('info3d').textContent=`面 #${id} · ${label}`;
  let html=`<p>面 #${id}${solid?' · '+escapeHtml(solidName(solid)):''} · STEP 几何测量</p>`;
  if(candidate){
    if(candidate.source==='candidate'){
      const ev=candidate.evidence;
      html+=revisionInfo(ev.initial,ev.final,ev.decision)+profileEvidence(ev.profile_review)+candidateEvidence(ev)+plateEvidence(ev.plate_review);
      html+='<p>候选面集 '+escapeHtml(candidate.face_ids.join('、'))+'</p><p>邻接支撑面 '+escapeHtml(ev.support_faces.join('、')||'无')+'</p>';
      const dimensions={axial_span_mm:'片段轴向跨度',wall_spacing_mm:'相对壁间距',wall_radius_mm:'壁面半径',support_offset_mm:'支撑面偏距',support_angle_deg:'支撑夹角'};
      for(const [key,value] of Object.entries(candidate.parameters)){
        html+='<p>'+escapeHtml(dimensions[key]||key)+' '+escapeHtml(value)+(key.endsWith('_deg')?'°':' mm')+'</p>';
      }
      $('details').innerHTML=html+candidateLinks(id,entry.index);
      return;
    }
    const overlaps=(candidate.query_overlaps||[]).map(match=>{
      const n=Array.isArray(match.intersection_faces)?match.intersection_faces.length:match.intersection_faces;
      return `${candidateDisplay.shared?'最终识别':'原始查询'} #${escapeHtml(match.instance_id)}（${escapeHtml(className(match.class_id))}）· 共 ${escapeHtml(n)} 面 · IoU ${match.iou.toFixed(3)}`;
    });
    if(candidate.method_cn)html+=`<p>按几何孔型建议加工方法 <strong>${escapeHtml(candidate.method_cn)}</strong></p>`;
    html+=holeParameters(candidate.parameters)+holeEvidence(candidate.evidence)+threadDetails(candidate.thread)+clearanceDetails(candidate.fastener_relation);
    html+=`<p>候选面集 ${candidate.face_ids.map(face=>'#'+escapeHtml(face)).join('、')}</p>`;
    html+=overlaps.length?`<p>与查询掩码交叠</p><ul class="hole-evidence">${overlaps.map(item=>`<li>${item}</li>`).join('')}</ul>`:'<p>没有与此候选交叠的查询实例。</p>';
    const others=(candidateDisplay.byFace.get(id)||[]).filter(other=>other.index!==entry.index);
    if(others.length)html+=`<p>此面还属于 ${others.map(other=>`<button type="button" data-candidate="${other.index}">候选 #${escapeHtml(other.inst.candidate_id)}</button>`).join(' ')}</p>`;
  }else html+='<p>当前筛选范围中未找到候选。</p>'+candidateLinks(id);
  const profile=externalThreadAt(id);
  $('details').innerHTML=html+(profile?externalThreadDetails(profile):'');
}
function renderDetails(){
  const data=state.data,id=state.activeFace;
  if(!data)return;
  if(state.contacts){
    const {group_id,rows,faces}=state.contacts;
    $('detail-title').textContent='连通组 #'+group_id+' · '+rows.length+' 个实例 · '+faces.size+' 张面';
    $('info3d').hidden=true;
    $('details').innerHTML='<p>按加工面之间的共享边追踪连通关系。各实例仍保留独立面集。</p>'+
      '<div class="candidate-breakdown">'+rows.map(row=>'<button type="button" data-contact-instance="'+
        data.instances.indexOf(row)+'">#'+escapeHtml(row.instance_id)+' · '+escapeHtml(row.class_cn)+'</button>').join('')+'</div>';
    return;
  }
  if(displayingCandidates()&&candidateDisplay.group){
    const {count,faces,families,targets}=candidateDisplay.group;
    const family=candidateFamilies[$('candidate-family').value]?.[0];
    $('detail-title').textContent=family?family+'候选':'全部加工候选';
    $('info3d').hidden=true;
    const lines=[...families].map(([key,row])=>{
      const [name,color]=candidateFamilies[key]||['其他','#788391'];
      return '<span><i class="swatch" style="background:'+color+'"></i>'+name+'　'+row.count+' 项 · '+row.faces.size+' 面</span>';
    });
    $('details').innerHTML=count?'<p><strong>已高亮 '+count+' 个候选，覆盖 '+faces.size+' 张面</strong>'+
      (targets.size?'　网络将这些片段归为 '+targets.size+' 个实例':'')+'</p>'+
      '<div class="candidate-breakdown">'+lines.join('')+'</div>'+
      '<p class="muted">重叠面只计一次。点选一项查看面集与证据，点击「高亮本组」返回。</p>':
      '<p class="muted">没有符合当前筛选条件的加工候选。</p>';
    return;
  }
  const fovOmitted = data.diagnostics?.fov_omitted;
  if(id===null){$('detail-title').textContent='选中项';$('details').innerHTML='<p class="muted">点选模型上的面或列表中的加工特征查看详情。</p>';
    if (state.stage === 'local' && fovOmitted) $('details').innerHTML += '<p>大型装配省略 FoV 射线采样。选择孔面查看轴向判定探测点。</p>';
    $('info3d').hidden=true;return;}
  const f=data.per_face[id],diagnostic=data.diagnostics?.faces?.find(x=>x.face_id===id);
  if(displayingCandidates()){geometryCandidateDetails(id);return;}
  const instance = getMembership().get(id)?.inst;
  const source=currentSource(), predicting=source==='prediction';
  const classId=currentLabel(id);
  const label = classId == null || classId < 0 ? '未确认' : className(classId);
  const faceName = instance?.class_cn || label;
  const wholeInstance=instance&&instance.face_ids.filter(faceAllowed).every(face=>state.selected.has(face));
  $('detail-title').textContent=wholeInstance?`${faceName} · 实例 #${instance.instance_id}`:`面 #${id} · 已选 ${state.selected.size} 面`;
  const confidence = predicting && !state.holeMode && Number.isFinite(f.conf) ? ` · ${state.unifiedMode?'查询类别分数':'语义得分'} ${f.conf.toFixed(3)}（未校准）` : '';
  $('info3d').hidden=false;
  $('info3d').textContent=`面 #${id} · ${faceName}${confidence}`;
  const category=state.holeMode?'孔特征':predicting?'预测类别':source==='truth'?'参考类别':'草稿类别';
  let html=`<div class="diagnostic-grid"><div><span>${category} </span><b>${escapeHtml(faceName)}</b></div><div><span>实例 </span><b>${instance?.instance_id??'未分配'}</b></div><div><span>面 </span><b>${id}</b></div>${state.stage!=='prediction'?`<div><span>曲面类型 </span><b>${f.surface_type}</b></div>`:''}</div>`;
  if(predicting&&candidateDisplay.shared&&canSwitchLayers()){
    const rev=instance?.candidate_revision;
    if(rev)html+=revisionInfo(rev.initial,[instance],rev.description)+candidateEvidence(rev);
    html+=plateEvidence(instance?.plate_evidence);
    html+=candidateLinks(id);
  }
  if(predicting)html+=profileEvidence(instance?.profile_review);
  if(!predicting&&instance&&review.schema?.compatible_subtypes[instance.class_id]){
    const subtypes=source==='annotation'?review.subtypes:data.ground_truth?.hole_subtypes||[];
    const entry=subtypes.find(item=>sameFaces(item.face_ids,instance.face_ids));
    const subtype=review.schema.hole_subtypes.find(item=>item.class_id===entry?.subtype_id);
    html+=`<p>孔型 <strong>${escapeHtml(subtype?.cn||'未确认')}</strong></p>`;
  }
  if(!predicting&&review.provisional.has(id)){
    html+=`<p class="error-note">试标 · ${escapeHtml(label)} · ${escapeHtml(provisionalSourceNames[review.provisional.get(id)])}</p>`;
  }
  const solid = state.solidByFace.get(id);
  if (solid) html += `<p>所属实体 <strong>${escapeHtml(solidName(solid))}</strong> · ${escapeHtml(solidTypes[solid.kind] || '实体')}</p>`;
  if (f.unassigned_reason) html += `<p>未参与逐实体查询 · ${f.unassigned_reason === 'shared_solid_face' ? '面被多个实体共有' : '无法确定所属实体'}</p>`;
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
  if(['geometry','local'].includes(state.stage)&&data.diagnostics?.lazy_face_geometry&&!diagnostic){
    const failure=faceGeometryRequests.get(data)?.get(id)?.error;
    html+=failure?`<p class="error-note">${escapeHtml(failure)}</p><button type="button" data-retry-face-geometry>重试读取边界</button>`
      :'<p class="muted">正在读取选中面的边界和局部参考系…</p>';
  }else if(state.stage==='geometry')html+=`<p>${data.annotation_preview?'显示局部参考系。':fovOmitted ? '显示局部参考系。大型装配省略 UV 采样。' : `显示局部参考系与有效 UV 采样（${diagnostic?.uv_points?.length??0} 点）。`} 实际边界环 ${diagnostic?.boundary_wires?.length??0} 个（青色外环 / 紫色内环）。</p>`;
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
    if(data.annotation_preview||state.plateMode){
      const edges=(data.diagnostics?.physical_edges||[]).filter(pair=>pair.includes(id)).length;
      html+=`<p>此面有 ${edges} 条物理面邻接关系。</p>`;
    }else if(!state.holeMode){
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
    if(state.plateMode){
      html+=plateEvidence(instance?.plate_evidence)||'<p class="muted">板坯面</p>';
    }else if(state.holeMode){
      html += instance ? holeEvidence(instance.evidence) : '<p class="muted">此面未归入已识别的孔实例。</p>';
    }
    else if(data.errors)html+=`<div class="metric-strip"><div><b>${(data.errors.pq*100).toFixed(1)}%</b>PQ</div><div><b>${(data.errors.f1_50*100).toFixed(1)}%</b>F1@0.5</div><div><b>${(data.errors.f1_exact*100).toFixed(1)}%</b>精确集合 F1</div></div><p>合并 ${data.errors.merge_pred_indices.length} / 拆分 ${data.errors.split_gt_indices.length}。切换真值与预测保留相机。</p>`;
    else html+=ruleFaceComparison()?`<p class="error-note">当前颜色对照查询孔面与${geometryView()?'孔几何候选':'孔系级规则观测'}。提供完整人工真值后可计算漏检、误检、合并和拆分。</p>`
      :'<p class="error-note">请提供完整且经确认的实例真值 JSON。部分标注可以查看，但不计算完整准确率。</p>';
  }
  $('details').innerHTML=html;
}
function renderAnnotationProgress(){
  renderViewMode();
  const confirmed=state.labels.filter(x=>x!==null).length;
  $('annotation-progress').textContent=`已填 ${confirmed} / ${state.labels.length} 面 · 试标 ${review.provisional.size} · 歧义 ${state.ignored.size} · 待标 ${state.labels.length-confirmed-state.ignored.size}`;
  $('annotation-review-confirmed').disabled=!state.data||queue.busy||confirmed!==state.labels.length||state.ignored.size>0||review.provisional.size>0;
  $('annotation-review-confirmed').checked=review.confirmed;
  if(state.data?.annotation_preview)$('preview-instance-count').textContent=new Set(state.members.filter(id=>id!==null)).size;
  renderProvisionalNavigation();
  if(!review.schema)return;
  const {instance,faces}=reviewSelection();
  const allowed=review.schema.compatible_subtypes[instance?.class_id]||[];
  const subtype=review.subtypes.find(row=>sameFaces(row.face_ids,instance?.face_ids));
  const thread=review.threads.find(row=>row.scope==='solid'&&sameFaces(row.face_ids,faces))
    ||review.threads.find(row=>row.scope==='instance'&&sameFaces(row.face_ids,instance?.face_ids));
  $('annotation-subtype').innerHTML='<option value="">清除子类标签</option>'+review.schema.hole_subtypes
    .filter(row=>allowed.includes(row.class_id)).map(row=>`<option value="${row.class_id}">${escapeHtml(row.cn)}</option>`).join('');
  $('annotation-subtype').value=subtype?.subtype_id??'';
  $('set-subtype').disabled=queue.busy||allowed.length===0;
  $('annotation-thread').innerHTML='<option value="">清除螺纹标签</option>'+Object.entries(review.schema.thread_statuses)
    .filter(([status])=>status==='modeled_external_thread'?faces.length>0:allowed.length>0)
    .map(([status,label])=>`<option value="${status}">${escapeHtml(label)}</option>`).join('');
  $('annotation-thread').value=thread?.status??'';
  $('set-thread').disabled=queue.busy||!faces.length;
  $('add-reviewed-exterior').disabled=queue.busy||!faces.length;
  $('remove-reviewed-exterior').disabled=queue.busy||!faces.length||review.exterior===null;
  $('confirm-empty-exterior').disabled=queue.busy||!state.data||Boolean(review.exterior?.size);
  const exterior=review.exterior===null?'外表/紧固件待复核':`已确认外表/紧固件 ${review.exterior.size} 面`;
  $('annotation-review-summary').textContent=`${instance?`实例 #${instance.instance_id} · `:''}${review.subtypes.length} 个孔子类标签 · ${review.threads.length} 处螺纹或间隙标签 · ${exterior}`;
}
const compareProvisionalItems=(a,b)=>Number(a.instance==null)-Number(b.instance==null)||a.ids[0]-b.ids[0];
function provisionalItems(){
  const source=$('provisional-source').value;
  const grouped=$('provisional-unit').value==='instance';
  const clipVisible=$('clipping').checked&&faceMeshes.length
    ?new Set(faceMeshes.filter(facePassesReviewClip).map(mesh=>mesh.userData.faceId)):null;
  const items=new Map();
  for(const [id,label] of [...review.provisional].sort(([a],[b])=>a-b)){
    if((source&&label!==source)||!faceAllowed(id)||(clipVisible&&!clipVisible.has(id)))continue;
    const instance=grouped?state.members[id]:null;
    const key=instance==null?`face:${id}`:`instance:${instance}`;
    if(!items.has(key))items.set(key,{instance,ids:[]});
    items.get(key).ids.push(id);
  }
  return [...items.values()].sort(compareProvisionalItems);
}
function reviewSelectionIds(items=provisionalItems()){
  return review.active&&currentSource()==='annotation'?items.flatMap(item=>item.ids.filter(id=>state.selected.has(id))):[];
}
function facePassesReviewClip(mesh){
  if(!mesh.geometry.boundingBox)mesh.geometry.computeBoundingBox();
  return mesh.geometry.boundingBox.max.z-center[2]>=Number($('clip-position').value)*extent*.6;
}
function activeProvisionalSurface(){
  const id=state.activeFace;
  const face=state.data?.per_face?.[id];
  const edges=state.data?.diagnostics?.physical_edges;
  if(!edges?.length||!Number.isInteger(face?.solid_id)||face.solid_id<0||!Number.isInteger(face.surface_type)||face.surface_type<0||
     !review.provisional.has(id)||!faceAllowed(id))return null;
  if($('isolate').checked&&state.selected.size&&!state.selected.has(id))return null;
  if($('clipping').checked&&faceMeshes.length){
    const mesh=faceMeshes.find(item=>item.userData.faceId===id);
    if(!mesh||!facePassesReviewClip(mesh))return null;
  }
  return {id,owner:face.solid_id,surface:face.surface_type,source:review.provisional.get(id),edges};
}
function renderProvisionalNavigation(){
  const panel=$('provisional-navigation'), select=$('provisional-source');
  panel.hidden=!review.active||(!review.started&&!review.provisional.size);
  if(panel.hidden)return;
  const counts=new Map();
  for(const source of review.provisional.values())counts.set(source,(counts.get(source)||0)+1);
  const preferred=select.value;
  const sources=[...new Set([...provisionalPriority,...counts.keys()])].filter(source=>counts.has(source));
  select.replaceChildren(new Option(`全部来源（${review.provisional.size}）`,''),...sources.map(source=>
    new Option(`${provisionalSourceNames[source]||source}（${counts.get(source)}）`,source)));
  if(counts.has(preferred))select.value=preferred;
  $('provisional-unit').disabled=select.disabled=queue.busy||!review.provisional.size;
  const items=provisionalItems(), selected=reviewSelectionIds(items);
  const current=items.find(item=>item.ids.includes(state.activeFace));
  const active=current&&selected.length===current.ids.length&&current.ids.every(id=>state.selected.has(id));
  const description=active?(current.instance==null?`面 #${current.ids[0]}`:`实例 #${current.instance} · ${selected.length} 面`):`已选择 ${selected.length} 面`;
  const category=active?` · ${className(state.labels[current.ids[0]])}`:'';
  const sourcesInSelection=[...new Set(selected.map(id=>provisionalSourceNames[review.provisional.get(id)]))];
  const provenance=sourcesInSelection.length===1?` · ${sourcesInSelection[0]}`:'';
  const position=$('provisional-position');
  position.toggleAttribute('data-error',Boolean(review.saveError));
  position.textContent=review.saveError||(!review.provisional.size?'本件试标项已全部复核。':items.length
    ?`${selected.length?description+category+provenance+' · ':''}当前范围剩余 ${items.length} 项`:'当前范围无待复核项，可调整来源或显示范围。');
  $('previous-provisional').disabled=queue.busy||!items.length;
  $('next-provisional').disabled=queue.busy||!items.length;
  $('select-connected-provisional').disabled=queue.busy||!activeProvisionalSurface();
  $('approve-provisional').disabled=queue.busy||!selected.length;
}
function focusProvisionalItem(item,recenter=true){
  if(recenter)review.saveError='';
  state.selected=new Set(item?.ids||[]);
  state.activeFace=item?.ids[0]??null;
  $('result-source').value='annotation';
  if(recenter&&item&&camera&&controls){
    const bounds=new THREE.Box3();
    for(const id of item.ids){
      const centroid=state.data.per_face[id].centroid;
      if(centroid?.every(Number.isFinite))bounds.expandByPoint(new THREE.Vector3(...centroid));
    }
    if(!bounds.isEmpty()){
      const target=bounds.getCenter(new THREE.Vector3()).sub(new THREE.Vector3(...center));
      const projected=target.clone().project(camera);
      if(Math.abs(projected.x)>.85||Math.abs(projected.y)>.85||Math.abs(projected.z)>1){
        camera.position.add(target.clone().sub(controls.target));
        controls.target.copy(target);
        controls.update();
      }
    }
  }
  refreshSelection();
  const list=$('face-list'), row=list.querySelector(`[data-face="${state.activeFace}"]`);
  if(row){
    const listBounds=list.getBoundingClientRect(), bounds=row.getBoundingClientRect();
    if(bounds.top<listBounds.top)list.scrollTop+=bounds.top-listBounds.top;
    else if(bounds.bottom>listBounds.bottom)list.scrollTop+=bounds.bottom-listBounds.bottom;
  }
}
function renderViewMode(){
  $('view-title').textContent=review.active?(review.started?'顺序复核':'编辑标注'):'识别结果';
  $('view-source').hidden=review.active||!state.data?.annotation_preview;
  $('toggle-review').hidden=!review.active&&!review.provisional.size;
  $('toggle-review').textContent=review.active?'返回识别':'进入复核';
  $('toggle-review').disabled=queue.busy;
  $('annotation-panel').hidden=!review.active;
  $('edit-annotations').hidden=review.active||state.holeMode||state.plateMode||!state.data;
  $('edit-annotations').disabled=queue.busy;
  $('annotation-comparison').hidden=review.active||!state.data?.annotation_queue||!state.data.annotation_preview||
    state.data.annotation_queue.blind_review===true;
  $('truth-control').hidden=review.active||state.holeMode||state.plateMode||!state.data;
}
function switchReviewMode(showEditor=false){
  if(queue.busy||!state.data||state.holeMode||state.plateMode)return;
  const editor=$('annotation-panel');
  if(review.active){
    const {source,stage,selected,activeFace}=review.recognitionView;
    review.resumeFace=state.activeFace;
    review.active=false;
    $('result-source').value=source;
    setStage(stage);
    state.selected=new Set([...selected].filter(faceAllowed));
    state.activeFace=state.selected.has(activeFace)?activeFace:state.selected.values().next().value??null;
    refreshSelection();
    return;
  }
  review.recognitionView={source:currentSource(),stage:state.stage,selected:new Set(candidateDisplay.group?[]:state.selected),activeFace:state.activeFace};
  review.active=true;
  editor.open=showEditor;
  $('view-tools').open=false;
  $('review-options').open=false;
  $('result-source').value='annotation';
  setStage('prediction');
  const items=provisionalItems();
  if(!showEditor&&items.length)focusProvisionalItem(items.find(item=>item.ids.includes(review.resumeFace))??items[0],false);
  else refreshSelection();
}
function moveProvisionalItem(direction){
  if(queue.busy)return;
  const items=provisionalItems();
  const index=items.findIndex(item=>item.ids.includes(state.activeFace));
  const next=index<0?(direction>0?0:items.length-1):(index+direction+items.length)%items.length;
  focusProvisionalItem(items[next]);
}
function selectConnectedProvisionalFaces(){
  const seed=activeProvisionalSurface();
  if(queue.busy||!seed)return;
  const isolated=$('isolate').checked&&state.selected.size?state.selected:null;
  const clipVisible=$('clipping').checked&&faceMeshes.length?
    new Set(faceMeshes.filter(facePassesReviewClip).map(mesh=>mesh.userData.faceId)):null;
  const eligible=new Set(state.data.per_face.filter(face=>face.solid_id===seed.owner&&
    face.surface_type===seed.surface&&review.provisional.get(face.face_id)===seed.source&&faceAllowed(face.face_id)&&
    (!isolated||isolated.has(face.face_id))&&(!clipVisible||clipVisible.has(face.face_id)))
    .map(face=>face.face_id));
  const adjacent=new Map();
  for(const [left,right] of seed.edges){
    if(!eligible.has(left)||!eligible.has(right))continue;
    if(!adjacent.has(left))adjacent.set(left,[]);
    if(!adjacent.has(right))adjacent.set(right,[]);
    adjacent.get(left).push(right);
    adjacent.get(right).push(left);
  }
  const selected=new Set([seed.id]), pending=[seed.id];
  for(let i=0;i<pending.length;i++){
    for(const neighbor of adjacent.get(pending[i])||[]){
      if(selected.has(neighbor))continue;
      selected.add(neighbor);
      pending.push(neighbor);
    }
  }
  state.selected=selected;
  refreshSelection();
  $('status').textContent=`已选中 ${selected.size} 个与面 #${seed.id} 相连的试标面。`;
}
function noteReviewChange(){
  review.confirmed=false;
  review.dirty=true;
}
function clearProvisionalSource(id){
  if(review.provisional.delete(id))review.reviewedProvisional.add(id);
}
async function approveProvisional(){
  const items=provisionalItems(), approved=reviewSelectionIds(items);
  if(queue.busy||!approved.length)return;
  const anchor=items.find(item=>item.ids.includes(state.activeFace))??items.find(item=>item.ids.some(id=>state.selected.has(id)));
  if(state.data.annotation_queue){
    review.saveError='';
    setBusy(true);
    try{await persistQueueAnnotation(approved);}
    catch(error){review.saveError=`确认未保存。${error.message}`;return;}
    finally{setBusy(false);}
  }else{
    for(const id of approved)clearProvisionalSource(id);
    noteReviewChange();
  }
  renderProvisionalNavigation();
  const remaining=provisionalItems();
  focusProvisionalItem(remaining.find(item=>compareProvisionalItems(item,anchor)>0)??remaining[0]);
}
const sameFaces=(left,right)=>Boolean(right)&&left.length===right.length&&left.every((face,index)=>face===right[index]);
function reviewSelection(){
  const faces=[...state.selected].sort((a,b)=>a-b);
  const member=state.members[faces[0]];
  const instance=member!=null&&faces.every(face=>state.members[face]===member)
    ?draftInstances().find(row=>row.instance_id===member):null;
  return {faces,instance};
}
function pruneReviewLabels(oldInstances){
  const unchanged=draftInstances().filter(row=>oldInstances.some(old=>old.class_id===row.class_id&&sameFaces(old.face_ids,row.face_ids)));
  const hasInstance=label=>unchanged.some(row=>sameFaces(label.face_ids,row.face_ids));
  review.subtypes=review.subtypes.filter(hasInstance);
  review.threads=review.threads.filter(label=>label.scope==='solid'||hasInstance(label));
}
function recordReview(field){
  if(queue.busy)return;
  const {instance,faces}=reviewSelection();
  const source='human_draft';
  if(field==='subtype'){
    const choice=$('annotation-subtype').value;
    if(!instance)return;
    review.subtypes=review.subtypes.filter(row=>!sameFaces(row.face_ids,instance.face_ids));
    if(choice!=='')review.subtypes.push({face_ids:instance.face_ids,subtype_id:Number(choice),source});
  }else{
    const status=$('annotation-thread').value;
    if(!status){
      const exterior=review.threads.find(row=>row.scope==='solid'&&sameFaces(row.face_ids,faces));
      review.threads=review.threads.filter(row=>exterior?row!==exterior:row.scope!=='instance'||!sameFaces(row.face_ids,instance?.face_ids));
    }else{
      const scope=status==='modeled_external_thread'?'solid':'instance';
      const target=scope==='solid'?faces:instance?.face_ids;
      if(!target?.length)return;
      review.threads=review.threads.filter(row=>row.scope!==scope||!sameFaces(row.face_ids,target));
      review.threads.push({face_ids:target,scope,status,source});
    }
  }
  noteReviewChange();
  renderAnnotationProgress();
}
function updateExteriorReview(action){
  if(queue.busy)return;
  if(action==='empty')review.exterior=new Set();
  else{
    if(action==='add'&&[...state.selected].some(id=>review.schema.compatible_subtypes[state.labels[id]])){
      $('status').textContent='已标为孔的面不能同时标为外表/紧固件对照面。';
      return;
    }
    review.exterior ??= new Set();
    for(const id of state.selected){
      if(action==='add')review.exterior.add(id);
      else review.exterior.delete(id);
    }
  }
  noteReviewChange();
  renderAnnotationProgress();
}
function annotate(action){
  if(queue.busy)return;
  if(!state.data||!state.selected.size){$('status').textContent='请先选择需要标注的面。';return;}
  const category=Number($('annotation-class').value),instanceId=Number($('annotation-id').value);
  if(action==='instance'&&(!Number.isSafeInteger(instanceId)||instanceId<0)){ $('status').textContent='实例 ID 必须是非负整数。';return; }
  if(action==='instance'&&state.members.some((id,i)=>id===instanceId&&!state.selected.has(i)&&state.labels[i]!==category)){ $('status').textContent='该实例 ID 已用于其他类别，请更换实例 ID。';return; }
  const oldInstances=draftInstances();
  state.selected.forEach(id=>{
    clearProvisionalSource(id);
    state.ignored.delete(id);state.members[id]=null;
    state.labels[id]=action==='instance'?category:action==='stock'?24:null;
    if(action==='instance')state.members[id]=instanceId;
    if(action==='ignored')state.ignored.add(id);
  });
  if(action==='instance')$('annotation-id').value=Math.max(instanceId,...state.members.filter(i=>i!==null))+1;
  pruneReviewLabels(oldInstances);
  if(action==='instance'&&review.schema?.compatible_subtypes[category]&&review.exterior?.size){
    for(const id of state.selected)review.exterior.delete(id);
    if(!review.exterior.size)review.exterior=null;
  }
  noteReviewChange();
  $('result-source').value='annotation';refreshSelection();
  $('status').textContent='已更新人工草稿；导出 JSON 保存标注。';
}
function download(data,name,type='application/json'){
  const url=URL.createObjectURL(new Blob([typeof data==='string'?data:JSON.stringify(data,null,2)],{type}));
  const link=document.createElement('a');link.href=url;link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function annotationDocument(pending=review.provisional){
  const unlabeled=state.labels.flatMap((label,id)=>label===null&&!state.ignored.has(id)?[id]:[]);
  const provisional={};
  for(const [id,source] of pending)(provisional[source]??=[]).push(id);
  return {schema_version:'brep-instance-annotation-v1',part:state.data.part,part_sha256:state.data.part_sha256,
    num_faces:state.data.num_faces,semantic_labels:state.labels,instances:draftInstances().map(({instance_id,class_id,face_ids})=>({instance_id,class_id,face_ids})),
    ignored_face_ids:[...state.ignored].sort((a,b)=>a-b),unlabeled_face_ids:unlabeled,
    annotation_complete:unlabeled.length===0&&state.ignored.size===0,review_confirmed:review.confirmed,
    hole_subtypes:review.subtypes,thread_truth:review.threads,
    ...(pending.size?{provisional_face_sources:provisional}:{}),
    ...(review.exterior===null?{}:{confirmed_exterior_fastener_face_ids:[...review.exterior].sort((a,b)=>a-b)})};
}
function exportAnnotation(){
  if(state.data)download(annotationDocument(),state.data.part.replace(/\.(step|stp)$/i,'')+'.annotation.json');
}
function formatTimings(timings, reused) {
  const labels = {preprocessing_ms:'解析与感知',parse_ms:'STEP 解析',face_features_ms:'面特征',partition_ms:'实体分区',
    graph_ms:'拓扑构建',hole_evidence_ms:'孔几何探测',model_decode_ms:'查询识别',
    rule_measurement_ms:'规则测量',presentation_ms:'视图准备'};
  const prepStages = ['parse_ms','face_features_ms','partition_ms','graph_ms','hole_evidence_ms'];
  return Object.entries(timings || {}).filter(([key])=>!reused||!prepStages.includes(key))
    .map(([key,value]) => `${escapeHtml(labels[key] || key)} ${(value/1000).toFixed(2)}s`).join(' · ');
}
function setProfileRoute(data){
  if(!state.profileMode&&!data.profile_route)return;
  state.profileMode=true;
  const plate=data.model_variant==='plate';
  state.plateMode=plate;
  state.unifiedMode=!plate;
  state.taxonomy=plate?data.taxonomy:state.generalTaxonomy;
  document.title=$('workspace-title').textContent=plate?'轴向板件识别工作台':'轮廓复判工作台';
  $('encoding-stage-label').textContent=plate?'邻接拓扑':'拓扑编码';
  $('evidence-stage-label').textContent=plate?'复判证据':'证据与误差';
  $('model-tag').textContent='自动 · '+(plate?'板件 26 类':'通用 25 类')+' · '+(data.device||state.modelDevice);
  $('model-tag').title=data.ckpt;
  $('upload-gt').hidden=plate;
  if(plate){
    $('truth-file').value='';
    $('annotation-panel').hidden=true;
  }
  for(const option of $('candidate-family').options){
    if(['step','chamfer'].includes(option.value))option.hidden=plate;
  }
}
function profileDescription(route){
  if(!route)return '';
  if(route.branch==='plate'){
    return '单实体轴向板件识别到 '+escapeHtml(route.instance_count)+' 个实例，超出通用模型的 '+
      escapeHtml(route.query_capacity)+' 个位置，自动切换板件网络和独立词表。<br>';
  }
  const skipped=route.scopes.filter(entry=>entry.status!=='reviewed');
  return '轮廓与面关联网络复判。'+(skipped.length?
    '实体 '+skipped.map(row=>'#'+escapeHtml(row.solid_id+1)).join('、')+' 超过 '+escapeHtml(route.max_review_faces)+' 面，沿用综合候选。':'')+'<br>';
}
function acceptResult(data,keepTools=false){
  setProfileRoute(data);
  state.contacts=null;
  state.data=data;state.selected.clear();state.activeFace=null;state.labels=Array(data.num_faces).fill(null);state.members=Array(data.num_faces).fill(null);state.ignored=new Set();
  acceptCadChatCurrent();
  candidateDisplay.shared=graphCandidates(data);
  candidateDisplay.group=null;
  $('candidate-family').querySelector('[value="round"]').hidden=!candidateDisplay.shared?.candidates.some(r=>r.kind==='round');
  $('candidate-family').value='';
  const view=geometryView();
  candidateDisplay.layer=view?.suggested && view.candidates.length ? 'geometry':'query';
  candidateDisplay.selectedIndex=null;
  candidateDisplay.byFace.clear();
  (view?.candidates||[]).forEach((inst,index)=>inst.face_ids.forEach(id=>{
    if(!candidateDisplay.byFace.has(id))candidateDisplay.byFace.set(id,[]);
    candidateDisplay.byFace.get(id).push({inst,index});
  }));
  const truth=data.ground_truth;
  review.subtypes=truth?.hole_subtypes||[];review.threads=truth?.thread_truth||[];
  setProvisionalSources(truth?.provisional_face_sources);
  review.started=review.provisional.size>0;
  review.active=false;
  review.resumeFace=null;
  review.recognitionView=null;
  review.saveError='';
  $('provisional-source').value='';
  review.reviewedProvisional=new Set();
  review.dirty=false;
  review.exterior=truth?.confirmed_exterior_fastener_face_ids?new Set(truth.confirmed_exterior_fastener_face_ids):null;
  review.confirmed=truth?.review_confirmed===true&&!review.provisional.size;
  configureAssembly(data);
  if(data.ground_truth){
    state.labels=data.ground_truth.semantic_labels.map(v=>v===null||v<0?null:v);
    data.ground_truth.instances.forEach((instance,index)=>instance.face_ids.forEach(id=>state.members[id]=instance.instance_id??index));
    state.ignored=new Set(data.ground_truth.ignored_face_ids||[]);
  }
  const truthOption=$('result-source').querySelector('[value="truth"]');
  truthOption.disabled=!truth;
  truthOption.textContent=data.evaluation_status?'参考标注':'真值';
  $('result-source').querySelector('[value="prediction"]').disabled=Boolean(data.annotation_preview);
  const computationStages=['local','errors'];
  setStage('prediction');
  for(const button of $('stages').querySelectorAll('[data-stage]')){
    button.disabled=Boolean(data.annotation_preview&&computationStages.includes(button.dataset.stage));
  }
  for(const id of ['summary','feature-panel','face-panel','view-header','details-section','stages','render-controls',
    'reset-camera','screenshot','download-result'])$(id).hidden=false;
  if(!keepTools){
    for(const id of ['view-tools','face-panel','assembly-panel'])$(id).open=false;
    $('face-search').value='';
  }
  $('save-annotation').hidden=!data.annotation_queue;
  $('result-source').value=data.annotation_preview?'annotation':'prediction';
  $('annotation-id').value=Math.max(-1,...state.members.filter(x=>x!==null))+1;
  $('empty-view').hidden=true;
  const timings=formatTimings(data.timings, data.server_preprocessing_cache_hit);
  const scope = data.assembly_scope === 'solid' ? '逐实体' : '整装配';
  const subtypeStatus = data.capabilities?.enabled_subtype_ids?.length ? '含已校准孔子类'
    : data.capabilities?.trained_subtype_ids?.length ? '孔子类待校准' : '孔子类待监督';
  const description=profileDescription(data.profile_route)+(data.annotation_preview?'已加载三维网格与草稿，尚未运行模型识别'
    : state.unifiedMode
    ? `${scope}查询 · ${data.capabilities?.geometry_fusion?'已加载几何融合权重':'查询权重兼容模式'} · ${subtypeStatus}`
    : state.plateMode?'轴向板件 · 独立分面、神经网络续接与 26 类复判'
    : state.holeMode?'加工方法建议 · 孔特征小类'
    : data.instance_method==='semantic_connected_components'?'实例为语义连通分量基线。':`实例模型：${escapeHtml(data.model_variant)}`);
  const domain = data.capabilities?.training_source === 'parametric_box_and_cutters' ? ' · 参数化孔样本权重 · 实件待验' : '';
  const cacheNote = data.preview_cache_source === 'disk' ? ' · 已复用磁盘网格'
    : data.server_preprocessing_cache_hit ? ' · 已复用预处理' : '';
  const instanceCount=data.annotation_preview?draftInstances().length:data.instances.length;
  const instanceLabel=data.annotation_preview?'草稿实例':state.holeMode?'识别孔数':'实例 / 候选';
  $('summary').innerHTML=`<div class="summary-name">${escapeHtml(data.part)}</div><div class="summary-stats"><div><b>${data.num_faces}</b> <span>面</span></div><div><b id="${data.annotation_preview?'preview-instance-count':'summary-count'}">${instanceCount}</b> <span id="summary-count-label">${instanceLabel}</span></div><div><b>${((data.server_processing_ms??data.elapsed_ms)/1000).toFixed(2)}</b> <span>秒</span></div></div><details class="disclosure run-details"><summary>运行记录</summary><div class="summary-foot">${escapeHtml(data.ckpt)}<br>${description}${data.annotation_preview?'':domain}${cacheNote}<br>${timings}</div><a href="/static/experiments.html" target="_blank" rel="noopener">实验记录</a></details>`;
  const renderStart = performance.now();
  buildGeometry();refreshSelection();
  performance.clearMeasures('brep-view-setup');
  performance.measure('brep-view-setup', {start:renderStart,end:performance.now()});
  $('status').textContent=data.annotation_preview?'已打开草稿。可运行识别或进入复核。':'';
}
async function upload(file){
  if(queue.busy)return;
  if(!file||!file.name.toLowerCase().match(/\.(step|stp)$/)){$('status').textContent='请选择 STEP 文件。';return;}
  if(!allowDraftReplacement())return;
  setBusy(true);$('status').textContent=`正在分析 ${file.name}，较大零件需要更长时间…`;
  try{
    const body=new FormData();body.append('file',file);
    if(!state.holeMode && !state.plateMode && $('truth-file').files[0])body.append('ground_truth',$('truth-file').files[0]);
    const response=await fetch('/api/infer',{method:'POST',body});
    const data=await response.json();if(!response.ok||data.error)throw new Error(data.error||response.statusText);
    acceptResult(data);
    state.lastFile=file;state.queueId=null;
  }catch(error){$('status').textContent='分析失败：'+error.message;}finally{setBusy(false);}
}
function allowDraftReplacement(){
  return !review.dirty||window.confirm('当前草稿有尚未保存的修改。继续打开会替换当前视图中的草稿。');
}
function setBusy(value){
  queue.busy=value;
  ['drop','save-annotation','file','truth-file','annotation-comparison','assign-instance','mark-stock','mark-ignored','clear-annotation']
    .forEach(id=>$(id).disabled=value);
  updateQueueControls();
  renderAnnotationProgress();
}
async function loadQueue(importTruth=false, compareModel=false){
  const id=importTruth||compareModel?state.queueId:$('annotation-queue').value;
  if(queue.busy||!id||(!compareModel&&!allowDraftReplacement()))return;
  const previous=compareModel?{
    revision:state.data.annotation_queue.revision, selected:[...state.selected], activeFace:state.activeFace,
    solid:$('solid-filter').value, hideFasteners:$('hide-fasteners').checked, dirty:review.dirty,
    reviewedProvisional:new Set(review.reviewedProvisional), resumeFace:review.resumeFace,
    camera:camera&&controls?{position:camera.position.clone(),target:controls.target.clone(),near:camera.near,far:camera.far,center:[...center],extent}:null
  }:null;
  const comparing=compareModel?'正在运行识别，当前草稿会保留…'
    : queue.previewDefault?'正在打开零件与标注草稿…':'正在读取实际零件并生成阶段诊断…';
  setBusy(true);$('status').textContent=comparing;
  try{
    const request={id};
    if(compareModel)Object.assign(request,{preview_only:false,ground_truth:annotationDocument()});
    else if(importTruth&&$('truth-file').files[0])request.ground_truth=JSON.parse(await $('truth-file').files[0].text());
    else $('truth-file').value='';
    const response=await fetch('/api/annotation-queue/infer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(request)});
    const data=await response.json();if(!response.ok)throw Error(data.error||response.statusText);
    if(previous&&previous.revision!==undefined)data.annotation_queue.revision=previous.revision;
    acceptResult(data,compareModel);
    state.lastFile=null;state.queueId=id;
    if(previous){
      review.dirty=previous.dirty;review.reviewedProvisional=previous.reviewedProvisional;
      review.confirmed=request.ground_truth.review_confirmed;
      review.resumeFace=previous.resumeFace;
      $('result-source').value='prediction';
      if(!previous.solid||state.solidById.has(previous.solid))$('solid-filter').value=previous.solid;
      $('hide-fasteners').checked=previous.hideFasteners;
      state.selected=new Set(previous.selected);state.activeFace=previous.activeFace;
      if(previous.camera){
        const frame=previous.camera;
        center=frame.center;extent=frame.extent;
        world.position.set(...center.map(value=>-value));
        camera.position.copy(frame.position);
        camera.near=frame.near;camera.far=frame.far;
        camera.updateProjectionMatrix();
        controls.target.copy(frame.target);controls.update();
      }
      refreshAssemblyFilter();
    }
    if(compareModel)$('status').textContent='识别已完成，草稿保留。';
    else if(!importTruth)$('queue-panel').open=false;
  }catch(error){$('status').textContent='队列读取失败：'+error.message;}finally{setBusy(false);}
}
function updateQueueControls(){
  ['queue-search','queue-filter'].forEach(id=>$(id).disabled=queue.busy);
  const hasPart=Boolean($('annotation-queue').value);
  $('annotation-queue').disabled=queue.busy||!hasPart;
  $('open-queue').disabled=queue.busy||!hasPart;
}
const queueSearchText=value=>String(value??'').normalize('NFKC').toLowerCase();
function renderQueue(){
  const select=$('annotation-queue'), selected=select.value;
  const filter=$('queue-filter');
  filter.querySelector('[value="provisional"]').hidden=!queue.candidates.some(item=>Number.isFinite(item.provisional_faces));
  filter.querySelector('[value="placeholder"]').hidden=!queue.candidates.some(item=>Number.isFinite(item.background_placeholders));
  if(filter.selectedOptions[0]?.hidden)filter.value='all';
  const terms=queueSearchText($('queue-search').value).trim().split(/\s+/).filter(Boolean);
  const matches=queue.candidates.filter(item=>{
    if(filter.value==='reviewed'&&!item.review_confirmed)return false;
    if(filter.value==='unreviewed'&&item.review_confirmed)return false;
    if(filter.value==='provisional'&&!(item.provisional_faces>0))return false;
    if(filter.value==='placeholder'&&!(item.background_placeholders>0))return false;
    const name=queueSearchText(`${item.source} / ${item.filename}`);
    return terms.every(term=>name.includes(term));
  });
  const options=matches.map(item=>{
    const status=item.review_confirmed?'已复核':item.saved?'已有草稿':'待标注';
    const split=item.split==='dev'?'开发':'验收';
    const provisional=item.provisional_faces>0?` · 试标 ${item.provisional_faces}`:'';
    const placeholder=filter.value==='placeholder'?` · 占位 ${item.background_placeholders}`:'';
    return new Option(`[${status}] ${split} · ${item.source}/${item.filename} · ${item.num_faces} 面${provisional}${placeholder}`,item.id);
  });
  select.replaceChildren(...(options.length?options:[new Option('无匹配零件','')]));
  if(matches.some(item=>item.id===selected))select.value=selected;
  else if(matches.some(item=>item.id===state.queueId))select.value=state.queueId;
  $('queue-count').textContent=`显示 ${matches.length} / ${queue.candidates.length} 件 · 待复核 ${matches.filter(item=>!item.review_confirmed).length} 件`;
  updateQueueControls();
}
async function refreshQueue(){
  try{
    const response=await fetch('/api/annotation-queue');if(!response.ok)return;
    const data=await response.json();$('queue-panel').hidden=!data.candidates.length;
    queue.candidates=data.candidates.sort((a,b)=>Number(Boolean(a.review_confirmed))-Number(Boolean(b.review_confirmed)) ||
      (b.background_placeholders??0)-(a.background_placeholders??0) || (b.provisional_faces??0)-(a.provisional_faces??0));
    renderQueue();
  }catch(error){console.warn('标注队列暂不可用',error);}
}
async function loadReviewSchema(){
  try{
    const response=await fetch('/api/annotation-schema');if(!response.ok)return;
    review.schema=await response.json();
    $('annotation-review').hidden=false;
    renderAnnotationProgress();
    if(state.data)renderDetails();
  }catch(error){console.warn('专项标注暂不可用',error);}
}
async function saveQueueAnnotation(){
  if(queue.busy||!state.data?.annotation_queue)return;
  setBusy(true);
  try{
    const result=await persistQueueAnnotation();
    refreshSelection();
    const status=result.review_confirmed?'人工面标注复核已记录，几何家族仍需独立确认'
      :result.complete?'所有面已标注，等待人工复核确认':'当前为部分草稿，继续补齐未确认面';
    $('status').textContent=`已保存 ${result.filename}。${status}。`;
  }catch(error){$('status').textContent='保存失败：'+error.message;}finally{setBusy(false);}
}
async function persistQueueAnnotation(approved=[]){
  const entry=state.data.annotation_queue, pending=new Map(review.provisional);
  for(const id of approved)pending.delete(id);
  const request={id:entry.id,revision:entry.revision,ground_truth:annotationDocument(pending),
    reviewed_provisional_face_ids:[...new Set([...review.reviewedProvisional,...approved])]};
  const response=await fetch('/api/annotation-queue/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(request)});
  const result=await response.json();if(!response.ok)throw Error(result.error||response.statusText);
  entry.revision=result.revision;
  setProvisionalSources(result.provisional_face_sources);
  review.confirmed=result.review_confirmed===true;
  review.reviewedProvisional.clear();
  review.dirty=false;
  review.saveError='';
  const candidate=queue.candidates.find(item=>item.id===entry.id);
  if(candidate){
    Object.assign(candidate,{saved:true,review_confirmed:review.confirmed,provisional_faces:review.provisional.size,
      background_placeholders:(result.provisional_face_sources?.background_placeholder?.length??0)
        +(result.provisional_face_sources?.invalid_topology_placeholder?.length??0)});
    renderQueue();
  }
  return result;
}

$('drop').onclick=()=>$('file').click();$('file').onchange=()=>upload($('file').files[0]);
$('truth-file').onchange=()=>{if(state.lastFile)upload(state.lastFile);else if(state.queueId)loadQueue(true);};
$('open-queue').onclick=()=>loadQueue();$('save-annotation').onclick=saveQueueAnnotation;
$('annotation-comparison').onclick=()=>loadQueue(false,true);
$('toggle-review').onclick=()=>switchReviewMode();
$('edit-annotations').onclick=()=>switchReviewMode(true);
$('queue-search').oninput=renderQueue;
$('queue-search').onkeydown=event=>{
  if(event.key==='Enter'&&!event.isComposing&&!$('open-queue').disabled){event.preventDefault();loadQueue();}
};
$('queue-filter').onchange=renderQueue;
for(const id of ['provisional-source','provisional-unit'])$(id).onchange=()=>{
  const items=provisionalItems();
  focusProvisionalItem(items.find(item=>item.ids.includes(state.activeFace))??items[0]);
};
$('previous-provisional').onclick=()=>moveProvisionalItem(-1);
$('next-provisional').onclick=()=>moveProvisionalItem(1);
$('select-connected-provisional').onclick=selectConnectedProvisionalFaces;
$('approve-provisional').onclick=approveProvisional;
['dragenter','dragover'].forEach(type=>$('drop').addEventListener(type,e=>{e.preventDefault();$('drop').classList.add('hover');}));
['dragleave','drop'].forEach(type=>$('drop').addEventListener(type,e=>{e.preventDefault();$('drop').classList.remove('hover');}));
$('drop').addEventListener('drop',e=>{if(!$('drop').disabled)upload(e.dataTransfer.files[0]);});
$('stages').onclick=e=>{const button=e.target.closest('[data-stage]');if(!button||button.disabled)return;setStage(button.dataset.stage);if(state.data)refreshSelection();};
$('candidate-family').onchange=restoreCandidateSet;
$('highlight-candidates').onclick=restoreCandidateSet;
for(const [id,layer] of [['query-layer','query'],['geometry-layer','geometry']]){
  $(id).onclick=()=>{
    if(!canSwitchLayers())return;
    if(layer===candidateDisplay.layer){
      if(layer==='geometry'&&candidateDisplay.shared)restoreCandidateSet();
      return;
    }
    candidateDisplay.layer=layer;
    candidateDisplay.selectedIndex=null;
    state.selected.clear();state.activeFace=null;
    if(layer==='geometry'&&candidateDisplay.shared){
      $('candidate-family').value='';
      highlightCandidateSet();
    }
    refreshSelection();
  };
}
['color-mode','result-source','transparent-stock','isolate','clipping'].forEach(id=>$(id).onchange=()=>{$('clip-position').disabled=!$('clipping').checked;if(state.data)refreshSelection();});
$('clip-position').oninput=()=>{refreshScene();renderProvisionalNavigation();};
$('reset-camera').onclick=()=>{fitCamera();refreshScene();renderProvisionalNavigation();};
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
  cadChat.currentFocus.clear();
  state.selected = new Set(faces);
  state.activeFace = faces[0];
  if (state.stage !== 'prediction') document.querySelector('[data-stage="prediction"]').click();
  refreshSelection();
};
$('face-search').oninput=()=>{if(state.data)renderFaceList();};
$('face-panel').ontoggle=()=>{if(state.data&&$('face-panel').open)renderFaceList();};
$('face-list').onclick=e=>{const button=e.target.closest('[data-face]');if(button)selectFace(Number(button.dataset.face),e.shiftKey);};
function selectInstance(index){
  const instance=currentInstances()[index];
  if(!instance)return;
  cadChat.currentFocus.clear();
  candidateDisplay.group=null;
  candidateDisplay.selectedIndex=displayingCandidates()?index:null;
  const faces=instance.face_ids.filter(faceAllowed);
  state.selected=new Set(faces);state.activeFace=faces[0]??null;
  refreshSelection();
}
$('instance-list').onclick=e=>{const button=e.target.closest('[data-instance]');if(button)selectInstance(Number(button.dataset.instance));};
$('details').onclick=e=>{
  const contact=e.target.closest('[data-contact]');
  if(contact&&canSwitchLayers()){
    const group=state.data.plate_inspection.groups.find(g=>g.group_id===Number(contact.dataset.contact));
    if(!group)return;
    const rows=state.data.instances.filter(r=>group.instance_ids.includes(r.instance_id));
    const faces=new Set(rows.flatMap(r=>r.face_ids.filter(faceAllowed)));
    candidateDisplay.layer='query';
    candidateDisplay.selectedIndex=null;
    state.contacts={group_id:group.group_id,rows,faces};
    state.selected=faces;state.activeFace=null;
    cadChat.currentFocus.clear();
    refreshSelection();return;
  }
  const member=e.target.closest('[data-contact-instance]');
  if(member){selectInstance(Number(member.dataset.contactInstance));return;}
  const candidate=e.target.closest('[data-candidate]');
  if(candidate&&canSwitchLayers()){
    candidateDisplay.layer='geometry';$('candidate-family').value='';
    selectInstance(Number(candidate.dataset.candidate));return;
  }
  if(e.target.closest('[data-retry-face-geometry]')){
    faceGeometryRequests.get(state.data)?.delete(state.activeFace);
    refreshScene();renderDetails();
    return;
  }
  const button=e.target.closest('[data-similarity]');
  if(button){state.similarity=button.dataset.similarity;refreshScene();renderDetails();}
};
$('assign-instance').onclick=()=>annotate('instance');$('mark-stock').onclick=()=>annotate('stock');$('mark-ignored').onclick=()=>annotate('ignored');$('clear-annotation').onclick=()=>annotate('clear');$('export-annotation').onclick=exportAnnotation;
$('set-subtype').onclick=()=>recordReview('subtype');$('set-thread').onclick=()=>recordReview('thread');
$('add-reviewed-exterior').onclick=()=>updateExteriorReview('add');$('remove-reviewed-exterior').onclick=()=>updateExteriorReview('remove');
$('confirm-empty-exterior').onclick=()=>updateExteriorReview('empty');
$('annotation-review-confirmed').onchange=()=>{
  review.confirmed=$('annotation-review-confirmed').checked;
  review.dirty=true;
};
$('download-result').onclick=()=>{if(state.data)download(state.data,state.data.part+'.result.json');};
$('screenshot').onclick=()=>{
  if(!renderer||!state.data)return;
  renderer.render(scene,camera);
  let canvas=renderer.domElement, name=state.stage;
  if(canSwitchLayers()){
    const geometry=displayingCandidates(), source=candidateDisplay.shared?(geometry?'加工候选':'最终识别'):(geometry?'STEP 孔几何候选':'神经网络原始查询');
    const target=document.createElement('canvas'), scale=renderer.getPixelRatio(), bar=Math.ceil(32*scale);
    target.width=canvas.width;target.height=canvas.height+bar;
    const ctx=target.getContext('2d');
    ctx.fillStyle='#ffffff';ctx.fillRect(0,0,target.width,bar);
    ctx.fillStyle='#172b3c';ctx.font=`${14*scale}px "Microsoft YaHei", sans-serif`;
    ctx.textBaseline='middle';ctx.fillText(`${source} · 当前显示 ${listedInstances().length} 个${geometry?'候选':'实例'}`,10*scale,bar/2);
    ctx.drawImage(canvas,0,bar);
    canvas=target;name=geometry?'hole-geometry-candidates':'raw-query';
  }
  const link=document.createElement('a');
  link.href=canvas.toDataURL('image/png');link.download=state.data.part+'.'+name+'.png';link.click();
};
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
  state.generalTaxonomy=state.taxonomy=model.taxonomy;
  state.profileMode=model.checkpoint_profile==='profile_candidates_experimental';
  state.modelDevice=model.device;
  const checkpointLabel = model.checkpoint_profile === 'frozen_18000_candidate' ? '18k 冻结研究候选' : model.ckpt;
  $('model-tag').textContent=`${checkpointLabel} · ${model.model_variant} · ${model.device}`;
  $('model-tag').title=model.ckpt;
  $('agent-workspace-link').hidden = !model.agent_workspace;
  state.unifiedMode = model.model_variant === 'unified';
  state.plateMode = model.model_variant === 'plate';
  cadChat.enabled = Boolean(model.cad_chat?.enabled);
  cadChat.model = model.cad_chat?.model || '';
  updateCadChatControls();
  queue.previewDefault=Boolean(model.annotation_preview_default);
  if (state.unifiedMode) {
    $('workspace-title').textContent = '统一加工特征识别工作台';
    $('evidence-stage-label').textContent = '证据与误差';
    if(state.profileMode){
      document.title=$('workspace-title').textContent='轮廓复判工作台';
      $('empty-title').textContent='导入 STEP，查看实例和候选面集';
      $('model-tag').textContent='自动 · 通用与轴向板件 · '+model.device;
    }
  }
  if (model.model_variant === 'hole') {
    state.methods = model.methods;
    enableHoleMode();
  } else if (state.plateMode) {
    document.title = $('workspace-title').textContent = '轴向板件识别工作台';
    $('empty-title').textContent = '导入单实体板件，查看 26 类加工实例';
    $('encoding-stage-label').textContent = '邻接拓扑';
    $('evidence-stage-label').textContent = '复判证据';
    $('upload-gt').hidden = $('annotation-panel').hidden = true;
    for (const option of $('candidate-family').options) {
      if (['step','chamfer'].includes(option.value)) option.hidden = true;
    }
  } else {
    $('annotation-class').innerHTML=model.taxonomy.filter(c=>c.class_id!==24).map(c=>`<option value="${c.class_id}">${escapeHtml(c.cn)}</option>`).join('');
    refreshQueue();
    loadReviewSchema();
  }
  $('drop').disabled = false;
  $('file').disabled = false;
}).catch(error=>{$('model-tag').textContent='引擎连接失败：'+error.message;});
initCadChatHandlers();
init3D();
