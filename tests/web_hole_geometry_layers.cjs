// Run with node. Set PLAYWRIGHT_FROM_CODEX and BROWSER_EXECUTABLE for a local browser install.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require(process.env.PLAYWRIGHT_FROM_CODEX || 'playwright');
const web = path.join(__dirname, '..', 'web');

async function run() {
  const browser = await chromium.launch({headless:true, executablePath:process.env.BROWSER_EXECUTABLE,
    args:['--enable-unsafe-swiftshader']});
  try {
    const page = await browser.newPage({viewport:{width:1240,height:840}});
    const errors = [];
    page.on('pageerror', error=>errors.push(error.message));
    const taxonomy = JSON.parse(fs.readFileSync(path.join(web,'taxonomy.json'),'utf8').replace(/^\uFEFF/,''));
    const faces = [0,1,2].map(i=>({face_id:i,solid_id:i===2?1:0,centroid:[i,0,0],class_id:1,cn:'直通孔',conf:.9}));
    const mesh = faces.map(({face_id:i})=>({face_id:i,vertices:[[i,0,0],[i,.5,0],[i+.5,0,.5]],triangles:[[0,1,2]]}));
    const query = [{instance_id:0,solid_id:0,class_id:1,face_ids:[0,1]}, {instance_id:1,solid_id:1,class_id:1,face_ids:[2]}];
    const candidate = {candidate_id:4,solid_id:0,subtype_id:null,face_ids:[0],parameters:{depth_mm:14},
      evidence:{opening_count:1},query_overlaps:[{instance_id:0,class_id:1,iou:.5,intersection_faces:1}]};
    const view={candidates:[candidate],suggested:true,reason:'unresolved_round_hole_masks'};
    const queueId='a'.repeat(64);
    let comparedDraft;
    const reference = {semantic_labels:[24,1,24],instances:[{instance_id:3,class_id:1,face_ids:[1]}],
      provisional_face_sources:{visual_mesh_review:[1]}};
    const result = {part:'complex.step',num_faces:3,ckpt:'fixture',elapsed_ms:2,model_variant:'unified',
      mesh,per_face:faces,instances:query,ground_truth:reference,hole_crosswalk:[{status:'many_to_many',general_class_ids:[1]}],
      solids:[{solid_id:0,face_ids:[0,1],num_instances:1},{solid_id:1,face_ids:[2],num_instances:1}],
      diagnostics:{hole_geometry_view:view,faces:[{face_id:1,hole_rule_observation:{subtype:'孔系'}}],rule_geometry_summary:{}}};
    await page.route('https://workbench.test/**', async route=>{
      const url=new URL(route.request().url()).pathname;
      if(url==='/' || url.startsWith('/static/'))return route.fulfill({path:path.join(web,url==='/'?'index.html':url.slice(8))});
      if(url==='/api/model')return route.fulfill({json:{model_variant:'unified',taxonomy,device:'cpu',ckpt:'fixture'}});
      if(url==='/api/annotation-queue')return route.fulfill({json:{candidates:[{id:queueId,filename:'complex.step',source:'Jixia',num_faces:3}]}});
      if(url==='/api/annotation-queue/infer'){
        const request=route.request().postDataJSON(), preview=request.preview_only!==false;
        if(!preview)comparedDraft=request.ground_truth;
        return route.fulfill({json:{...result,annotation_preview:preview,annotation_queue:{id:queueId,revision:'original'},
          ground_truth:request.ground_truth||reference,instances:preview?[]:query,diagnostics:preview?{faces:[]}:result.diagnostics}});
      }
      if(url==='/api/annotation-schema')return route.fulfill({json:{compatible_subtypes:{},hole_subtypes:[],thread_statuses:{}}});
      if(url==='/api/infer')return route.fulfill({json:result});
      throw Error('Unexpected request '+url);
    });
    const el=id=>page.locator('#'+id);
    const pose=()=>page.evaluate(()=>[...camera.position.toArray(),...controls.target.toArray()]);
    const upload=async(name)=>{
      await el('file').setInputFiles({name,mimeType:'application/octet-stream',buffer:Buffer.from('fixture')});
      await page.waitForFunction(()=>state.data && !queue.busy);
    };
    await page.goto('https://workbench.test/');
    await page.waitForFunction(()=>!document.querySelector('#drop').disabled);
    await upload('complex.step');
    assert.equal(await el('geometry-layer').getAttribute('aria-pressed'),'true');
    assert.equal(await el('layer-note').innerText(),'查询孔掩码与几何孔道缺少一一对应，实例归属待核验。');
    assert.equal(await el('summary-count-label').innerText(),'几何候选');
    assert.deepEqual(await page.evaluate(()=>faceMeshes.map(m=>m.material.transparent)),[false,false,false]);
    await el('transparent-stock').check();
    assert.deepEqual(await page.evaluate(()=>faceMeshes.map(m=>m.material.transparent)),[false,true,true]);
    assert.equal(await el('instance-count').innerText(),'1');
    const originalPose=await pose();
    await page.locator('#instance-list button').first().click();
    assert.match(await el('details').innerText(),/14 mm/);
    assert.match(await el('details').innerText(),/查询 #0.*IoU 0.500/);
    await el('toggle-review').click();
    assert.equal(await el('recognition-layers').isHidden(),true);
    assert.equal(await page.evaluate(()=>currentSource()),'annotation');
    assert.deepEqual(await page.evaluate(()=>state.labels),[24,1,24]);
    await el('toggle-review').click();
    assert.equal(await el('geometry-layer').getAttribute('aria-pressed'),'true');
    assert.match(await el('detail-title').innerText(),/候选 #4/);
    await el('query-layer').click();
    assert.equal(await el('instance-count').innerText(),'2');
    assert.equal(await el('summary-count-label').innerText(),'查询实例');
    assert.deepEqual(await pose(),originalPose);
    assert.deepEqual(await page.evaluate(()=>state.data.instances),query);
    await el('geometry-layer').click();
    await page.locator('#assembly-panel > summary').click();
    await el('solid-filter').selectOption('1');
    assert.equal(await el('instance-count').innerText(),'0');
    await el('solid-filter').selectOption('');
    await page.locator('#view-tools > summary').click();
    const download=page.waitForEvent('download');
    await el('screenshot').click();
    assert.equal((await download).suggestedFilename(),'complex.step.hole-geometry-candidates.png');
    await page.locator('[data-stage="errors"]').click();
    assert.equal(await el('recognition-layers').isHidden(),true);
    assert.deepEqual(await page.evaluate(()=>[0,1,2].map(ruleFaceComparison())),['both','query','query']);
    await page.locator('[data-stage="prediction"]').click();
    await el('result-source').selectOption('truth');
    assert.equal(await el('recognition-layers').isHidden(),true);
    assert.match(await el('instance-list').innerText(),/实例 3/);
    await el('result-source').selectOption('prediction');
    assert.equal(await el('geometry-layer').getAttribute('aria-pressed'),'true');
    await page.locator('#queue-panel > summary').click();
    await el('open-queue').click();
    await page.waitForFunction(()=>state.data.annotation_preview&&!queue.busy);
    assert.equal(await el('recognition-layers').isHidden(),true);
    await el('annotation-comparison').click();
    await page.waitForFunction(()=>state.data.annotation_preview===false&&!queue.busy);
    assert.equal(await el('geometry-layer').getAttribute('aria-pressed'),'true');
    assert.deepEqual(comparedDraft.semantic_labels,reference.semantic_labels);
    assert.deepEqual(await page.evaluate(()=>state.data.annotation_queue.revision),'original');
    view.suggested=false;view.reason=null;view.candidates=[];
    await upload('regular.step');
    assert.equal(await el('query-layer').getAttribute('aria-pressed'),'true');
    await el('geometry-layer').click();
    assert.equal(await el('instance-count').innerText(),'0');
    assert.equal(await el('summary-count').innerText(),'0');
    assert.deepEqual(errors,[]);
    process.stdout.write('Hole geometry layer browser regression passed.\n');
  } finally {
    await browser.close();
  }
}
run().catch(error=>{console.error(error);process.exitCode=1;});
