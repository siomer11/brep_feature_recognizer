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
    const referenceId='b'.repeat(64);
    let comparedDraft, blindQueue=false;
    const reference = {semantic_labels:[24,1,24],instances:[{instance_id:3,class_id:1,face_ids:[1]}],
      provisional_face_sources:{visual_mesh_review:[1]}};
    const result = {part:'complex.step',num_faces:3,ckpt:'fixture',elapsed_ms:2,model_variant:'unified',
      provenance:{part_sha256:queueId},cad_chat_snapshot_id:'current',
      mesh,per_face:faces,instances:query,ground_truth:reference,hole_crosswalk:[{status:'many_to_many',general_class_ids:[1]}],
      solids:[{solid_id:0,face_ids:[0,1],num_instances:1},{solid_id:1,face_ids:[2],num_instances:1}],
      diagnostics:{hole_geometry_view:view,faces:[{face_id:1,hole_rule_observation:{subtype:'孔系'}}],rule_geometry_summary:{}}};
    await page.route('https://workbench.test/**', async route=>{
      const url=new URL(route.request().url()).pathname;
      if(url==='/' || url.startsWith('/static/'))return route.fulfill({path:path.join(web,url==='/'?'index.html':url.slice(8))});
      if(url==='/api/model')return route.fulfill({json:{model_variant:'unified',taxonomy,device:'cpu',ckpt:'fixture',
        cad_chat:{enabled:true,model:'qwen3:8b-q4_K_M'}}});
      if(url==='/api/annotation-queue')return route.fulfill({json:{candidates:[{id:queueId,filename:'complex.step',source:'Jixia',num_faces:3}]}});
      if(url==='/api/annotation-queue/infer'){
        const request=route.request().postDataJSON(), preview=request.preview_only!==false;
        if(!preview)comparedDraft=request.ground_truth;
        return route.fulfill({json:{...result,annotation_preview:preview,annotation_queue:{id:queueId,revision:'original',blind_review:blindQueue},
          ground_truth:request.ground_truth||reference,instances:preview?[]:query,diagnostics:preview?{faces:[]}:result.diagnostics}});
      }
      if(url==='/api/annotation-schema')return route.fulfill({json:{compatible_subtypes:{},hole_subtypes:[],thread_statuses:{}}});
      if(url==='/api/infer'){
        if(route.request().postData().includes('filename="reference.step"')){
          return route.fulfill({json:{...result,part:'reference.step',cad_chat_snapshot_id:'reference',provenance:{part_sha256:referenceId}}});
        }
        return route.fulfill({json:result});
      }
      if(url==='/api/cad-chat'){
        const request=route.request().postDataJSON();
        assert.equal(request.snapshot_id,'current');
        assert.equal(request.reference_snapshot_id,'reference');
        if(request.question==='这个孔呢？'){
          assert.equal(request.conversation_id,'chat');
          assert.deepEqual(request.selected_face_ids,[0]);
        }
        if(request.question==='再次查看'){
          assert.equal(request.conversation_id,'chat');
          return route.fulfill({status:409,json:{code:'conversation_expired',error:'对话上下文已失效，请指明特征。'}});
        }
        if(request.question==='等待模型'){
          return route.fulfill({status:503,json:{code:'planner_unavailable',error:'本地 Ollama 未连通。'}});
        }
        const scopedCitations=[
          {id:'current:geometry:4',scope:'current',feature_id:'geometry:4',part_sha256:queueId,face_ids:[0],source:'geometry',label:'孔道'},
          {id:'reference:geometry:4',scope:'reference',feature_id:'geometry:4',part_sha256:referenceId,face_ids:[1],source:'geometry',label:'孔道'},
        ];
        if(request.question==='统计通用类别 1'){
          return route.fulfill({json:{snapshot_id:'current',reference_snapshot_id:'reference',conversation_id:'chat',
            status:'ok',action:'find',answer:'共 2 组。',focus_face_ids:[],citations:scopedCitations.slice(0,1),
            facts:{source:'query',count:2,matched_face_ids:[0,1,2]}}});
        }
        const local = request.question!=='这个孔呢？';
        const citations = [...scopedCitations,{id:'reference:wrong',scope:'reference',feature_id:'geometry:5',
          part_sha256:queueId,face_ids:[1],source:'geometry',label:'错件证据'}];
        const facts = {features:[{...scopedCitations[0], parameters:{depth_mm:14}, evidence:{},
          relations:[{id:'relation:0',type:'opens_into',verified:true,target:'geometry:5',target_face_ids:[1],
            evidence:{transition_face_ids:[2]}}]}]};
        return route.fulfill({json:{snapshot_id:'current',reference_snapshot_id:'reference',conversation_id:'chat',
          status:'ok',action:'compare',answer:'轴向深度差 2 mm。',focus_face_ids:[0],citations,facts,
          plan:{action:'unguarded_fixture'},explanation:{mode:local?'local_model':'grounded',model:'qwen3:8b-q4_K_M',paragraphs:[
            {text:local?'两处孔道都有可对照的轴向测量。':'当前孔有几何测量。',citation_ids:scopedCitations.map(item=>item.id)},
            {text:'未知引用的句子',citation_ids:['current:missing']},
            {text:'跨错件引用的句子',citation_ids:['current:geometry:4','reference:wrong']},
          ]}}});
      }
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
    await el('open-cad-chat').click();
    assert.match(await el('cad-chat-provider').innerText(),/已配置本地模型.*qwen3/);
    assert.equal(await page.getByRole('button',{name:'查找对照件中的相似特征'}).count(),0);
    await page.getByRole('button',{name:'判断孔道连通'}).click();
    assert.match(await el('cad-chat-question').inputValue(),/开口、过渡面和孔壁/);
    assert.match(await el('cad-chat-status').innerText(),/请先在三维视图选中特征/);
    await el('cad-reference-file').setInputFiles({name:'reference.step',mimeType:'application/octet-stream',buffer:Buffer.from('ref fixture')});
    await page.waitForFunction(()=>cadChat.reference && !cadChat.referenceBusy);
    assert.equal(await el('cad-reference-name').innerText(),'对照件 · reference.step');
    assert.equal(await page.locator('#cad-reference-viewport canvas').count(),1);
    await page.getByRole('button',{name:'查找对照件中的相似特征'}).click();
    assert.match(await el('cad-chat-question').inputValue(),/在对照件里找与当前选中特征最相似/);
    await page.getByRole('button',{name:'对比两件特征尺寸'}).click();
    assert.equal(await el('cad-chat-question').evaluate(input=>input.value.slice(input.selectionStart,input.selectionEnd)), '【特征编号】');
    await el('cad-chat-question').fill('比较这两个孔');
    await el('send-cad-chat').click();
    await page.waitForFunction(()=>cadChat.turns.length===1);
    assert.match(await el('cad-chat-log').innerText(),/轴向深度差 2 mm/);
    assert.match(await el('cad-chat-provider').innerText(),/本地模型已解读/);
    assert.match(await el('cad-chat-log').innerText(),/本地模型解读.*qwen3/);
    assert.match(await el('cad-chat-log').innerText(),/两处孔道都有可对照的轴向测量/);
    assert.doesNotMatch(await el('cad-chat-log').innerText(),/未知引用|错件引用|unguarded_fixture/);
    assert.deepEqual(await page.evaluate(()=>[...cadChat.currentFocus]),[0]);
    assert.deepEqual(await page.evaluate(()=>[...state.selected]),[]);
    await page.getByRole('button',{name:'对照 · 孔道 geometry:4'}).click();
    assert.match(await el('cad-chat-status').innerText(),/对照件/);
    await page.getByText('尺寸与判定证据',{exact:true}).click();
    await page.getByRole('button',{name:'当前 · 开口连通 relation:0'}).click();
    assert.deepEqual(await page.evaluate(()=>[...cadChat.currentFocus]),[1,2]);
    await page.getByRole('button',{name:'当前 · 孔道 geometry:4'}).click();
    await el('cad-chat-question').fill('这个孔呢？');
    await el('send-cad-chat').click();
    await page.waitForFunction(()=>cadChat.turns.length===2);
    assert.match(await el('cad-chat-provider').innerText(),/本轮已返回工艺证据/);
    assert.match(await el('cad-chat-log').innerText(),/工艺证据说明/);
    await el('cad-chat-question').fill('再次查看');
    await el('send-cad-chat').click();
    await page.waitForFunction(()=>document.querySelector('#cad-chat-status').hasAttribute('data-error'));
    assert.match(await el('cad-chat-status').innerText(),/上下文已失效/);
    assert.equal(await page.evaluate(()=>cadChat.conversationId),null);
    assert.equal(await el('cad-chat-question').inputValue(),'再次查看');
    const report=page.waitForEvent('download');
    await el('export-cad-chat').click();
    const downloaded=await report;
    assert.equal(downloaded.suggestedFilename(),'complex.step.cad-chat.json');
    const reportData=JSON.parse(fs.readFileSync(await downloaded.path(),'utf8'));
    assert.equal(reportData.turns.length,2);
    assert.equal(reportData.current_part.sha256,queueId);
    assert.equal(reportData.reference_part.sha256,referenceId);
    assert.equal(reportData.turns[1].response.citations[1].part_sha256,referenceId);
    assert.equal(reportData.turns[0].response.citations.length,2);
    assert.equal(reportData.turns[0].response.explanation.paragraphs.length,1);
    assert.equal(reportData.turns[0].response.plan,undefined);
    await el('cad-chat-question').fill('等待模型');
    await el('send-cad-chat').click();
    await page.waitForFunction(()=>document.querySelector('#cad-chat-provider').dataset.state==='unavailable');
    assert.match(await el('cad-chat-provider').innerText(),/本地模型暂不可用/);
    assert.match(await el('cad-chat-log').innerText(),/轴向深度差 2 mm/);
    await el('cad-chat-question').fill('统计通用类别 1');
    await el('send-cad-chat').click();
    await page.getByRole('button',{name:'高亮全部 3 个匹配面'}).click();
    assert.deepEqual(await page.evaluate(()=>[...cadChat.currentFocus]),[0,1,2]);
    await el('clear-cad-reference').click();
    await el('close-cad-chat').click();
    assert.deepEqual(await pose(),originalPose);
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
    blindQueue=true;
    if(!await el('open-queue').isVisible())await page.locator('#queue-panel > summary').click();
    await el('open-queue').click();
    await page.waitForFunction(()=>state.data.annotation_preview&&state.data.annotation_queue.blind_review&&!queue.busy);
    assert.equal(await el('annotation-comparison').isHidden(),true);
    view.suggested=false;view.reason=null;view.candidates=[];
    await upload('regular.step');
    assert.equal(await el('query-layer').getAttribute('aria-pressed'),'true');
    await el('geometry-layer').click();
    assert.equal(await el('instance-count').innerText(),'0');
    assert.equal(await el('summary-count').innerText(),'0');
    view.candidates=[candidate];
    view.alignment={candidate_count:1,matched_count:0,matched_candidate_ids:[]};
    await upload('mixed.step');
    assert.equal(await el('query-layer').getAttribute('aria-pressed'),'true');
    assert.match(await el('layer-note').innerText(),/一一对应 0\/1 组/);
    assert.notEqual(await el('layer-note').getAttribute('data-conflict'),null);
    assert.deepEqual(errors,[]);
    process.stdout.write('Hole geometry layer browser regression passed.\n');
  } finally {
    await browser.close();
  }
}
run().catch(error=>{console.error(error);process.exitCode=1;});
