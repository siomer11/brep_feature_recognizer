// Headless regression for the shared candidate graph without hole diagnostics.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {chromium}=require(process.env.PLAYWRIGHT_FROM_CODEX || 'playwright');
const web=path.join(__dirname,'..','web');
async function run(){
  const browser=await chromium.launch({headless:true,executablePath:process.env.BROWSER_EXECUTABLE,
    args:['--enable-unsafe-swiftshader']});
  try {
    const page=await browser.newPage({viewport:{width:1350,height:840}});
    const errors=[];
    page.on('pageerror',e=>errors.push(String(e)));
    const taxonomy=JSON.parse(fs.readFileSync(path.join(web,'taxonomy.json'),'utf8').replace(/^\uFEFF/,''));
    const initial=[{label:'三角盲阶梯',face_ids:[0,1,2],class_id:20}];
    const final=[{instance_id:0,solid_id:0,class_id:0,label:'倒角',face_ids:[0],iou:1,intersection_faces:1},
      {instance_id:1,solid_id:0,class_id:20,label:'三角盲阶梯',face_ids:[1,2],iou:1,intersection_faces:2}];
    const features=final.map((r,i)=>({...r,id:'candidate:'+i,source:'candidate',kind:i?'step':'chamfer',
      category_id:r.class_id,parameters:{},face_ids:i?[0,1,2]:[0],
      evidence:{initial,final:i?final:[r],decision:'拆分实例',support_faces:[1,2]}}));
    const per_face=[0,1,2].map(i=>({face_id:i,solid_id:0,centroid:[i,0,0],class_id:i?20:0,conf:.99}));
    const mesh=per_face.map(({face_id:i})=>({face_id:i,vertices:[[i,0,0],[i,.5,0],[i+.5,0,.5]],triangles:[[0,1,2]]}));
    const result={part:'overlap.step',num_faces:3,ckpt:'fixture',elapsed_ms:2,model_variant:'unified',
      features,mesh,per_face,instances:final,feature_candidates:features,
      semantic_graph:{features,active_source:'query'},solids:[{solid_id:0,face_ids:[0,1,2],num_instances:2}]};
    await page.route('https://workbench.test/**',route=>{
      const url=new URL(route.request().url()).pathname;
      if(url==='/'||url.startsWith('/static/'))return route.fulfill({path:path.join(web,url==='/'?'index.html':url.slice(8))});
      if(url==='/api/model')return route.fulfill({json:{model_variant:'unified',taxonomy,device:'cpu',ckpt:'fixture'}});
      if(url==='/api/annotation-queue')return route.fulfill({json:{candidates:[]}});
      if(url==='/api/infer')return route.fulfill({json:result});
      return route.fulfill({status:404});
    });
    const el=id=>page.locator('#'+id);
    await page.goto('https://workbench.test/');
    await page.waitForFunction(()=>!document.querySelector('#drop').disabled);
    await el('file').setInputFiles({name:'overlap.step',mimeType:'application/octet-stream',buffer:Buffer.from('fixture')});
    await page.waitForFunction(()=>state.data && !queue.busy);
    await el('geometry-layer').click();
    assert.equal(await el('instance-count').innerText(),'2');
    await el('candidate-family').selectOption('chamfer');
    assert.equal(await el('instance-count').innerText(),'1');
    await page.locator('#instance-list button').first().click();
    assert.match(await el('details').innerText(),/初判.*三角盲阶梯/);
    assert.match(await el('details').innerText(),/复判.*倒角/);
    await page.locator('[data-candidate="1"]').click();
    assert.deepEqual(await page.evaluate(()=>[...state.selected]),[0,1,2]);
    await el('query-layer').click();
    assert.equal(await el('instance-count').innerText(),'2');
    assert.deepEqual(errors,[]);
    console.log("Feature candidate switching passed");
  } finally {await browser.close();}
}
run().catch(e=>{console.error(e);process.exitCode=1;});
