// Browser replay of the actual /api/infer payload, including canonical STEP mesh.
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const { chromium }=require(process.env.PLAYWRIGHT_FROM_CODEX || "playwright");
const base=path.join(__dirname,"..");
const out=path.resolve(process.argv[2]||path.join(base,"outputs","vp01_20261223"));
async function run(){
  const data=JSON.parse(fs.readFileSync(path.join(out,"web_reply.json"),"utf8"));
  const browser=await chromium.launch({headless:true,executablePath:process.env.BROWSER_EXECUTABLE,
      args:["--enable-unsafe-swiftshader"]});
  try {
    const page=await browser.newPage({viewport:{width:1540,height:960}});
    const errors=[];
    page.on("pageerror",e=>errors.push(String(e)));
    page.on("console",m=>{if(m.type()==="error")console.error(m.text().slice(0,200));});
    await page.route("**/*",route=>{
      const url=new URL(route.request().url());
      if(url.hostname!=="workbench.test")return route.abort();
      const p=url.pathname;
      if(p==="/"||p.startsWith("/static/"))return route.fulfill({path:path.join(base,"web",p==="/"?"index.html":p.slice(8))});
      if(p==="/api/model")return route.fulfill({json:{model_variant:"plate",taxonomy:data.taxonomy,device:"cpu",ckpt:data.ckpt}});
      if(p==="/api/infer")return route.fulfill({json:data});
      return route.fulfill({status:404});
    });
    const el=id=>page.locator("#"+id);
    await page.goto("https://workbench.test/");
    await page.waitForFunction(()=>!document.querySelector("#drop").disabled);
    await el("file").setInputFiles(path.join(base,"data","VP-01","VP-01.step"));
    await page.waitForFunction(()=>state.data&&!queue.busy);
    if(errors.length)throw Error(errors.join(" "));
    assert.ok(!await el("edit-annotations").isVisible());
    assert.match(await el("workspace-title").innerText(),/轴向板件/);
    assert.equal(await el("instance-count").innerText(),"146");
    const idx=data.instances.findIndex(r=>r.class_cn==="阶梯长圆通孔");
    await page.evaluate(i=>selectInstance(i),idx);
    assert.match(await el("details").innerText(),/网络续接/);
    assert.match(await el("details").innerText(),/轴向跨度/);
    assert.deepEqual(await page.evaluate(()=>[...state.selected]),data.instances[idx].face_ids);
    await page.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))));
    await page.screenshot({path:path.join(out,"web_plate.png")});
    await el("geometry-layer").click();
    assert.equal(await el("instance-count").innerText(),"214");
    await el("candidate-family").selectOption("slot");
    const slots=data.feature_candidates.filter(x=>x.kind==="slot");
    assert.equal(await el("instance-count").innerText(),String(slots.length));
    await page.locator("#instance-list button").first().click();
    assert.match(await el("details").innerText(),/片段轴向跨度/);
    await page.screenshot({path:path.join(out,"web_patches.png")});
    await el("query-layer").click();
    assert.equal(await el("instance-count").innerText(),"146");
    assert.equal(await page.evaluate(()=>className(24)),"腰形圆端腔");
    assert.equal(await page.evaluate(()=>className(26)),"板坯");
    await page.locator("#view-tools summary").click();
    for(const stage of ["geometry","local","encoding","errors","prediction"]){
      await page.locator('[data-stage="'+stage+'"]').first().click();
    }
    assert.deepEqual(errors,[]);
    console.log("Plate classes, patch links, mesh and stage switching passed.");
  } finally {await browser.close();}
}
run().catch(e=>{console.error(e);process.exitCode=1;});
