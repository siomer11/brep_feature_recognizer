// Browser coverage for automatic vocabulary changes and actual mesh membership.
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const {chromium}=require(process.env.PLAYWRIGHT_FROM_CODEX||"playwright");
const root=path.join(__dirname,".."),web=path.join(root,"web");
const out=path.resolve(process.argv[2]||path.join(root,"outputs/candidate_profile_20261224/verification"));
const read=f=>JSON.parse(fs.readFileSync(f,"utf8").replace(/^\uFEFF/,""));
const checks=read(path.join(out,"checks.json")).parts;
const taxonomy=read(path.join(web,"taxonomy.json"));
async function run(){
  const browser=await chromium.launch({headless:true,executablePath:process.env.BROWSER_EXECUTABLE,
    args:["--enable-unsafe-swiftshader"]});
  try {
    const page=await browser.newPage({viewport:{width:1540,height:960}});
    const errors=[];
    page.on("pageerror",err=>errors.push(String(err)));
    let tag="general";
    const el=id=>page.locator("#"+id);
    const ready=async()=>{
      await page.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))));
      assert.deepEqual(errors,[]);
    };
    const shot=async n=>{await ready();await page.screenshot({path:path.join(out,"web_"+n+".png")});};
    await page.route("**/*",route=>{
      const url=new URL(route.request().url()),p=url.pathname;
      if(url.hostname!=="workbench.test")return route.abort();
      if(p==="/"||p.startsWith("/static/"))return route.fulfill({path:path.join(web,p==="/"?"index.html":p.slice(8))});
      if(p==="/api/model")return route.fulfill({json:{model_variant:"unified",taxonomy,device:"cpu",
        ckpt:"profile.pt",checkpoint_profile:"profile_candidates_experimental"}});
      if(p==="/api/infer")return route.fulfill({path:path.join(out,tag+".json"),contentType:"application/json"});
      if(p==="/api/annotation-queue")return route.fulfill({json:{candidates:[]}});
      return route.fulfill({status:404});
    });
    await page.goto("https://workbench.test/");
    await page.waitForFunction(()=>!document.querySelector("#drop").disabled);
    const load=async id=>{
      tag=id;
      const record=checks.find(x=>x.tag===tag);
      assert.ok(record);
      await el("file").setInputFiles({name:record.step,mimeType:"application/octet-stream",buffer:Buffer.from(id)});
      await page.waitForFunction(sha=>state.data?.part_sha256===sha&&!queue.busy,record.sha256);
      await ready();
      const plate=id==="plate";
      await el("view-tools").locator("summary").click();
      assert.equal(await el("edit-annotations").isVisible(),!plate);
      assert.equal(await el("upload-gt").isVisible(),!plate);
      await el("view-tools").locator("summary").click();
      assert.equal(await page.evaluate(()=>className(24)),plate?"腰形圆端腔":taxonomy[24].cn);
      assert.match(await el("model-tag").innerText(),plate?/26 类/:/25 类/);
      assert.equal(await el("candidate-family").locator('option[value="step"]').evaluate(x=>x.hidden),plate);
      return record;
    };
    for(const id of ["general","plate"]){
      const record=await load(id);
      const idx=await page.evaluate(()=>state.plateMode?
        state.data.instances.findIndex(r=>r.class_cn==="阶梯长圆通孔"):
        state.data.instances.findIndex(r=>r.profile_review?.decision==="split"));
      assert.notEqual(idx,-1);
      await page.evaluate(i=>selectInstance(i),idx);
      assert.match(await el("details").innerText(),id==="plate"?/网络续接/:/分开面对/);
      await shot(id+"_detail");
      if(id==="plate"){
        const group=await page.evaluate(()=>{
          const index=state.data.instances.findIndex(r=>r.plate_evidence.dimensions.cutaway_mm===3.6);
          selectInstance(index);
          const ids=state.data.instances[index].plate_evidence.connected_instance_ids;
          return state.data.instances.filter(r=>ids.includes(r.instance_id)).flatMap(r=>r.face_ids).sort((a,b)=>a-b);
        });
        const details=await el("details").innerText();
        for(const term of ["9.525 mm","5.925 mm","相交处缩短","1.6 mm"])assert.ok(details.includes(term),term);
        await shot("plate_port");
        await page.locator("[data-contact]").click();
        assert.deepEqual(await page.evaluate(()=>[...state.selected].sort((a,b)=>a-b)),group);
        assert.equal(await page.locator("[data-contact-instance]").count(),15);
        await shot("plate_contacts");
        await page.locator("[data-contact-instance]").first().click();
        assert.equal(await page.evaluate(()=>state.contacts),null);
      }
      await el("geometry-layer").click();
      assert.equal(await el("transparent-stock").isChecked(),true);
      const verify=async key=>{
        const expected=record.groups[key];
        const stats=await page.evaluate(()=>({
          selected:[...state.selected].sort((a,b)=>a-b),
          visible:faceMeshes.filter(m=>m.visible).map(m=>m.userData.faceId).sort((a,b)=>a-b),
          marked:faceMeshes.filter(m=>m.material.emissive.getHex()!==0).map(m=>m.userData.faceId).sort((a,b)=>a-b),
          summary:document.querySelector("#summary-count").textContent,
          selectedRows:document.querySelectorAll('#instance-list button[aria-pressed=true]').length,
          active:state.activeFace
        }));
        assert.deepEqual(stats.selected,expected.face_ids);
        assert.deepEqual(stats.marked,expected.face_ids);
        assert.equal(stats.selectedRows,expected.count);
        assert.equal(+stats.summary,expected.count);
        assert.equal(stats.active,null);
        assert.match(await el("details").innerText(),new RegExp(expected.face_count+" 张面"));
        if(id==="plate")assert.match(await el("details").innerText(),new RegExp(({all:146,hole:59,slot:72,pocket:15})[key]+" 个实例"));
        assert.ok(await el("highlight-candidates").isDisabled());
        return stats;
      };
      for(const key of Object.keys(record.groups)){
        if(key!=="all")await el("candidate-family").selectOption(key);
        await verify(key);
        await shot(id+"_"+key);
        await page.locator("#instance-list button").first().click();
        assert.equal(await el("highlight-candidates").isDisabled(),false);
        const focus=await page.evaluate(()=>[...state.selected]);
        assert.ok(focus.every(f=>record.groups[key].face_ids.includes(f)));
        await el("highlight-candidates").click();
        await verify(key);
        await el("isolate").evaluate(b=>b.click());
        assert.deepEqual((await verify(key)).visible,record.groups[key].face_ids);
        await el("isolate").evaluate(b=>b.click());
      }
      await el("candidate-family").selectOption("");
      await verify("all");
      await el("query-layer").click();
      assert.equal(await el("transparent-stock").isChecked(),false);
      assert.equal(await page.evaluate(()=>state.selected.size),0);
      assert.ok(!await el("candidate-family").isVisible());
    }
    await load("uncertain");
    await page.evaluate(()=>selectFace(20));
    assert.match(await el("details").innerText(),/前两类接近/);
    await shot("review");
    assert.deepEqual(errors,[]);
    console.log("Verified all candidate families, highlighted mesh faces, selection resets, evidence and plate round-trip.");
  } finally {await browser.close();}
}
run().catch(e=>{console.error(e);process.exitCode=1;});
