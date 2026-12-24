// Check the completely offline VP-01 report from its local file URL.
const assert=require("node:assert/strict");
const { chromium }=require(process.env.PLAYWRIGHT_FROM_CODEX || "playwright");
const path=require("node:path"),{pathToFileURL}=require("node:url");
const out=path.resolve(process.argv[2]||"outputs/vp01_20261223");
const extended=process.argv.includes("--records");
async function run(){
 const browser=await chromium.launch({headless:true,executablePath:process.env.BROWSER_EXECUTABLE});
 try {
  const page=await browser.newPage({viewport:{width:1540,height:960}});
  const errors=[];
  page.setDefaultTimeout(5000);
  page.on("pageerror",e=>{errors.push(e.message);console.error(String(e))});
  await page.route(/^https?:/,route=>{errors.push("Network request");return route.abort()});
  await page.goto(pathToFileURL(path.join(out,extended?"建模记录复核.html":"review.html")).href);
  const el=id=>page.locator("#"+id);
  const frame=()=>page.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))));
  const screen=async name=>{await frame();await page.screenshot({path:path.join(out,name+".png")})};
  const go=async n=>{await page.locator('[data-idx="'+(n-1)+'"]').click();await frame()};
  const op=async n=>{await page.locator('#list [data-op="'+n+'"]').click();await frame()};
  assert.deepEqual(errors,[]);
  assert.equal(await page.locator("#steps button").count(),extended?10:9);
  assert.equal(await page.locator("#list button").count(),146);
  await screen("review");
  if(extended){
    assert.match(await el("detail").innerText(),/391 项完整匹配/);
    for (const [mode,n] of [["recess",6],["partial_endpoint",12],["gauge",7],["",146]]){
      await el("errors").selectOption(mode);
      assert.equal(await page.locator("#list button").count(),n);
    }
    await op(41);
    assert.match(await el("detail").innerText(),/剩余壁高 5\.925/);
    assert.match(await el("detail").innerText(),/圆形浅腔/);
    await page.locator("#detail .measure").scrollIntoViewIfNeeded();
    await screen("review_port");
    await page.locator('#detail .measure [data-op="27"]').first().click();
    assert.match(await el("detail").innerText(),/圆形浅腔/);
    await op(28);
    assert.match(await el("detail").innerText(),/部分可见/);
    await screen("review_partial");
    await el("clear").click();
    await page.evaluate(()=>window.scrollTo(0,0));
  }
  await page.locator('[data-mode="error"]').click();
  for(let n=1;n<=(extended?10:9);n++){
    await go(n);
    const both=await page.evaluate(()=>picks.map(a=>new Set(a).size));
    assert.ok(both.every(k=>k>60));
  }
  await go(4);
  await op(19);
  assert.equal(await page.locator("[data-pred]").count(),4);
  await page.locator("[data-pred]").last().click();
  await el("compare").selectOption("before");
  await go(5);
  assert.match(await el("detail").innerText(),/1\.000/);
  await screen("review_grid");
  await page.keyboard.press("ArrowRight");
  await el("clear").click();
  await el("errors").selectOption("diff");
  assert.equal(await page.locator("#list button").count(),86);
  await go(7);
  assert.equal(await page.locator("#list button").count(),6);
  await op(56);
  await el("isolate").click();
  await go(8);
  assert.match(await el("detail").innerText(),/长圆环槽/);
  await screen("review_bridge");
  await el("clear").click();
  await el("errors").selectOption("");
  await el("search").fill("面 188");
  assert.equal(await page.locator("#list button").count(),1);
  await page.locator("#list button").click();
  assert.match(await el("detail").innerText(),/阶梯长圆通孔/);
  await el("compare").selectOption("truth");
  await go(9);
  assert.match(await el("detail").innerText(),/续接分数/);
  await screen("review_slot_hole");
  await el("clear").click();await el("search").fill("");
  await el("compare").selectOption("sides");
  await el("flip").click();
  await frame();
  assert.match(await el("caption0").innerText(),/背面/);
  const target=await page.evaluate(()=>{
    const c=document.getElementById("canvas0"),r=c.getBoundingClientRect();
    const i=picks[0].findIndex(f=>f>=0&&owners[f]===68);
    return [r.left+(i%c.width+.4)*r.width/c.width,r.top+(Math.floor(i/c.width)+.4)*r.height/c.height];
  });
  await page.mouse.click(...target);
  assert.match(await el("detail").innerText(),/留岛背腔/);
  await page.setViewportSize({width:390,height:844});await frame();
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),390);
  assert.deepEqual(errors,[]);
  console.log(extended?10:9,"stages, 146 operations, 4 grid fragments, evidence, clipping, picking and mobile layout passed.");
 }finally{await browser.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1;});
