// Run python scripts/build_flow_guide.py before this offline browser test.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const crypto = require('node:crypto');
const path = require('node:path');
const {fileURLToPath, pathToFileURL} = require('node:url');
const {chromium} = require(process.env.PLAYWRIGHT_FROM_CODEX || 'playwright');
const root = path.join(__dirname, '..');

async function check(browser, file, portable) {
  const page = await browser.newPage({offline:true, reducedMotion:'reduce', viewport:{width:1440,height:940}});
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('requestfailed', req => errors.push(req.url().slice(0,120)));
  page.setDefaultTimeout(4500);
  const url = pathToFileURL(path.join(root,file)).href;
  await page.goto(url);
  const click = (sel,i=0) => page.locator(sel).nth(i).click();
  const txt = sel => page.locator(sel).innerText();
  async function download(sel) {
    const [item] = await Promise.all([page.waitForEvent('download'),click(sel)]);
    return fs.readFileSync(await item.path());
  }
  assert.equal(await page.locator('#tour img').evaluate(el=>el.naturalWidth),1376);
  if(portable) assert.equal(await page.locator('script[src],link[rel="stylesheet"],img:not([src^="data:"])').count(),0);
  const step = await download('[data-download="step"]');
  assert.deepEqual(step,fs.readFileSync(path.join(root,'data/synthetic_steps/part_033.step')));
  for(const i of [1,2,0]) await click('#heroMode button',i);
  await click('#quickNext');
  for(const i of [1,2,0]) {
    await click('#runModes button',i);
    assert.match(await txt('#stepPanel pre'),[/web_25class.py$/,/--model-variant hole/,/step_ownership.pt/][i]);
  }
  await click('#quickNext');
  await click('#findUI');
  for(let i=0;i<5;i++){
    await click('#tourSteps button',i);
    assert.ok(await page.locator('#focusBox').evaluate(el=>el.offsetWidth>0));
  }
  await click('#quickNext');
  assert.match(await txt('#stepPanel pre'),/--mesh/);
  const json = JSON.parse(await download('#stepPanel [data-download="json"]'));
  assert.equal(json.part_sha256,crypto.createHash('sha256').update(step).digest('hex'));
  assert.deepEqual(json.semantic_graph.features.map(x=>x.face_ids),[[7],[6,7,8]]);
  const files = new Set(await page.locator('[data-copy]').evaluateAll(els=>els.map(e=>e.dataset.copy)));
  for(let i=0;i<7;i++){
    await click('#rail a',i);
    await page.waitForSelector('#stageList button[data-value="'+i+'"][aria-pressed=true]');
    files.add(await page.locator('#lesson [data-copy]').getAttribute('data-copy'));
    if(i<3)for(const j of [0,2,1])await click('#nodeButtons button',j);
    if(i===3)for(const j of [1,2,0])await click('#hopModes button',j);
  }
  for(const name of files)assert.ok(fs.existsSync(path.join(root,name)),name);
  const links=await page.locator('#more a').evaluateAll(els=>els.map(e=>e.href));
  assert.equal(links.length,portable?0:5);
  for(const href of links)assert.ok(fs.existsSync(fileURLToPath(href)),href);
  await click('#rail a',6);
  await page.waitForFunction(()=>Math.abs(document.querySelector('#pipeline').getBoundingClientRect().top)<130);
  await click('#stagePrev');
  await page.waitForSelector('#stageList button[data-value="5"][aria-pressed=true]');
  await click('#stageList button',1);
  assert.equal(new URL(page.url()).hash,'#stage-2');
  await click('#stageNext');
  await page.waitForSelector('#stageList button[data-value="2"][aria-pressed=true]');
  await click('#pipeline summary');
  const numbers = [];
  for(let i=0;i<5;i++){
    await click('#families button',i);
    numbers.push(...await page.locator('#classList b').evaluateAll(els=>els.map(e=>Number(e.textContent))));
  }
  assert.deepEqual(numbers.sort((a,b)=>a-b),Array.from({length:25},(_,i)=>i));
  const canvas = page.locator('#partViewer canvas');
  await canvas.scrollIntoViewIfNeeded();
  await canvas.click();
  assert.match(await txt('#faceNote'),/再次点选/);
  await click('#resetCam');
  await page.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r()))));
  const initial = await canvas.evaluate(el=>el.toDataURL());
  await canvas.press('ArrowRight');
  await page.waitForFunction(image=>document.querySelector('#partViewer canvas').toDataURL()!==image,initial);
  for(let i=0;i<3;i++){
    await click('#caseTabs button',i);
    for(let j=0;j<2;j++){
      await click('#caseMode button',j);
      assert.equal(await page.locator('.partGroup').count(),[[1,1],[1,2],[2,1]][i][j]);
      assert.equal(await page.locator('.faceBtns button').count(),[[1,3],[3,3],[5,5]][i][j]);
      await click('.faceBtns button');
      assert.match(await txt('#faceNote'),/再次点选/);
      await click('#resetCam');
    }
    await click('#isolate');
  }
  await click('#iouInput button');
  assert.match(await txt('#iouResult'),/100.0%/);
  await click('#iouInput button',2);
  assert.match(await txt('#iouResult'),/50.0%/);
  assert.equal(await page.locator('.mapRow').count(),19);
  await page.fill('#codeSearch','GAT');
  assert.equal(await page.locator('.mapRow').count(),1);
  await page.fill('#codeSearch','');
  await click('#openGloss');
  await page.fill('#glossSearch','Query');
  assert.match(await txt('#terms'),/实例查询/);
  await click('#closeGloss');
  for(const choice of [1,0,1]){
    await click('[data-answer]',choice);
    assert.match(await txt('#feedback'),/答对了/);
    await click('.nextQ');
  }
  await page.evaluate(()=>document.querySelectorAll('details').forEach(el=>el.open=true));
  for(const width of [1440,1024,851,768,590,390,375,320]){
    await page.setViewportSize({width,height:900});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth &&
      [...document.querySelectorAll('nav,.lab,.cmd,.mapRow,.caseTabs,.seg')].every(e=>e.scrollWidth<=e.clientWidth+1)),String(width));
  }
  assert.deepEqual(errors,[]);
  await page.close();
  console.log('Passed',file,files.size,'source paths');
}

(async()=>{
  const browser=await chromium.launch({executablePath:process.env.BROWSER_EXECUTABLE,headless:true});
  try{
    await check(browser,'docs/原理学习网站/项目全流程图解.html',false);
    await check(browser,'outputs/learn_brep/项目全流程图解_离线版.html',true);
  }finally{await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1});
