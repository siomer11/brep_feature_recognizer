// Validate a generated, self-contained candidate report without a server.
const assert=require('node:assert/strict');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.PLAYWRIGHT_FROM_CODEX || 'playwright');

async function run(){
  const browser=await chromium.launch({headless:true,executablePath:process.env.BROWSER_EXECUTABLE,
    args:['--enable-unsafe-swiftshader']});
  try {
    const page=await browser.newPage({viewport:{width:1360,height:840}});
    const errors=[];
    page.on('pageerror',err=>errors.push(String(err)));
    const root=process.argv[2]||'outputs/feature_candidates_confirm_20261223';
    for(const split of ['acceptance','replay']){
      await page.goto(pathToFileURL(path.resolve(root,split,'review.html')).href);
      assert.equal(await page.locator('#rows tr').count(),18);
      assert.equal(await page.locator('#warn').isVisible(),false);
      for(const kind of ['fixed','regressed','confusion']){
        await page.locator('#kind').selectOption(kind);
        assert.match(await page.locator('#part').innerText(),/^20[0-9]{6}_/);
        if(kind!=='confusion'){
          await page.getByText('切换到初判面集',{exact:true}).click();
          await page.getByText('切换到复判面集',{exact:true}).click();
        }
        await page.locator('#next').click();
      }
      console.log(split,await page.locator('#metrics').innerText());
    }
    assert.deepEqual(errors,[]);
  } finally {await browser.close();}
}
run().catch(e=>{console.error(e);process.exitCode=1;});
