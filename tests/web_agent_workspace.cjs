// Run with Playwright. PLAYWRIGHT_FROM_CODEX and BROWSER_EXECUTABLE may point to local installs.
const assert = require('node:assert/strict');
const path = require('node:path');
const {chromium} = require(process.env.PLAYWRIGHT_FROM_CODEX || 'playwright');
const web = path.join(__dirname, '..', 'web');

async function run() {
  const browser = await chromium.launch({headless:true, executablePath:process.env.BROWSER_EXECUTABLE,
    args:['--enable-unsafe-swiftshader']});
  try {
    const page = await browser.newPage({viewport:{width:1360,height:900}});
    const errors = [];
    page.on('pageerror',error => errors.push(error.message));
    const projectId = 'project', task = {id:'task',title:'证据任务'}, other = {id:'other',title:'独立任务'};
    let runs = [], decision, submission;
    const face = {face_id:0,vertices:[[-2,-2,0],[2,-2,0],[2,2,0],[-2,2,0]],triangles:[[0,1,2],[0,2,3]]};
    const part = suffix => ({id:'part-' + suffix,filename:suffix + '.step',part_sha256:suffix.repeat(64),
      recognition_artifact_id:'artifact-' + suffix});
    const [main,reference] = ['a','b'].map(part);
    let proposal = {id:'proposal',project_id:projectId,part_id:main.id,run_id:'analysis',status:'pending',
      recognition_artifact_id:main.recognition_artifact_id,base_draft_id:null,proposal_sha256:'exact-sha',
      draft:{kind:'split',solid_id:0,part_sha256:main.part_sha256,
        before:[{class_id:1,face_ids:[0,1]}],after:[{class_id:1,face_ids:[0]},{class_id:1,face_ids:[1]}]}};
    const citation = {id:'reference-citation',project_id:projectId,part_sha256:reference.part_sha256,
      artifact_id:reference.recognition_artifact_id,scope:'reference',feature_id:'geometry:0',label:'匹配孔',face_ids:[0]};
    runs.push({id:'analysis',kind:'analysis',state:'succeeded',inputs:{question:'比较孔径',current_part_id:main.id,
      reference_part_id:reference.id},result:{current_artifact_id:main.recognition_artifact_id,
      reference_artifact_id:reference.recognition_artifact_id,proposal_id:proposal.id,
      report_markdown_id:'markdown',report_json_id:'json',
      response:{answer:'找到相似孔。',citations:[citation,{...citation,id:'forged',label:'错误引用',part_sha256:main.part_sha256}],
        explanation:{paragraphs:[{text:'尺寸依据',citation_ids:[citation.id]}]}}}});
    const project = {id:projectId,name:'装配对照',parts:[main,reference],tasks:[other,task]};
    await page.route('http://workspace.test/**',async route => {
      const {pathname,searchParams} = new URL(route.request().url());
      if (pathname === '/workspace' || pathname.startsWith('/static/')) {
        return route.fulfill({path:path.join(web,pathname === '/workspace' ? 'workspace.html' : pathname.slice(8))});
      }
      if (pathname === '/api/model') return route.fulfill({json:{agent_workspace_storage:'local/fixture'}});
      const endpoint = pathname.replace('/api/agent','');
      if (endpoint === '/projects') return route.fulfill({json:{projects:[project]}});
      if (endpoint === '/projects/project') return route.fulfill({json:{project}});
      if (endpoint === '/projects/project/drafts') return route.fulfill({json:{drafts:[]}});
      assert.equal(searchParams.get('project_id') || route.request().postDataJSON()?.project_id,projectId);
      if (endpoint === '/tasks/task') return route.fulfill({json:{task:{...task,runs}}});
      if (endpoint === '/tasks/other') return route.fulfill({json:{task:{...other,runs:[]}}});
      if (endpoint === '/tasks/task/runs') {
        submission = route.request().postDataJSON();
        const run = {id:'queued',kind:'analysis',state:'queued',inputs:submission.inputs};
        runs.push(run);
        return route.fulfill({json:{run}});
      }
      if (endpoint === '/runs/queued/cancel') {
        const run = runs.find(row => row.id === 'queued');
        run.state = 'cancelled';
        return route.fulfill({json:{run}});
      }
      if (endpoint === '/runs/queued/retry') {
        const parent = runs.find(row => row.id === 'queued');
        const run = {...parent,id:'retry',state:'running',parent_run_id:parent.id};
        runs.push(run);
        return route.fulfill({json:{run}});
      }
      if (endpoint.startsWith('/runs/') && endpoint.endsWith('/events')) {
        const run = runs.find(row => row.id === endpoint.split('/')[2]);
        return route.fulfill({json:{run:{...run,events:decision && run.id === 'analysis' ? [{id:1,kind:'proposal_approved'}] : []}}});
      }
      if (endpoint === '/proposals/proposal') return route.fulfill({json:{proposal}});
      if (endpoint === '/proposals/proposal/decision') {
        decision = route.request().postDataJSON();
        proposal = {...proposal,status:'approved',draft_id:'draft'};
        return route.fulfill({json:{proposal}});
      }
      if (endpoint.startsWith('/artifacts/')) {
        const id = endpoint.split('/').at(-1);
        if (['markdown','json'].includes(id)) {
          return route.fulfill({json:{artifact:{id,project_id:projectId,run_id:'analysis',kind:'report_' + id,
            payload:id === 'json' ? {summary:'已核对'} : '# 已核对'}}});
        }
        const part = [main,reference].find(row => row.recognition_artifact_id === endpoint.split('/').at(-1));
        const payload = {part_sha256:part.part_sha256,num_faces:2,mesh:[face],semantic_graph:{features:[
          {id:'query:0',source:'query',face_ids:[0,1]},{id:'geometry:0',source:'geometry',face_ids:[0]},
        ]}};
        if (part === main) payload.human_annotation = {revision:'verified',semantic_labels:[1,24]};
        return route.fulfill({json:{artifact:{id:part.recognition_artifact_id,part_id:part.id,project_id:projectId,
          kind:'recognition',payload}}});
      }
      assert.fail('Unexpected path ' + pathname);
    });
    await page.goto('http://workspace.test/workspace');
    await page.locator('#storage-location').waitFor({state:'visible'});
    await page.locator('#view-hud').waitFor({state:'visible'});
    assert.match(await page.locator('#storage-location').textContent(),/local\/fixture/);
    await page.getByRole('button',{name:'收起项目栏'}).click();
    assert.equal(await page.locator('#catalog-content').isVisible(),false);
    await page.getByRole('button',{name:'展开项目栏'}).click();
    assert.equal(await page.locator('#catalog-content').isVisible(),true);
    const handle = page.getByRole('separator',{name:'调整几何证据宽度'});
    const width = async () => Number(await handle.getAttribute('aria-valuenow'));
    const initialWidth = await width();
    await handle.press('ArrowLeft');
    assert.equal(await width(),initialWidth + 24);
    const grip = await handle.boundingBox();
    await page.mouse.move(grip.x + 5,grip.y + 30);
    await page.mouse.down();
    await page.mouse.move(grip.x - 37,grip.y + 30,{steps:4});
    await page.mouse.up();
    assert.equal(await width(),initialWidth + 66);
    const canvas = page.locator('#view-canvas canvas');
    await canvas.evaluate(node => node.classList.add('original-canvas'));
    await page.getByRole('button',{name:'原始查询'}).click();
    await page.getByText('原始查询 · 1 个高亮面').waitFor();
    await page.getByRole('button',{name:'孔几何候选'}).click();
    await page.getByText('孔几何候选 · 1 个高亮面').waitFor();
    assert.equal(await canvas.evaluate(node => node.classList.contains('original-canvas')),true);
    await page.getByRole('button',{name:'人工确认'}).click();
    await page.getByText('已确认的人工标注 · 1 个高亮面').waitFor();
    for (const [label,extension] of [['下载 Markdown','md'],['下载 JSON','json']]) {
      const [download] = await Promise.all([page.waitForEvent('download'),page.getByRole('button',{name:label}).click()]);
      assert.equal(download.suggestedFilename(),'cad-report-analysis.' + extension);
    }
    await page.getByRole('button',{name:/错误引用/}).click();
    await page.getByText('引用与当前项目记录中的 STEP 快照不匹配。').waitFor();
    await page.getByText('查看结构化解释',{exact:true}).click();
    await page.getByText('尺寸依据',{exact:true}).waitFor();
    await page.locator('details.facts').getByRole('button',{name:/对照件 · 匹配孔/}).click();
    await page.getByText('匹配孔 · 1 个高亮面').waitFor();
    assert.equal(await page.locator('#confirmed-layer').isVisible(),false);
    await page.getByRole('button',{name:'当前模型'}).click();
    await page.locator('#view-hud').waitFor({state:'visible'});
    await page.locator('#view-canvas canvas').click();
    await page.getByText('已选 1 面',{exact:true}).waitFor();
    await page.getByRole('button',{name:'适配视图'}).click();
    const savedCamera = () => page.evaluate(() => JSON.parse(localStorage.getItem('brep-agent-preferences-v1')).views['project/task/artifact-a'].camera);
    const pose = await savedCamera();
    assert.equal(pose.position.length,3);
    await page.getByRole('button',{name:'孔几何候选'}).click();
    await page.getByText('孔几何候选 · 1 个高亮面').waitFor();
    assert.deepEqual(await savedCamera(),pose);
    await page.getByRole('button',{name:'独立任务'}).click();
    await page.getByRole('heading',{name:'独立任务'}).waitFor();
    await page.getByRole('button',{name:'证据任务'}).click();
    await page.getByText('已选 1 面',{exact:true}).waitFor();
    await page.reload();
    await page.getByText('已选 1 面',{exact:true}).waitFor();
    assert.equal(await width(),initialWidth + 66);
    await page.getByRole('button',{name:'预览差异'}).click();
    await page.getByText('拆分实例 · 1 个高亮面').waitFor();
    await page.getByRole('button',{name:'修改后'}).click();
    assert.equal(await page.getByRole('button',{name:'修改后'}).getAttribute('aria-pressed'),'true');
    await page.getByRole('button',{name:'批准为草稿',exact:true}).click();
    await page.getByText('已保存草稿',{exact:true}).waitFor();
    assert.deepEqual(decision,{project_id:projectId,decision:'approve',proposal_sha256:'exact-sha',base_draft_id:null});
    await page.getByRole('button',{name:'返回模型'}).click();
    await page.getByRole('button',{name:'解释孔道'}).click();
    await page.getByRole('button',{name:'提交'}).click();
    await page.getByRole('button',{name:'取消运行'}).click();
    assert.deepEqual(submission.inputs.selected_face_ids,[0]);
    assert.equal(submission.inputs.current_artifact_id,main.recognition_artifact_id);
    await page.getByRole('button',{name:'重试'}).click();
    await page.locator('[data-run-id="retry"] [data-state="running"]').waitFor();
    assert.deepEqual(errors,[]);
    console.log('Agent workspace browser flow passed');
  } finally { await browser.close(); }
}

run().catch(error => { console.error(error); process.exitCode = 1; });
