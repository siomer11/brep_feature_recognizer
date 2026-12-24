'use strict';
const $=id=>document.getElementById(id), demo=window.BREP_DEMO;
const portable=!!document.documentElement.dataset.portable;
const paths={
 book:'M12 6C8 3 5 4 2 4v15c4-1 7 0 10 2 3-2 6-3 10-2V4c-3 0-6-1-10 2v15',
 arrow:'M4 12h16m-7-7 7 7-7 7',back:'M20 12H4m7-7-7 7 7 7',diagonal:'M5 19 19 5M6 5h13v13',
 download:'M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4',copy:'M8 8h12v13H8zM15 5V3H4v13h1',
 info:'M12 11v6m0-10v.4M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0',
 eye:'M2 12Q12 -3 22 12 12 27 2 12M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
 reset:'M3 4v6h6M3 10a9 9 0 1 1 2 8',search:'M21 21l-5-5M18 10a8 8 0 1 1-16 0 8 8 0 1 1 16 0',
 x:'M5 5l14 14m0-14L5 19',code:'M8 6l-6 6 6 6M16 6l6 6-6 6M14 3l-4 18'
};
function icon(k){return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+paths[k]+'"/></svg>'}
function I(k){return '<i data-icon="'+k+'">'+icon(k)+'</i>'}
document.querySelectorAll('i[data-icon]').forEach(n=>n.innerHTML=icon(n.dataset.icon));
const pad=n=>String(n).padStart(2,'0');
const pressed=(root,v)=>root.querySelectorAll('[data-value]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.value===String(v))));
function bind(root,fn){root.onclick=e=>{const b=e.target.closest('button[data-value]');if(!b)return;pressed(root,b.dataset.value);fn(b.dataset.value)}}
const svg=(body,label,w=520,h=310)=>'<svg viewBox="0 0 '+w+' '+h+'" role="img" aria-label="'+label+'" xmlns="http://www.w3.org/2000/svg" stroke-linecap="round" stroke-linejoin="round">'+body+'</svg>';
const line=(x,y,a,b,c='#94accd',sw=1.5,more='')=>'<path d="M'+x+' '+y+' L'+a+' '+b+'" stroke="'+c+'" stroke-width="'+sw+'" '+more+'/>';
const label=(x,y,t,size=15,color='#203859',weight=500,anchor='middle')=>'<text x="'+x+'" y="'+y+'" font-size="'+size+'" fill="'+color+'" font-weight="'+weight+'" text-anchor="'+anchor+'">'+t+'</text>';
const rect=(x,y,w,h,fill='#fff',stroke='#c9d9f1',r=8)=>'<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="'+r+'" fill="'+fill+'" stroke="'+stroke+'"/>';
const circle=(x,y,r,fill,stroke='none',sw=1)=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+sw+'"/>';
const path=(d,fill='none',stroke='#284d82',sw=1.6)=>'<path d="'+d+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+sw+'"/>';
const blue='#1956e9',teal='#008d87',amber='#ee881d',navy='#18365e',gray='#5a7194',dash='stroke-dasharray="5 5"';
let toastTimer;
function notify(s){$('toast').textContent=s;clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').textContent='',2400)}
async function copy(s){
 try{await navigator.clipboard.writeText(s)}catch{
  const area=document.createElement('textarea');area.value=s;document.body.append(area);area.select();
  const ok=document.execCommand('copy');area.remove();if(!ok){window.prompt('请复制下方内容',s);return}
 }notify('已复制到剪贴板')
}
function download(file,data,type){
 const url=URL.createObjectURL(new Blob([data],{type})),a=document.createElement('a');
 a.href=url;a.download=file;a.click();setTimeout(()=>URL.revokeObjectURL(url),2000)
}
document.addEventListener('click',e=>{
 const b=e.target.closest('[data-download],[data-copy],.copyCmd');if(!b)return;
 if(b.dataset.download==='step')download(demo.part,Uint8Array.from(atob(demo.step),x=>x.charCodeAt(0)),'application/octet-stream');
 if(b.dataset.download==='json'){const {part,part_sha256,num_faces,instances,semantic_graph}=demo;
 download('part_033_evidence.json',JSON.stringify({part,part_sha256,num_faces,instances,semantic_graph},null,2),'application/json')}
 if(b.dataset.copy)copy(b.dataset.copy);
 if(b.classList.contains('copyCmd'))copy(b.closest('.cmd').querySelector('pre').textContent);
});
const src=p=>'<button class="srcLink" data-copy="'+p+'" title="复制项目相对路径">'+I('code')+'<code>'+p+'</code>'+I('copy')+'</button>';
const cmd=t=>'<div class="cmd"><div class="cmdTop">PowerShell<button class="copyCmd">'+I('copy')+'复制命令</button></div><pre>'+t.replaceAll('&','&amp;').replaceAll('<','&lt;')+'</pre></div>';
const badges=s=>'<div class="badgeRow">'+s.split('|').map(x=>'<span>'+x+'</span>').join('')+'</div>';
const [qnode,gnode]=demo.semantic_graph.features, measure=gnode.parameters;
const dim=n=>n.toFixed(2);
const surface=['左侧面','前侧面','顶面','后侧面','底面','右侧面','沉孔壁','主孔壁','环形台肩'];
// Axonometric cutaway. Enlarge the bore independently of the blank for readability.
function cutaway(exploded=false){
 const defs='<defs><linearGradient id="top" x1="0" x2=".8" y1="0" y2="1"><stop stop-color="#f8fdff"/><stop offset="1" stop-color="#c1d9ff"/></linearGradient><linearGradient id="side" x1="0" x2="1" y1="1" y2="0"><stop stop-color="#6f98dc"/><stop offset="1" stop-color="#adc9f8"/></linearGradient><linearGradient id="big"><stop stop-color="#0c359f"/><stop offset=".46" stop-color="#235efa"/><stop offset=".84" stop-color="#6dacff"/><stop offset="1" stop-color="#295ce4"/></linearGradient><linearGradient id="small"><stop stop-color="#075c70"/><stop offset=".46" stop-color="#039f9d"/><stop offset="1" stop-color="#48d6c6"/></linearGradient><pattern id="hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(32)"><path d="M0 0v7" stroke="#688ec9" stroke-width="1" opacity=".68"/></pattern><filter id="sh"><feGaussianBlur stdDeviation="11"/></filter></defs>';
 let s=defs;
 const arrow=(x,y,points,txt,sub,col,tx,ty)=>{
  s+=path('M'+x+' '+y+' '+points,'none',col,1.35)+circle(x,y,4.6,col,'white',1.8);
  s+=label(tx,ty,txt,17,col,660,'start')+label(tx,ty+22,sub,14,gray,450,'start')
 };
 for(const [x,y] of [[22,29],[638,29],[22,394],[638,394]])s+=line(x-5,y,x+5,y,'#b3c9ea')+line(x,y-5,x,y+5,'#b3c9ea');
 if(exploded){
  const tube=(x,y,rx,ry,h,fill,contour)=>{
   const arc=(sweep,dx)=>' a'+rx+' '+ry+' 0 0 '+sweep+' '+dx+' 0';
   const wall=sweep=>'M'+(x-rx)+' '+y+arc(sweep,2*rx)+' v'+h+arc(1-sweep,-2*rx)+'Z';
   return path(wall(1),fill,contour,1.5)+path(wall(1),'#10294a44','none')
    +'<g opacity=".82">'+path(wall(0),fill,contour,1.5)+'</g>'
  };
  s+=line(291,12,291,403,gray,1,dash)+line(176,82,176,202,'#6a9be9',1,dash)+line(406,82,406,202,'#6a9be9',1,dash);
  s+=tube(291,283,59,23,84,'url(#small)','#006b75');
  s+=path('M176 202a115 38 0 1 0 230 0a115 38 0 1 0 -230 0 M232 202a59 20 0 1 1 118 0a59 20 0 1 1 -118 0','#ffc177','#cd7311');
  s+=tube(291,67,115,37,42,'url(#big)','#153caa');
  arrow(392,101,'L454 76H490','06  沉孔壁','大直径圆柱面',blue,473,46);
  arrow(197,193,'L137 165H49','08  环形台肩','连接两段孔壁', '#b55b06',45,134);
  arrow(331,326,'L423 312H473','07  主孔壁','小直径圆柱面',teal,449,278);
  s+=label(58,355,'按面拆分',15,gray,550,'start')+label(58,379,'仅展示孔内表面',13,gray,450,'start');
 }else{
  const cx=228,cy=182,z=142,R=83,r=R*measure.diameter_mm/measure.counterbore_diameter_mm,h=z*measure.counterbore_depth_mm/measure.depth_mm;
  function xy(t,a,b=0){return [cx+a*(Math.cos(t)+.69*Math.sin(t)),cy+a*(.305*Math.cos(t)-.46*Math.sin(t))+b].map(n=>n.toFixed(2)).join(' ')}
  const arc=(a,b,back=false)=>Array.from({length:51},(_,i)=>xy(Math.PI*(back?i:50-i)/50,a,b)).join(' L');
  const wall=(a,first,last)=>'M'+arc(a,first)+' L'+arc(a,last,true)+'Z';
  s+='<path d="M53 287L401 395 560 296 209 188Z" fill="#3666af" opacity=".21" filter="url(#sh)"/>';
  s+=path('M402 235L562 133V275L402 377Z','url(#side)');
  s+=path(wall(r,h,z),'url(#small)','#005870');
  s+=path(wall(R,h,h+1),'#ffa330','#c26606');
  s+=path('M'+arc(R,h)+' L'+arc(r,h,true)+'Z','#ffb04c','#a6560d');
  s+=path(wall(R,0,h),'url(#big)','#113385');
  s+=path('M54 129L214 27L562 133L402 235L'+arc(R,0,true)+'Z','url(#top)');
  const left='M54 129L'+xy(Math.PI,R)+'L'+xy(Math.PI,R,h)+'L'+xy(Math.PI,r,h)+'L'+xy(Math.PI,r,z)+'L54 271Z';
  const right='M402 235L'+xy(0,R)+'L'+xy(0,R,h)+'L'+xy(0,r,h)+'L'+xy(0,r,z)+'L402 377Z';
  for(const d of [left,right])s+=path(d,'#d7e7ff')+path(d,'url(#hatch)');
  s+=path('M54 129L214 27L562 133L402 235L'+arc(R,0,true)+'L54 129','#ffffff00','#264d88',1.75);
  s+=line(228,75,228,362,'#254678',1,'stroke-dasharray="11 4 2 4" opacity=".62"');
  s+=line(63,138,63,265,'white',1,'opacity=".6"');
  s+=line(435,338,555,261,'#abd0ff',1);
  arrow(234,147,'L322 68H408','06  沉孔壁','Ø '+dim(measure.counterbore_diameter_mm)+' mm',blue,418,63);
  arrow(178,186,'L114 84H37','08  环形台肩','沉孔深 '+dim(measure.counterbore_depth_mm)+' mm','#ac5308',31,49);
  arrow(226,265,'L161 340H59','07  主孔壁','Ø '+dim(measure.diameter_mm)+' mm','#00736e',58,365);
  const x=587;
  s+=line(565,133,x+8,133,gray,1)+line(565,275,x+8,275,gray,1)+line(x,133,x,275,gray,1);
  s+=path('M583 142L587 133L591 142 M583 266L587 275L591 266','none',gray,1.25);
  s+='<g transform="translate(611 204) rotate(-90)">'+label(0,0,'总厚 '+dim(measure.depth_mm)+' mm',14,gray)+'</g>';
  s+=label(623,386,'剖切示意 · 孔部放大',13,gray,450,'end');
 }
 return svg(s,'柱形沉头孔由沉孔壁、环形台肩和主孔壁组成',660,420)
}
$('heroDiagram').innerHTML=cutaway();
const titles=['解析 STEP','描述每张面','建立面图','编码上下文','预测实例','几何复核','输出证据'];
const tech=['pythonOCC','NumPy','AAG','GAT + Transformer','Query','B-Rep','JSON + Three.js'];
function thumbnail(k){
 let s='';
 const edge='#2857ac',pale='#e0edff',solid='#8ebaff';
 const box=(x,y,w,h,top,face,right)=>path('M'+x+' '+y+'l'+w+' '+(w*.46)+' '+w+' -'+(w*.46)+' -'+w+' -'+(w*.46)+'Z',top,edge,1.35)
 +path('M'+x+' '+y+'v'+h+'l'+w+' '+(w*.46)+'v-'+h+'Z',face,edge,1.35)
 +path('M'+(x+2*w)+' '+y+'v'+h+'l-'+w+' '+(w*.46)+'v-'+h+'Z',right,edge,1.35);
 if(k===0){
  s=path('M21 5H53L67 19V59H21Z','#f3f8ff',edge,1.6)+path('M53 5V19H67',solid,edge,1.4)
    +line(29,15,44,15,solid,2)+line(29,22,39,22,solid,2)+rect(29,29,46,19,blue,'none',3)+label(52,42.5,'STEP',11,'white',700);
 }else if(k===1||k===4){
  s=box(10,21,32,25,k===4?'#6da4ff':'#e4f1ff',k===4?'#4683fa':'#c3d9ff',k===4?'#1751d4':'#9bbffb');
  if(k===1){
   for(const a of [0,1,2,3]){s+=line(14+a*8,23+a*3.68,14+a*8,46+a*3.68,blue,1.2)}
   s+='<ellipse cx="42" cy="21" rx="11" ry="5.6" fill="#699bfa" stroke="'+edge+'" stroke-width="1.5"/>';
   for(const [x,y] of [[10,21],[42,36],[42,61],[74,21],[42,6]])s+=circle(x,y,2.4,'white',edge,1.5);
  }else{
   s+=path('M28 12L49 22V31L33 38L17 30V20Z','#ffb254','#b86300',1.25);
   s+=path('M17 20L33 28L49 21M33 28V37','none','#ac620a',1.3);
   s+='<ellipse cx="55" cy="17" rx="7" ry="3.7" fill="#083989" stroke="#15458b"/>';
  }
 }else if(k===2){
  const pts=[[10,32],[25,11],[29,54],[48,30],[63,9],[72,45]];
  for(const [a,b] of [[0,1],[0,2],[0,3],[1,3],[1,4],[2,3],[2,5],[3,4],[3,5],[4,5]])s+=line(...pts[a],...pts[b],edge,1.5);
  pts.forEach(([x,y],i)=>s+=circle(x,y,i===3?7:5,i===3?blue:i===2?'#ffac49':pale,edge,1.5));
 }else if(k===3){
  for(let n=0;n<3;n++){
   const x=11+n*30;
   for(let j=0;j<3+n%2;j++){
    const y=n===1?7+j*16.5:13+j*19;
    if(n<2)for(let l=0;l<(n===1?3:4);l++)s+=line(x,y,x+30,n===1?13+l*19:7+l*16.5,'#81aaf1',1.2);
   }
  }
  for(let i=0;i<3;i++)for(let j=0;j<3+i%2;j++)s+=circle(11+i*30,i===1?7+j*16.5:13+j*19,4.6,i===1?blue:i===2?solid:pale,edge,1.4);
 }else if(k===5){
  s=path('M12 16H27V31H36V52H12ZM73 16H58V31H49V52H73Z',pale,edge);
  for(let n=0;n<4;n++)s+=line(15,27+n*7,23,19+n*7,solid,1.4)+line(61,27+n*7,69,19+n*7,solid,1.4);
  s+=line(42.5,4,42.5,60,gray,1,dash)+path('M27 27V7m31 20V7M27 10H58M32 7L27 10L32 13M53 7L58 10L53 13','none',blue,1.45);
  s+=path('M28 30H37V52M57 30H48V52','none',teal,2.4);
 }else{
  s=rect(9,8,66,47,pale,edge,6)+line(9,20,75,20,edge,1.3);
  [17,23,29].forEach((x,i)=>s+=circle(x,14,1.6,i===0?blue:solid));
  s+=path('M31 27H28Q25 27 25 31V34Q25 37 21 37Q25 37 25 40V44Q25 47 28 47H31M53 27H56Q59 27 59 31V34Q59 37 63 37Q59 37 59 40V44Q59 47 56 47H53','none',blue,2.4);
  for(let i=0;i<3;i++)s+=line(35,31+6*i,i===1?45:49,31+6*i,teal,2.4)
 }
 return svg(s,titles[k],84,66)
}
$('rail').innerHTML=titles.map((t,i)=>'<a class="stop" href="#stage-'+(i+1)+'">'+thumbnail(i)+'<b>'+t+'</b><small>'+tech[i]+'</small>'+(i<6?I('arrow'):'')+'</a>').join('');
const ck='outputs/cad_4090_reports/weight_search_18000/best.pt', input='data/synthetic_steps/part_033.step';
const modes=['默认模型','仅孔规则','阶梯候选'];
const launch=['python web_25class.py','python web_25class.py --model-variant hole','python web_25class.py --ckpt outputs/step_ownership_20261214/step_ownership.pt'];
let mode=0;
function quick(step){
 const options='<div class="seg" id="runModes">'+modes.map((t,i)=>'<button data-value="'+i+'" aria-pressed="'+(mode===i)+'">'+t+'</button>').join('')+'</div>';
 const start=['读取本机 18k 权重，运行通用加工特征识别和孔几何复核。这个页面里 033 的对照数据使用该模式。','没有权重时，先让几何规则识别孔并测量。这个模式没有 Query 预测，也不识别普通槽、腔和阶梯。','需要已训练的 step_ownership.pt。在通用流程上增加阶梯轮廓、倒角归属和错拆修复，适合复核开发案例。'][mode];
 const cli='python scripts/infer_step_mfcadpp.py --input '+input+' '+['--model-variant unified --ckpt '+ck,'--model-variant hole','--model-variant unified --ckpt outputs/step_ownership_20261214/step_ownership.pt'][mode]+' --device cpu --diagnostics --mesh --output outputs/part_033_'+['unified','hole','ownership'][mode]+'.json';
 const next='<button id="quickNext">'+(step===3?'进入推理流程':'下一步')+' '+I('arrow')+'</button>';
 const stepFile='<button data-download="step">'+I('download')+' 取示例 STEP</button>';
 const workbench='<a href="http://127.0.0.1:8081/" target="_blank" rel="noopener">打开本机工作台 ↗</a>';
 const panels=[
 '<h3>安装几何内核和神经网络依赖</h3><p>先安装 Miniforge 或 Anaconda。Conda 给项目单独准备一个叫 brepfr 的环境，避免不同项目使用的包互相影响。</p>'+
 cmd('conda create -n brepfr python=3.11 -y\nconda activate brepfr\nconda install -c conda-forge pythonocc-core -y\npython -m pip install -r requirements.txt')+
 '<p>pythonOCC 负责读 CAD，PyTorch 负责神经网络。安装完依赖还需要模型权重，下一步可以选择无权重的运行方式。</p>',
 '<h3>选择一种运行方式</h3>'+options+'<p>'+start+'</p>'+cmd('conda activate brepfr\n'+launch[mode])+'<p>服务启动后保持窗口开启，浏览器访问 <code>http://127.0.0.1:8081/</code>。这份教学页可以离线查看，工作台需要单独启动。</p>',
 '<h3>在工作台中定位一个孔</h3><p>点「打开 STEP 零件」，选择 <code>'+input+'</code>。等待模型出现后拖动旋转，查看孔口。</p><div class="miniRun"><span>打开 STEP</span>'+I('arrow')+'<span>识别结果</span>'+I('arrow')+'<span>点选面号</span></div>'+
 (mode===1?'<p>在孔列表中找到柱形沉头孔，点选后确认直径约为 7.19 mm，沉孔直径约为 14.07 mm。</p>':'<p>在「原始查询」与「孔几何候选」间切换。默认 18k 的查询只覆盖面 7，孔几何候选还覆盖面 6 和 8。切到孔几何候选，勾选「透视孔道」观察内壁。</p>')+
 '<p class="note">看不到工作台？也可以直接到本页「实例复核」操作已计算好的样例。</p>',
 '<h3>保存可追溯的结果</h3><p>点工作台「导出结果」。也可以在另一个已激活 brepfr 的终端执行下面的命令，带上诊断和显示网格。</p>'+cmd(cli)+
 '<p>在 outputs 目录找到 JSON。先看 <code>instances</code> 的类别和面号，再看 <code>semantic_graph</code> 中的来源及测量记录。</p>'
 ];
 $('stepPanel').innerHTML=panels[step]+'<div class="actions">'+next+(step===1?workbench:step===2?stepFile+workbench+'<button id="findUI">对照工作台截图</button>':step===3?'<button data-download="json">'+I('download')+' 下载默认模型示例节选</button>':'')+'</div>';
 if(step===2)$('findUI').onclick=()=>{$('tour').open=true;$('tour').scrollIntoView()};
 $('quickNext').onclick=()=>{if(step===3)location.hash='pipeline';else{pressed($('steps'),step+1);quick(step+1)}};
 if(step===1)bind($('runModes'),v=>{mode=+v;quick(1);$('runModes').children[mode].focus({preventScroll:true})})
}
bind($('steps'),v=>quick(+v));quick(0);
const spots=[
 [31,87,266,64,'点左上角「打开 STEP 零件」，选择 part_033.step。左侧显示 9 面时，说明示例已读入。'],
 [313,118,284,45,'交替点击「原始查询」和「孔几何候选」。在几何候选下勾选「透视孔道」就能看到内部的台肩。'],
 [30,300,269,73,'在左侧候选列表点选柱形沉头孔。这里的 3 面是同一个孔包含的三张面。'],
 [326,675,284,163,'下方显示直径、深度、扩孔直径和扩孔深度，展开「孔尺寸」可逐段核对。候选面集为 6、7、8。'],
 [1275,77,85,46,'点右上角「导出结果」。在下载目录打开 JSON，查找 face_ids 核对面号。']
];
let spot=0;
function locate(i){
 spot=+i;
 const [x,y,w,h,t]=spots[spot],box=$('focusBox'),area=box.closest('.tourScroll');
 $('tourHint').textContent=t;
 Object.assign(box.style,{left:x/13.76+'%',top:y/8.58+'%',width:w/13.76+'%',height:h/8.58+'%'});
 area.scrollLeft=box.offsetLeft+(box.offsetWidth-area.clientWidth)/2;
 area.scrollTop=box.offsetTop+(box.offsetHeight-area.clientHeight)/2
}
bind($('tourSteps'),locate);
$('tour').ontoggle=()=>{if($('tour').open)locate(spot)};
new ResizeObserver(()=>{if($('tour').open)locate(spot)}).observe(document.querySelector('.tourScroll'));
$('agentCommand').innerHTML=cmd('python web_25class.py --host 127.0.0.1 --port 8086 --agent-workspace-dir outputs/agent_workspace');
$('trainCommands').innerHTML=cmd('python scripts/train_unified.py --synthetic-manifest data/synthetic_steps/dataset_manifest.json --output-dir outputs/guide_training --compact --epochs 16')+cmd('python -X utf8 -m pytest tests -q');
const lessons=[
 ['把实体拆成可定位的面','STEP 是 CAD 零件的交换文件。<b>B-Rep（边界表示）</b>用顶点、边、面围出一个实体。程序保留曲面的类型与边界，按文件中的遍历顺序给面从 0 开始编号。','先找每张面属于哪个实体。装配件中轴线相同的两个孔也可能来自不同零件。用文件内容哈希和面号一起定位，重新导出的文件要重新核对面序。','STEP / STP 的实体几何','示例为 1 个实体、9 张面，编号 0 至 8','pythonOCC|Open CASCADE|SHA-256','src/parsing/step_parser.py'],
 ['让网络读懂圆柱面','同一张面有五种描述。<b>几何</b>记录曲面类型和面积，<b>边界与局部坐标</b>描述轮廓和方向，<b>UV 网格</b>像在曲面上铺小方格，<b>视野射线</b>检查遮挡，<b>探针</b>观察轴向和径向的材料。','网络学习每张面需要侧重哪一路，再把五路信息压成 256 个数，称为面向量。统一模型还会把有效的孔几何证据融入面向量，缺失测量有单独标记。','每张面的几何、边界及采样结果','9 × 256 的面向量，另有孔几何证据','NumPy|PyTorch|MLP · CNN','src/parsing/face_tokenizer.py'],
 ['哪些面真正相邻？','把每张面画成一个点，把两张面的关系画成线，得到<b>属性邻接图（AAG）</b>。共享真实边界的面之间有物理边。轴线重合的孔段还可以有共轴关系。','面 6 和 7 中间隔着面 8。它们没有物理共边，却能通过共轴关系传递信息。两种关系也可能落在同一对面上，不能简单地把数量相加。','规范面号、共边、法向与轴线','16 对物理邻接、3 对共轴关系，按无向面对计','pythonOCC|NumPy|AAG','src/encoding/aag_builder.py'],
 ['先看邻居，再看整个实体','<b>GAT 图注意力网络</b>让面根据边的属性向邻居收集信息。随后按 DFS 深度优先顺序排列面，送入 <b>Transformer</b>，用拓扑距离和相对几何理解更远的联系。','默认模型有 3 层 GAT 和 4 层 Transformer 编码块。部分注意力头限于一跳、三跳物理邻域，其他头能看全局。计算后按逆序索引还原规范面号，面 7 仍然是面 7。','面向量、边属性与面间关系','结合了邻接和全局信息的 9 × 256 上下文','PyTorch|GAT|Transformer','src/encoding/transformer_encoder.py'],
 ['一条 Query，交出一组面','可以把 <b>Query</b> 看成一个试着找出一处加工特征的候选。每个实体有 64 个这样的候选，各自给出类别分数和每张面的归属分数。掩码就是被选中的面集合。','默认权重先过滤空候选及低分项。多个候选争夺同一面时，比较类别分数 × 面归属概率。没有合格候选的面可以留空。辅助逐面语义头不直接决定最终分组。','64 条查询和当前实体的面向量','示例中查询 55 输出类别 1「直通孔」，面集为 [7]','PyTorch|Transformer Decoder|Softmax · Sigmoid','src/instances/decoding.py'],
 ['用几何证据测量阶梯孔','规则从孔壁、开口和过渡面中独立寻找孔。沿轴线检查开口和封底，向径向检查材料支撑，再测量每个轴向区段。数字来自原始几何，三角网格只供显示。','这个例子的大孔壁 6 通过环形台肩 8 接到主孔壁 7。几何候选包含三张面。与网络只选中的面 7 相比，交并比为 1/3，程序保留差异，不把整孔尺寸直接套到查询上。','同一实体的精确曲面、拓扑与材料证据','柱形沉头孔，主孔 Ø7.19 mm，沉孔 Ø14.07 mm','pythonOCC|NumPy|几何规则','src/holes/unified.py'],
 ['把结论和依据一起交付','<b>语义图</b>把零件、实体、识别实例和几何候选组织为有来源的记录。关系描述它们如何重叠、相交或连接。这里两个来源指向同一位置，不能把它们加起来当成两个孔。','网页通过 POST /api/infer 上传 STEP，Python 服务返回 JSON。Three.js 根据面号高亮显示。可选对话和 Agent 工作区从语义图检索证据，未确认的信息继续保留。','候选类别、面集、测量值和冲突','JSON、可点选三维视图、带来源的复核记录','Python http.server|JSON|Three.js','src/semantics/graph.py']
];
$('stageList').innerHTML=titles.map((t,i)=>'<button data-value="'+i+'"><small>'+pad(i+1)+'</small>'+t+'</button>').join('');
const nodeButtons=(ids,selected)=>'<div id="nodeButtons" class="nodeBtns" role="group" aria-label="切换示例面">'+ids.map(i=>'<button data-value="'+i+'" aria-pressed="'+(i===selected)+'">面 '+i+'</button>').join('')+'</div>';
function sectionDrawing(chosen=7,measurements=false){
 let s='<defs><pattern id="slice" patternUnits="userSpaceOnUse" width="7" height="7" patternTransform="rotate(35)"><path d="M0 0v7" stroke="#7195c9" stroke-width="1"/></pattern></defs>';
 const a=path('M62 65H206V105H232V247H62ZM446 65H302V105H276V247H446Z','#d4e5fd',navy);
 s+=a+a.replace('#d4e5fd','url(#slice)')+line(254,30,254,279,gray,1,dash);
 for(const side of [-1,1]){
  const x=254+side*48,y=254+side*22;
  s+=line(x,65,x,105,blue,chosen===6?8:4)+line(x,105,y,105,amber,chosen===8?8:4)+line(y,105,y,247,teal,chosen===7?8:4)
 }
 if(!measurements){
  s+=label(65,40,'零件剖视 · 示意',14,gray,500,'start');
  for(const [id,x,y,tx,ty,c] of [[6,302,83,386,94,blue],[7,232,177,142,177,teal],[8,220,105,136,106,'#a34c00']]){
   s+=line(x,y,tx,ty,c,1.8)+circle(x,y,4,c)+rect(tx-53,ty-19,106,38,'white',c)+label(tx,ty+6,id+'  '+surface[id],15,c,650)
  }
  s+=label(254,288,'面 0–5 围出基体外表面',15,gray)
 }else{
  s+=line(206,65,206,35,blue)+line(302,65,302,35,blue)+line(206,42,302,42,blue)+label(254,26,'Ø '+dim(measure.counterbore_diameter_mm),16,blue,700);
  s+=line(232,247,232,277,teal)+line(276,247,276,277,teal)+line(232,267,276,267,teal)+label(254,294,'Ø '+dim(measure.diameter_mm),16,teal,700);
  s+=line(44,65,44,247,navy)+line(35,65,62,65,navy)+line(35,247,62,247,navy);
  s+='<g transform="translate(30 156) rotate(-90)">'+label(0,0,'总深 '+dim(measure.depth_mm),16,navy,650)+'</g>';
  s+=line(300,105,479,105,'#aa641f',1.2,dash)+line(446,65,479,65,'#aa641f')+line(467,65,467,105,'#aa641f');
  s+=rect(323,119,128,34,'#fff7e8','#f2ca84')+label(387,142,'沉孔深 '+dim(measure.counterbore_depth_mm),15,'#995514',600);
  s+=label(142,175,'实体材料',15,navy,600)+label(414,287,'单位 mm',14,gray);
 }
 return svg(s,'阶梯孔的剖面与两段直径')
}
const pts=[[69,65],[109,160],[191,53],[51,250],[208,248],[264,150],[367,56],[368,246],[452,148]];
function topology(id,hops=0){
 const phys=demo.physical_edges,coax=demo.geometric_edges;
 const nearby=(edges,i)=>edges.filter(p=>p.includes(i)).map(p=>p[0]===i?p[1]:p[0]);
 const active=new Set([id]);for(let k=0;k<hops;k++)[...active].forEach(a=>nearby(phys,a).forEach(n=>active.add(n)));
 let s='';
 for(const [a,b] of phys){
  const on=hops?active.has(a)&&active.has(b):a===id||b===id;
  s+=line(...pts[a],...pts[b],on?blue:'#b6c8e3',on?3:1.55)
 }
 if(!hops)for(const [a,b] of coax){
  const [x,y]=pts[a],[u,v]=pts[b],off= a===6&&b===7?-75:45;
  s+='<path d="M'+x+' '+y+' Q'+((x+u)/2+off)+' '+((y+v)/2)+' '+u+' '+v+'" stroke="#da7c15" stroke-width="2.6" stroke-dasharray="6 6" fill="none"/>'
 }
 pts.forEach(([x,y],i)=>{
  const on=hops?active.has(i):nearby(phys,id).includes(i);
  s+=circle(x,y,20,i===id?navy:on?'#d8e8ff':'white',i===id?navy:on?blue:'#9ab3da',2)+label(x,y+6,i,17,i===id?'white':navy,650)
 });
 if(hops)s+=label(265,304,'面 '+id+' 可见 '+active.size+' 张面（含自身）',15,blue,600);
 else s+=line(113,296,145,296,blue,3)+label(194,301,'物理共边',14,gray)+line(278,296,312,296,amber,2.4,dash)+label(365,301,'共轴关系',14,gray);
 return svg(s,'九张面的真实邻接关系',520,318)
}
function gateChart(id){
 let s=label(19,31,'面 '+id+' · '+surface[id],17,navy,650,'start')+label(504,31,'门控权重',14,gray,500,'end');
 const inputs=['几何属性','边界与坐标','UV 采样','视野射线','截面探针'],dims=['32','36','7 × 8 × 8','512','64'];
 demo.gates[id].forEach((v,i)=>{
  const y=54+i*46;
  s+=label(19,y+20,inputs[i],15,navy,600,'start')+label(191,y+20,dims[i],14,gray,500,'end')+rect(209,y+6,218,16,'#dfe9fa','none',4)+rect(209,y+6,v*218,16,i===4?teal:blue,'none',4)+label(504,y+20,(v*100).toFixed(1)+'%',15,navy,600,'end')
 });
 return svg(s,'五路输入的真实门控权重',520,290)
}
function queryDiagram(){
 let s=label(18,30,'64 条候选 Query',16,navy,650,'start')+label(330,30,'查询 55',16,blue,650);
 for(let i=0;i<64;i++){const x=18+23*(i%8),y=51+23*Math.floor(i/8);s+=rect(x,y,17,17,i===55?blue:'#d6e5fa',i===55?blue:'#abc1e3',3)}
 s+=path('M197 197H224V72H253M224 197H253','none',blue,2)+rect(253,50,245,65,'#fff','#afc6eb')+label(375,76,'类别 1 · 直通孔',17,blue,650)+label(375,99,'类别分数 '+demo.instances[0].class_score.toFixed(5),14,gray);
 s+=rect(253,152,245,96,'#fff','#afc6eb')+label(375,179,'最终掩码 · 只选面 7',16,navy,650);
 for(let i=0;i<9;i++)s+=rect(266+i*24.5,194,21.5,30,i===7?teal:'#ecf2fc','none',3)+label(276+i*24.5,214,i,13,i===7?'white':navy);
 s+=label(260,285,'未被接收的查询不会生成实例',15,gray);
 return svg(s,'64 个候选中的第 55 号查询')
}
function graphDrawing(){
 let s=rect(113,10,294,46,navy,'none')+label(260,39,'part_033.step   /   实体 0',16,'white',600);
 s+=path('M260 56V76H123V105M260 76H397V105','none','#7799cb',2);
 for(const [x,source,kind,ids,c] of [[10,'query:0','直通孔','[ 7 ]',blue],[284,'geometry:0','柱形沉头孔','[ 6, 7, 8 ]',teal]]){
  s+=rect(x,105,226,113,'white',c)+label(x+113,132,source,15,c,600)+label(x+113,164,kind,19,navy,650)+label(x+113,194,'面集 '+ids,16,c,550);
 }
 s+=path('M123 218V257H397V218','none',gray,1.7)+rect(132,238,256,40,'#fff4dd','#f0c887')+label(260,264,'共享面 7   ·   IoU = 1/3',16,'#935219',600);
 return svg(s,'查询和几何候选的证据关系')
}
let stage=0;
function chooseStage(n){
 stage=n;pressed($('stageList'),n);
 const [title,p,a,input,output,tags,file]=lessons[n];
 $('lesson').innerHTML='<div class="kicker">STEP '+pad(n+1)+'　/　'+titles[n]+'</div><h3>'+title+'</h3><p>'+p+'</p><p>'+a+'</p><div class="io"><div><b>输入</b><span>'+input+'</span></div><div><b>输出</b><span>'+output+'</span></div></div>'+badges(tags)+src(file)+(n===6?'<button class="textAction jsonBtn" data-download="json">'+I('download')+'下载证据 JSON 节选</button>':'');
 const panel=$('exhibit');
 const draw=(body,desc)=>{panel.innerHTML='<figure class="diagram">'+body+'<figcaption>'+desc+'</figcaption></figure>'};
 if(n<=2){
  const update=i=>{
   draw([()=>sectionDrawing(i),()=>gateChart(i),()=>topology(i)][n]()+nodeButtons([6,7,8],i),[surface[i]+' · '+(i===8?'平面':'圆柱面'),'数字来自实际推理。权重反映各路输入的相对侧重。','蓝线是面 '+i+' 的物理共边，橙色虚线表示共轴关系。'][n]);
   bind($('nodeButtons'),v=>update(+v))
  };update(7)
 }else if(n===3){
  const update=h=>{
   draw(topology(7,h)+'<div class="seg" id="hopModes">'+[1,3,9].map((v,i)=>'<button data-value="'+v+'" aria-pressed="'+(h===v)+'">'+['一跳','三跳','全局'][i]+'</button>').join('')+'</div>','DFS 顺序　'+demo.dfs_order.join(' → '));
   bind($('hopModes'),v=>update(+v))
  };update(1)
 }else if(n===4)draw(queryDiagram(),'查询编号从 0 开始。类别分数高，也可能少选面。');
 else if(n===5)draw(sectionDrawing(7,true),'圆柱直径与沉孔深度取自原始几何，图形为剖面示意。');
 else draw(graphDrawing(),'保留两个来源，显式记录面集差异。');
 $('stagePrev').disabled=n===0;$('stageNum').textContent=pad(n+1)+'  /  07';
 $('stageNext').innerHTML=(n===6?'查看真实案例':'下一环节')+' '+I('arrow')
}
function intoStage(i){if(location.hash==='#stage-'+(i+1))navigate();else location.hash='stage-'+(i+1)}
function navigate(){
 const match=location.hash.match(/^#stage-([1-7])$/);
 if(match){chooseStage(+match[1]-1);$('pipeline').scrollIntoView()}
}
window.addEventListener('hashchange',navigate);
$('rail').addEventListener('click',e=>{
 const a=e.target.closest('a.stop');
 if(!a||e.ctrlKey||e.metaKey||e.shiftKey||e.altKey)return;
 e.preventDefault();intoStage(Number(a.hash.slice(7))-1)
});
bind($('stageList'),v=>{chooseStage(+v);history.replaceState(null,'','#stage-'+(+v+1))});
$('stagePrev').onclick=()=>intoStage(stage-1);
$('stageNext').onclick=()=>{if(stage===6)location.hash='cases';else intoStage(stage+1)};
chooseStage(0);
// Orthographic, on-demand rendering with the actual per-face triangulations.
// Canvas projection also works in local viewers that disallow GPU contexts.
function viewer(host,select){
 const canvas=document.createElement('canvas'),ctx=canvas.getContext('2d');
 canvas.tabIndex=0;canvas.setAttribute('aria-label','零件三维视图，可拖动旋转，方向键旋转，Home 复位');host.append(canvas);
 let scene=[],az=-.92,el=.82,zoom=1,selected=null,colors={},hide=false,home=false,orient=0;
 let cx=0,cy=0,cz=0,scale=1,W=0,H=0,painted=[],pending=false,last=null;
 const request=()=>{if(!pending){pending=true;requestAnimationFrame(render)}};
 function load(mesh,index=0,isHome=false){
  home=isHome;orient=index;scene=mesh.map(f=>{
   const geo=new THREE.BufferGeometry();
   geo.setAttribute('position',new THREE.Float32BufferAttribute(f.vertices.flat(),3));
   geo.setIndex(f.triangles.flat());
   const edges=new THREE.EdgesGeometry(geo,26).getAttribute('position');
   const lines=[];
   for(let i=0;i<edges.count;i+=2)lines.push([[edges.getX(i),edges.getY(i),edges.getZ(i)],[edges.getX(i+1),edges.getY(i+1),edges.getZ(i+1)]]);
   geo.dispose();
   return {id:f.face_id,vertices:f.vertices,triangles:f.triangles,lines};
  });reset()
 }
 function fit(){
  const points=scene.filter(f=>!hide||colors[f.id]).flatMap(f=>f.vertices);
  if(!points.length)return;
  const box=new THREE.Box3().setFromPoints(points.map(p=>new THREE.Vector3(...p)));
  const center=box.getCenter(new THREE.Vector3());
  cx=center.x;cy=center.y;cz=center.z;
  const radius=Math.max(...points.map(([x,y,z])=>Math.hypot(x-cx,y-cy,z-cz)));
  scale=Math.min(W*.46,H*.455)/Math.max(radius,.01);
 }
 function reset(){[az,el]=[[-.97,.83],[-.65,.64],[.83,-.65]][orient];zoom=1;selected=null;request()}
 function render(){
  pending=false;
  const ratio=Math.min(2.5,devicePixelRatio||1);W=host.clientWidth;H=host.clientHeight;
  if(!W||!H||!scene.length)return;
  canvas.width=W*ratio;canvas.height=H*ratio;ctx.scale(ratio,ratio);fit();
  const a=Math.sin(az),b=Math.cos(az),c=Math.sin(el),d=Math.cos(el);
  function project([x,y,z]){
   x-=cx;y-=cy;z-=cz;const forward=x*b+y*a;
   return [W/2+(y*b-x*a)*scale*zoom,H/2+(c*forward-d*z)*scale*zoom,forward*d+c*z]
  }
  const shade=(color,l)=>{const n=parseInt(color.slice(1),16);return 'rgb('+[16,8,0].map(s=>Math.round(((n>>s)&255)*l)).join(',')+')'};
  const faces=scene.filter(f=>!hide||colors[f.id]).map(f=>({...f,points:f.vertices.map(project)}));
  painted=[];
  for(const grouped of [false,true]){
   const batch=faces.filter(f=>Boolean(colors[f.id])===grouped),tris=[];
   for(const f of batch)for(const indices of f.triangles){
    const t=indices.map(i=>f.points[i]);
    const [u,v,w]=t;
    const A=new THREE.Vector3(...f.vertices[indices[0]]),B=new THREE.Vector3(...f.vertices[indices[1]]),C=new THREE.Vector3(...f.vertices[indices[2]]);
    const n=B.sub(A).cross(C.sub(A)).normalize();
    const l=.76+.24*Math.abs(n.z*.85+n.x*.4+n.y*.34);
    const color=selected===f.id?'#ffd228':colors[f.id]||'#c4d9f6';
    tris.push({id:f.id,z:(u[2]+v[2]+w[2])/3,t,fill:shade(color,l)});
   }
   tris.sort((a,b)=>a.z-b.z);
   ctx.globalAlpha=grouped||home?1:.17;
   if(grouped&&selected!==null)ctx.globalAlpha=.88;
   for(const triangle of tris){
    const [u,v,w]=triangle.t;
    ctx.beginPath();ctx.moveTo(u[0],u[1]);ctx.lineTo(v[0],v[1]);ctx.lineTo(w[0],w[1]);ctx.closePath();
    ctx.fillStyle=ctx.strokeStyle=triangle.fill;ctx.lineWidth=.68;ctx.fill();ctx.stroke();
   }
   painted.push(...tris);
   ctx.globalAlpha=grouped?.86:home?.68:.34;
   ctx.lineWidth=grouped?1.4:1;ctx.strokeStyle=grouped?'#153b7a':'#5f81ac';
   for(const f of batch){
    ctx.beginPath();for(const [p,q] of f.lines){ctx.moveTo(...project(p));ctx.lineTo(...project(q))}ctx.stroke()
   }
  }
  ctx.globalAlpha=1;
 }
 function pick(x,y){
  function side(a,b){return (b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0])}
  for(let i=painted.length-1;i>=0;i--){
   const {t:[a,b,c],id}=painted[i],u=side(a,b),v=side(b,c),w=side(c,a);
   if(Math.abs(u+v+w)>.001 && (Math.min(u,v,w)>=0||Math.max(u,v,w)<=0))return id
  }return null
 }
 canvas.style.touchAction='none';
 canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);last={x:e.clientX,y:e.clientY,az,el,drag:false}};
 canvas.onpointermove=e=>{if(!last)return;const x=e.clientX-last.x,y=e.clientY-last.y;
  if(Math.abs(x)+Math.abs(y)>3)last.drag=true;
  if(last.drag){az=last.az-x/105;el=Math.max(-1.54,Math.min(1.54,last.el+y/105));request()}};
 canvas.onpointerup=e=>{if(last&&!last.drag&&select){const r=canvas.getBoundingClientRect();select(pick(e.clientX-r.left,e.clientY-r.top))}last=null};
 canvas.onpointercancel=()=>last=null;
 canvas.onkeydown=e=>{
  if(e.key==='Home')reset();else if(e.key==='ArrowRight')az+=.15;else if(e.key==='ArrowLeft')az-=.15;
  else if(e.key==='ArrowUp')el+=.15;else if(e.key==='ArrowDown')el-=.15;else return;
  e.preventDefault();request()
 };
 canvas.onwheel=e=>{if(!e.shiftKey)return;e.preventDefault();zoom=Math.max(.65,Math.min(3,zoom*Math.exp(-e.deltaY*.002)));request()};
 new ResizeObserver(request).observe(host);
 return {load,reset,show(palette,isolate,id){colors=palette;hide=isolate;selected=id;request()}}
}
let heroViewer;
bind($('heroMode'),mode=>{
 $('heroDiagram').hidden=mode==='full';$('heroMesh').hidden=mode!=='full';
 if(mode!=='full'){$('heroDiagram').innerHTML=cutaway(mode==='layers');return}
 if(!heroViewer){
  heroViewer=viewer($('heroMesh'));
  $('heroMesh').insertAdjacentHTML('beforeend','<span class="meshHelp">拖动旋转 · 原始 STEP 网格</span>');
 }
 heroViewer.load(demo.mesh,0,true);heroViewer.show({6:blue,7:teal,8:amber},false,null);
});
let caseId=0,variant=1,isolated=false,picked=null,palette={};
const partViewer=viewer($('partViewer'),selectFace);
const classes=demo.classes;
const families=[
 ['孔',[1,2,3,4,12]],['槽',[5,6,7,11,17,18,19]],['腔',[13,14,15,16]],
 ['阶梯',[8,9,10,20,21,22]],['修整与基面',[0,23,24]]
];
function showFamily(i){
 $('classList').innerHTML=families[i][1].map(id=>'<span><b>'+pad(id)+'</b>'+classes[id]+'</span>').join('')
}
$('families').innerHTML=families.map(([label],i)=>'<button data-value="'+i+'">'+label+'</button>').join('');
bind($('families'),showFamily);pressed($('families'),0);showFamily(0);
for(const node of [qnode,gnode]){
 const {id,label,face_ids,conflicts,parameters}=node;
 const fields=['diameter_mm','counterbore_diameter_mm','counterbore_depth_mm'];
 const subset=Object.fromEntries(fields.filter(k=>k in parameters).map(k=>[k,parameters[k]]));
 const card=document.createElement('div'),pre=document.createElement('pre');
 card.className='cmd';
 const title=document.createElement('div');title.className='cmdTop';
 title.textContent=node===qnode?'网络查询 · 选取关键字段':'孔几何候选 · 选取关键字段';
 pre.textContent=JSON.stringify({id,label,face_ids,conflicts,parameters:subset},null,2)
   .replace(/\[\s+([0-9,\s]+)\]/g,(_,s)=>'['+s.trim().replace(/\s+/g,' ')+']');
 card.append(title,pre);$('evidenceRows').append(card)
}
const cases=[
 {switch:['网络查询','孔几何候选'],titles:['网络只选了主孔壁','几何复核找到完整阶梯孔'],
 tips:['查询 55 对直通孔很有把握，却只收进下方圆柱面。切到「孔几何候选」看看还缺了哪两张面。','面 6 是上方大孔壁，面 8 是过渡台肩，面 7 是下方小孔壁。三者共同描述一个柱形沉头孔。'],
 note:'孔径 7.19 mm · 沉孔直径 14.07 mm · 沉孔深 5.61 mm。尺寸来自几何候选。'},
 {switch:['改进前','面归属候选'],titles:['倒角被并进阶梯','分离倒角，重新判断轮廓'],
 tips:['面 2、4、7 被归到同一条查询。多收的倒角改变了轮廓，分类头把矩形通阶梯判成了斜面通阶梯。','网络学习倒角面的邻接关系，结合凸边支撑和内部边界证据，把面 2 单独分出。剩余面 4、7 重新分类为矩形通阶梯。'],
 note:'人工复核时先确认面集，再看类别。窄小的面也可能是阶梯底面，不能仅按面积拆分。'},
 {switch:['改进前','面归属候选'],titles:['同一次加工被拆成两组','跨过缺口，恢复同一实例'],
 tips:['两个预测都叫三角盲阶梯，但一个只剩面 15、16，另一个覆盖面 18、28、29。只看类别会漏掉这个错误。','候选用网络判断面之间的关联，再核查同一实体内的支撑平面。通过复核的两组面合成一个实例，保留原始查询来源。'],
 note:'相同方向不代表共面。两级阶梯若仅共享一个底面，不能据此直接合并。'}
];
function selectFace(id){
 picked=picked===id?null:id;
 if(picked!==null&&!(picked in palette))picked=null;
 document.querySelectorAll('.faceBtns button').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.face===picked)));
 $('faceNote').textContent=picked===null?'拖动旋转 · 点选彩色面 · Shift + 滚轮缩放':'面 '+picked+(caseId?'':' · '+surface[picked])+'　/　再次点选取消';
 partViewer.show(palette,isolated,picked)
}
function updateCase(reset=false){
 const conf=cases[caseId],row=demo.cases[caseId-1],items=caseId?row[variant?'predictions':'previous']:[variant?gnode:qnode];
 palette={};let info='';
 items.forEach((g,i)=>{
  const color=caseId?(i?amber:blue):variant?teal:blue;
  g.face_ids.forEach(id=>palette[id]=caseId?color:({6:blue,7:teal,8:amber})[id]);
  info+='<div class="partGroup"><b>'+(caseId?'<span class="swatch" style="background:'+color+'"></span>':'')+(caseId?classes[g.class_id]:g.label)+' · '+g.face_ids.length+' 张面</b><div class="faceBtns">'+g.face_ids.map(f=>'<button data-face="'+f+'"><span class="swatch" style="background:'+palette[f]+'"></span> 面 '+f+'</button>').join('')+'</div></div>'
 });
 $('caseMode').innerHTML=conf.switch.map((t,i)=>'<button data-value="'+i+'" aria-pressed="'+(i===variant)+'">'+t+'</button>').join('');
 $('caseInfo').innerHTML='<h3>'+conf.titles[variant]+'</h3><p>'+conf.tips[variant]+'</p>'+info+'<p class="note">'+conf.note+'</p><div class="filelabel">'+(caseId?row.id+'.step':demo.part)+'</div>';
 if(reset){
  partViewer.load(caseId?row.mesh:demo.mesh,caseId);
  isolated=caseId>0;$('isolate').setAttribute('aria-pressed',isolated)
 }
 selectFace(null)
}
bind($('caseTabs'),v=>{caseId=+v;variant=caseId?0:1;updateCase(true)});
bind($('caseMode'),v=>{variant=+v;updateCase()});
$('caseInfo').onclick=e=>{const b=e.target.closest('[data-face]');if(b)selectFace(+b.dataset.face)};
$('isolate').onclick=()=>{isolated=!isolated;$('isolate').setAttribute('aria-pressed',isolated);partViewer.show(palette,isolated,picked)};
$('resetCam').onclick=()=>{partViewer.reset();selectFace(null)};
updateCase(true);
function trainArt(k){
 let s=rect(1,1,262,128,'#eaf2ff','#dae7fa',10);
 if(k===0){
  for(let i=0;i<3;i++){
   const x=41+18*i,y=33-i*6;
   s+=rect(x,y,65,84,'white','#739fe5',4)+rect(x+10,y+11,45,19,'#bad5ff','none',2);
   for(let j=0;j<3;j++)s+=line(x+11,y+44+j*12,x+48,y+44+j*12,'#8eb6f5',3)
  }
  s+=line(145,62,162,62,blue,2)+path('M157 57L162 62L157 67','none',blue);
  for(let i=0;i<3;i++)s+=rect(172,23+i*29,62,23,[blue,teal,'#788aa6'][i],'none',4)+label(203,39+i*29,['训练','验证','测试'][i],13,'white',600)
 }else if(k===1){
  for(let n=0;n<2;n++)for(let i=0;i<9;i++){
   const x=24+(i%3)*26+n*139,y=28+Math.floor(i/3)*26,hidden=!n&&[1,3,5,8].includes(i);
   s+=rect(x,y,22,22,hidden?'white':(i%4?blue:'#7da8ff'),hidden?'#a1bbe3':'none',3);
   if(hidden)s+=label(x+11,y+16,'?',14,gray,600)
  }
  s+=path('M111 64H151M145 58L151 64L145 70','none',blue,2);
 }else if(k===2){
  const c=[blue,teal,'#d57f22'];[2,0,1].forEach((a,i)=>{
   let y=25+i*29,z=25+a*29;
   s+=rect(23,y,63,22,'white',c[i],5)+label(54,y+15,'Q '+(i+1),13,c[i],600);
   s+=line(86,y+11,176,z+11,c[i],2)+rect(176,z,63,22,c[i],'none',5)+label(207,z+16,'实例 '+(a+1),12,'white',600)
  })
 }else{
  s+=path('M36 21V100H236','none',gray,1.5);
  for(const x of [30,55,80])s+=line(37,x,234,x,'#bfd0eb',1,dash);
  s+=path('M39 87Q57 78 71 62T120 45T159 31T210 28H230','none',blue,3)+circle(185,27,5,teal,'white',2)+line(185,31,185,99,teal,1,dash);
  s+=label(100,25,'验证 PQ',13,blue,650)+label(143,118,'训练轮次（示意）',12,gray)
 }
 return svg(s,['标注和划分','遮挡和重建','一对一匹配','验证选择'][k],264,130)
}
const training=[
 ['建立真值','MFInstSeg 提供逐面类别和同实例关系矩阵。校验面序、实例是否重叠和文件哈希，划分训练、验证、测试集。有几何家族信息时按家族隔离。','src/instances/data.py'],
 ['可选的预训练','只用训练集，遮住部分面的输入属性，让编码器根据邻居重建它们。这个过程叫掩码自编码，能为后续监督训练提供初始参数。','src/instances/pretraining.py'],
 ['给候选配对','用 SciPy 的匈牙利算法，把候选与真值一对一配对。类别错误、掩码逐面错误和重叠不足分别计入损失，还会监督面语义和物理边界。','src/instances/losses.py'],
 ['验证并冻结','AdamW 根据误差更新权重。用验证集选模型与阈值，保存 best.pt。锁定测试只用于最终评估，发现弱点后回到开发数据改进。','src/instances/training.py']
];
$('trainingFlow').innerHTML=training.map(([title,text,file],i)=>'<section>'+trainArt(i)+'<h3><span>'+pad(i+1)+'</span>'+title+'</h3><p>'+text+'</p>'+src(file)+'</section>').join('');
const mask=new Set([2,4,7]);
function scoreMask(){
 const hits=Number(mask.has(4))+Number(mask.has(7)),union=2+Number(mask.has(2)),iou=hits/union;
 $('iouInput').innerHTML=[2,4,7].map(i=>'<button data-value="'+i+'" aria-pressed="'+mask.has(i)+'">面 '+i+'<small>'+(i===2?'倒角':'阶梯')+' · '+(mask.has(i)?'已选':'未选')+'</small></button>').join('');
 $('iouResult').innerHTML='<strong>IoU = '+hits+' / '+union+' = '+(iou*100).toFixed(1)+'%</strong><div class="bar"><span style="width:'+iou*100+'%"></span></div>'+
 '假设类别已判对。'+(iou===1?'面集完全一致，三种口径均可匹配。':iou>.5?'通过 F1@0.5 和 PQ 配对，未通过精确面集匹配。':iou===.5?'恰好通过 F1@0.5，未通过 PQ 配对或精确面集匹配。':'重叠不足，无法匹配到这个阶梯。')
}
$('iouInput').onclick=e=>{const b=e.target.closest('button');if(!b)return;const id=+b.dataset.value;mask.has(id)?mask.delete(id):mask.add(id);scoreMask();$('iouInput').querySelector('[data-value="'+id+'"]').focus({preventScroll:true})};
scoreMask();
const modules=[
 ['推理','追踪一次识别','统一入口、分实体计算和结果拼装','Python · PyTorch','src/inference.py','scripts/infer_step_mfcadpp.py'],
 ['推理','读零件与分实体','STEP 解析、面编号及面与实体的归属','Open CASCADE · pythonOCC','src/parsing/step_parser.py','src/holes/solids.py'],
 ['推理','提取局部形状','局部参考系、曲面采样、射线与探针','NumPy · 几何求交','src/parsing/lrf_builder.py','src/parsing/fov_raycaster.py'],
 ['推理','融合五路输入','学习特征门控，补充孔几何证据','PyTorch · MLP · CNN','src/parsing/face_tokenizer.py','src/holes/evidence.py'],
 ['推理','构建面图并排序','记录共边与共轴关系，生成 DFS 顺序','AAG · NumPy · DFS','src/encoding/aag_builder.py','src/encoding/dfs_linearizer.py'],
 ['推理','理解局部与全局','先聚合邻居，再使用拓扑偏置注意力','PyTorch · GAT · Transformer','src/encoding/brep_gat.py','src/encoding/transformer_encoder.py'],
 ['推理','预测实例与分配面','查询分类、掩码竞争、辅助边界头','Transformer Decoder · PyTorch','src/instances/model.py','src/instances/decoding.py'],
 ['推理','核对孔与测量','组合孔段、孔口和材料证据，核对面集','pythonOCC · NumPy','src/holes/recognizer.py','src/holes/unified.py'],
 ['推理','区分孔的细节','核对截面变径、螺旋边和实体牙形','B-Rep · 几何计算','src/holes/bore_profile.py','src/holes/thread_geometry.py'],
 ['推理','研究阶梯候选','可选的类别复判、分离倒角与连接片段','PyTorch · 二分类网络','src/instances/step_contour.py','src/instances/step_ownership.py'],
 ['训练','生成练习数据','构造带标注的参数化零件与装配体','pythonOCC · 布尔运算','src/dataset/step_generator.py','src/dataset/assembly_benchmark.py'],
 ['训练','准备公开数据','审计标签、冻结清单、核对面序和缓存','MFInstSeg · JSON · SHA-256','scripts/audit_mfinstseg.py','src/instances/data.py'],
 ['训练','预训练与监督学习','掩码属性重建、实例匹配、联合损失','PyTorch · SciPy · BCE · Dice','src/instances/pretraining.py','src/instances/losses.py'],
 ['训练','运行与评估','训练、验证选优、冻结阈值与指标','AdamW · IoU · F1 · PQ','scripts/train_instances.py','src/instances/metrics.py'],
 ['训练','评估非孔特征','分项基线、错误面集和阶梯复核','Python · 配对统计','scripts/report_nonhole_baseline.py','scripts/evaluate_step_ownership.py'],
 ['应用','运行网页工作台','接收上传，渲染、选面与导出','Python HTTP · JavaScript · Three.js','web_25class.py','web/app.js'],
 ['应用','查询证据与关系','构建语义图，按来源查询特征和测量','Python · JSON','src/semantics/graph.py','src/semantics/query.py'],
 ['应用','可选的本地问答','按语义图执行查询，用面号定位结果','Ollama · 本地规则','src/cad_chat.py','src/cad_answer.py'],
 ['应用','可选的 Agent 工作区','保存识别快照、对照件和待审草稿','Python · SQLite · 文件存储','src/agent_workspace.py','src/agent_actions.py']
];
let filter='全部';
function map(){
 const key=$('codeSearch').value.trim().toLowerCase();
 const found=modules.filter(r=>(filter==='全部'||filter===r[0])&&r.join(' ').toLowerCase().includes(key));
 $('mapRows').innerHTML=found.map(([_,task,detail,stack,...files])=>'<div class="mapRow"><div><b>'+task+'</b><p>'+detail+'</p></div><div>'+stack+'</div><div>'+files.map(src).join('')+'</div></div>').join('')||'<p class="note">没有匹配项。请缩短关键词，或切换到「全部」。</p>';
}
bind($('mapFilters'),v=>{filter=v;map()});$('codeSearch').oninput=map;map();
$('more').innerHTML=portable?'点击文件路径可以复制。请在项目根目录查找对应文件。':'<a href="../../README.md">项目说明 ↗</a><a href="../统一加工特征识别.md">统一识别 ↗</a><a href="../阶梯面集归属与截断复核.md">阶梯实验 ↗</a><a href="../实例分割实验与标注指南.md">训练与标注 ↗</a><a href="../工艺语义与本地对话.md">工艺语义与对话 ↗</a>';
const glossary=[
 ['STEP / STP','保存和交换 CAD 几何的文件格式。文件提供零件形状，通常不能直接读出完整的加工历史。'],
 ['B-Rep · 边界表示','用相接的曲面、边和顶点来描述实体边界。例如圆柱面仍然保有数学上的曲面信息。'],
 ['实体、面和面号','一个零件文件可包含多个实体。每个实体由面围成。项目从 0 开始给规范面编号，必须结合当前 STEP 版本使用。'],
 ['加工特征与实例','“直通孔”是类别，某个具体的孔是一个实例。两个相同的孔应当有不同的实例 ID。'],
 ['掩码 Mask','实例包含哪些面。9 张面里只选面 7，就可以写成面集 [7]。'],
 ['Token · 面向量','把一张面的多种描述融合成一串数字，便于神经网络计算。默认模型每张面用 256 个数。'],
 ['LRF 与 UV','LRF 是局部参考系，让局部方向有可比性。UV 是曲面上的二维参数，可以用来规律地采样。'],
 ['AAG · 属性邻接图','用节点记录面、用边记录关系。物理边看是否共边，虚拟共轴关系看是否有共同轴线。'],
 ['DFS · 深度优先搜索','沿一条分支尽量走到底，再回头探索其他分支。用于给面图排序，不改变规范面号。'],
 ['GAT · 图注意力网络','根据邻面和连接属性，学习每个邻居应该贡献多少信息。'],
 ['Transformer · 注意力模型','比较多个位置之间的联系。这里既用于跨面理解形状，也用于产生特征实例。'],
 ['Query · 实例查询','可学习的候选位置。每条查询同时给出一个类别和一个掩码，也可以预测为空。'],
 ['语义图','识别之后用来记录证据的结构。面图描述输入几何，语义图描述识别结果、来源与关系。'],
 ['权重 / checkpoint','神经网络在训练中学到的参数。项目的 .pt 文件还会保存模型结构、阈值与训练来源。'],
 ['真值 GT / MFInstSeg','真值是用于监督和对照的标注。MFInstSeg 是本项目使用的公开加工特征实例分割数据集。'],
 ['MAE · 掩码自编码','遮住输入的一部分，让网络尝试补全，以此学习形状。属于可选训练步骤。'],
 ['BCE 与 Dice','两种掩码损失。BCE 逐面检查归属，Dice 从整个集合看预测和标注的重叠。'],
 ['IoU · 交并比','两个面集共同包含的面数除以它们合起来的不同面数。比较两个预测来源时，IoU 表示一致程度。'],
 ['F1 与 PQ','F1 综合考虑误检与漏检。PQ 还把配对后面集重叠的程度算进去。两者都要注明评估范围。'],
 ['错拆、错并','错拆是同一个真值实例被分到多个预测实例，错并是一个预测包含多个真值实例的面。'],
 ['JSON','有层次的文本数据格式。实例列表、面号、尺寸、证据来源等都能放在一个文件里。']
];
function terms(){
 const key=$('glossSearch').value.trim().toLowerCase();
 $('terms').innerHTML=glossary.filter(r=>r.join(' ').toLowerCase().includes(key)).map(([t,d])=>'<dt>'+t+'</dt><dd>'+d+'</dd>').join('')||'<p>未找到该术语，请换个关键词。</p>';
 $('terms').scrollTop=0
}
$('openGloss').onclick=()=>{$('glossSearch').value='';terms();$('gloss').showModal();$('glossSearch').focus()};
$('closeGloss').onclick=()=>$('gloss').close();$('glossSearch').oninput=terms;
const questions=[
 ['面 6 和面 7 共轴，是否一定共享一条边？',['一定共享','不一定共享'],1,'示例中两张圆柱面被面 8 隔开。共轴和物理共边是两种关系。'],
 ['查询和几何候选各给出一条记录，能直接算两个孔吗？',['不能，需要对照面集和来源','可以，每条记录就是一个孔'],0,'两个来源在面 7 上重叠。先说明统计来源，再判断是否是同一处结构。'],
 ['整体类别判断正确，但一个阶梯被分成两个实例，要查什么？',['只查类别分数','查面集、关联与错拆记录'],1,'逐面类别正确并不能保证实例分组正确。要把预测面集与同版本的实例标注配对。']
];
let qi=0,correct=0;
function quiz(){
 const [question,options,key,why]=questions[qi],panel=$('quizBody');
 panel.innerHTML='<div class="kicker">'+pad(qi+1)+' / 03</div><h3>'+question+'</h3>'+options.map((t,i)=>'<button data-answer="'+i+'">'+t+'</button>').join('')+'<div id="feedback" aria-live="polite"></div>';
 panel.querySelectorAll('button').forEach(b=>b.onclick=()=>{
  const ok=+b.dataset.answer===key;if(ok)correct++;
  panel.querySelectorAll('button').forEach((v,i)=>{v.disabled=true;if(i===key)v.classList.add('good')});
  $('feedback').innerHTML='<p>'+(ok?'答对了。':'再看一下。')+why+'</p><button class="nextQ">'+(qi===2?'答对 '+correct+' / 3 · 再练一次':'下一题 →')+'</button>';
  panel.querySelector('.nextQ').onclick=()=>{qi=(qi+1)%3;if(!qi)correct=0;quiz()}
 })
}
quiz();
const chapters=Array.from(document.querySelectorAll('nav a'));
function scrollState(){
 const edge=document.querySelector('header').offsetHeight+90;
 const active=chapters.filter(a=>document.querySelector(a.hash).getBoundingClientRect().top<=edge).at(-1);
 chapters.forEach(a=>a.classList.toggle('active',a===active));
 $('progress').style.width=(100*window.scrollY/Math.max(document.documentElement.scrollHeight-innerHeight,1))+'%'
}
window.addEventListener('scroll',scrollState,{passive:true});window.addEventListener('resize',scrollState);
navigate();scrollState();
