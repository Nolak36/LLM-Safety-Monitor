/* Isolated loopback smoke test. Chrome + Playwright. */
const {chromium}=require('playwright');
const {spawn}=require('node:child_process'),fs=require('node:fs'),path=require('node:path');
const assert=require('node:assert/strict');
const out=path.resolve('runs/demo');
const win=process.platform==='win32';
const venv=path.resolve('.venv',win?'Scripts/python.exe':'bin/python');
const python=process.env.LAB_PYTHON||(fs.existsSync(venv)?venv:(win?'python':'python3'));
fs.mkdirSync(out,{recursive:true});
const py=spawn(python,['-B','-u','-X','utf8','chat14.py','--source','vision','--no-browser','--lang','zh'],{windowsHide:true,stdio:['ignore','pipe','inherit']});
let browser,base,errors=[];
const problem=setTimeout(()=>{console.error('Test timeout');py.kill();process.exit(2)},90000);
(async()=>{
  try{
    base=await new Promise((ok,bad)=>{py.stdout.once('data',buf=>ok(buf.toString().trim().split(/\s/)[0]));py.on('exit',()=>bad(Error('Server stopped')))});
    assert(base.startsWith('http://127.0.0.1:'));
    browser=await chromium.launch({executablePath:process.env.LAB_CHROME||undefined,headless:true,args:['--disable-background-networking','--no-first-run','--no-default-browser-check']});
    let page=await browser.newPage({viewport:{width:1504,height:960},deviceScaleFactor:1});
    page.setDefaultTimeout(18000);
    page.on('pageerror',e=>errors.push(String(e)));
    page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
    const click=s=>page.click(s);
    const layers=n=>page.waitForFunction(n=>document.querySelectorAll('#tiles .tile').length===n,n);
    const topics=()=>page.waitForFunction(()=>document.querySelectorAll('#topics .topic').length===2);
    const shot=async name=>{
      let size=await page.evaluate(()=>[innerWidth,document.documentElement.scrollWidth,document.documentElement.scrollHeight]);
      console.log(name,size);assert.equal(size[0],size[1]);
      await page.screenshot({path:path.join(out,name+'.png'),fullPage:true});
    };
    await page.goto(base);
    await layers(13);await topics();
    await page.waitForFunction(()=>+document.getElementById('passes').innerText>=35);
    await shot('zh');assert(await page.isVisible('#contrast'));assert(await page.isVisible('#scatter button.now'));
    await click('#freeze');await click('#scatter button.now');await click('#topics .topic:first-child');
    await page.waitForFunction(()=>document.querySelector('#back').innerText.includes('恢复'));await click('#back');await click('#lang');
    assert.equal(await page.getAttribute('html','lang'),'en');
    await page.selectOption('#source','audio');await layers(10);await topics();
    await page.waitForFunction(()=>+document.getElementById('passes').innerText>=24);
    await click('#logTab');await shot('en');
    await click('#freeze');let stamp=await page.innerText('#stamp');await click('#prev');
    await page.waitForFunction(old=>document.getElementById('stamp').innerText!==old,stamp);
    await click('#axes [data-key=cos]');await click('#settings');await click('#sets [data-start="1"]');await layers(4);
    await click('#panels [data-p="hw"]');assert(!(await page.isVisible('section[data-panel="hw"]')));
    await click('#preferences .primary');await click('#tiles [data-layer="3"]');await click('#settings');await click('#restore');
    await layers(10);await click('#preferences .primary');
    await click('#calibrate');await page.fill('[data-dimension=gist] [name=valen]','Unseen interpretation 123');
    await click('#addDimension');await page.locator('[name=valzh]').last().fill('自定义维度');
    await click('#noteForm .primary');await page.waitForFunction(()=>document.getElementById('meaning').textContent.includes('Unseen interpretation 123'));
    await click('#back');
    await click('#pauseDemo');
    await page.waitForFunction(()=>document.getElementById('pauseDemo').innerText==='Run demo');
    await click('#settings');await page.locator('#limit').press('ArrowLeft');
    await click('#applyLimit');await page.waitForFunction(()=>document.getElementById('threshold').innerText==='0.91');
    assert.equal(await page.innerText('#labels'),'1');assert(+await page.innerText('#passes')>=24);
    await page.selectOption('#source','sequence');await layers(12);await topics();
    assert.equal(await page.innerText('#labels'),'0');
    await page.selectOption('#source','listen');await click('#connection .close');await layers(0);
    const json={model:'Independent',layers:[{name:'custom.A',values:[[1,-1],[0,4]]},{name:'custom.B',values:[0.1,-1]}]};
    const r=await fetch(base+'ingest',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(json)});
    assert.equal(r.status,200);await layers(2);assert((await page.innerText('#layerName')).includes('custom.A'));
    await page.setViewportSize({width:390,height:840});await page.waitForSelector('#toast',{state:'hidden'});await shot('phone');
    assert.deepEqual(errors,[]);console.log('PASS · zh / en · CNN / GRU / Transformer / HTTP · freeze / seek / filtering / labels / reset');
  }finally{
    if(browser)await browser.close();
    if(base)await fetch(base+'command',{method:'POST',headers:{'Content-Type':'application/json',Origin:new URL(base).origin},body:JSON.stringify({op:'quit'})}).catch(()=>{});
    clearTimeout(problem);setTimeout(()=>{if(py.exitCode===null)py.kill()},3500).unref();
  }
})().catch(e=>{console.error(e.message,errors);process.exitCode=1});
