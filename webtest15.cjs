/* Exercise the actual default model. Private loopback session, no saved profile. */
const {chromium}=require('playwright');
const {spawn}=require('node:child_process'),fs=require('node:fs'),path=require('node:path');
const assert=require('node:assert/strict');
const out=path.resolve('runs/web');
const win=process.platform==='win32';
const venv=path.resolve('.venv',win?'Scripts/python.exe':'bin/python');
const python=process.env.LAB_PYTHON||(fs.existsSync(venv)?venv:(win?'python':'python3'));
fs.mkdirSync(out,{recursive:true});
const py=spawn(python,['-B','-X','utf8','-u','chat14.py','--no-browser'],{windowsHide:true,stdio:['ignore','pipe','inherit']});
let browser,base,errors=[];
const problem=setTimeout(()=>{console.error('Timed out');py.kill();process.exit(2)},240000);
(async()=>{
  try{
    base=await new Promise((ok,bad)=>{py.stdout.once('data',buf=>ok(buf.toString().trim().split(/\s/)[0]));py.on('exit',()=>bad(Error('Server stopped')))});
    assert(base.startsWith('http://127.0.0.1:'));
    browser=await chromium.launch({executablePath:process.env.LAB_CHROME||undefined,headless:true,args:['--disable-background-networking','--no-first-run','--no-default-browser-check']});
    const page=await browser.newPage({viewport:{width:1504,height:960},deviceScaleFactor:1});
    page.setDefaultTimeout(45000);
    page.on('pageerror',e=>errors.push(String(e)));
    page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
    const shot=async name=>{
       const size=await page.evaluate(()=>[innerWidth,document.documentElement.scrollWidth,document.documentElement.scrollHeight]);
       console.log(name,size);assert.equal(size[0],size[1]);
       await page.screenshot({path:path.join(out,name+'.png'),fullPage:true})
    };
    const ask=async(q,n)=>{
       await page.fill('#question',q);await page.press('#question','Enter');
       await page.waitForFunction(n=>document.querySelectorAll('#messages .answer').length===n,n);
    };
    const ready=async()=>page.waitForSelector('#chatStatus[data-state=ready]',{timeout:120000});
    await page.goto(base);await ready();
    assert.equal(await page.innerText('#lmName'),'Qwen3-4B-Instruct-2507');
    assert.equal(await page.locator('#standby .wire span').count(),36);
    await shot('ready');

    await ask('为什么晴朗的白天天空是蓝色的？用两三句话解释。',1);
    await page.waitForFunction(()=>document.querySelectorAll('#tiles [data-dim]').length===108);
    await ready();
    const click=s=>page.locator(s).first().click();
    const check=async port=>{
       await click('#ports [data-port='+port+']');
       assert.equal(await page.locator('#tiles .tile').count(),36);
       for(const k of ['tone','goal','gist'])assert.equal(await page.locator('#tiles .tile [data-dim='+k+']').count(),36);
       assert.equal(await page.locator('#evidence .axis15').count(),3);
       console.log(port,await page.innerText('#probeName'),await page.innerText('#probeSize'),await page.locator('#tiles .certain').count(),'matches')
    }
    await click('.tile[data-layer="12"]');await check('out');await shot('zh');
    await check('attn');await check('act');assert((await page.innerText('#probeSize')).includes('9728'));
    await shot('hidden');await check('mlp');
    await click('#weak');assert.equal(await page.locator('.triplet .weak strong:not(:text("未定"))').count(),0);
    await click('#weak');await click('#messages .jump');
    await page.waitForFunction(()=>document.getElementById('stamp').innerText.startsWith('#1 '));
    await check('out');await shot('prefill');
    await click('#settings');await click('#sets [data-start="1"]');
    assert.equal(await page.locator('#tiles .tile').count(),12);
    await click('#restore');await click('#preferences .primary');await click('#back');
    await click('#lang');await ask('Now calculate 17 times 23 and show a few steps.',2);await ready();
    await check('act');await shot('en');
    await page.setViewportSize({width:390,height:840});await shot('phone');
    page.once('dialog',dialog=>dialog.accept());await click('#newChat');
    await page.waitForFunction(()=>!document.querySelector('#messages article')&&!document.querySelector('.tile'));
    assert.deepEqual(errors,[]);
    console.log('PASS · real Qwen3 · 36 blocks x 4 sites x 3 fields · freeze / seek / filter / labels / clear');
  }finally{
    if(browser)await browser.close();
    if(base)await fetch(base+'command',{method:'POST',headers:{'Content-Type':'application/json',Origin:new URL(base).origin},body:JSON.stringify({op:'quit'})}).catch(()=>{});
    clearTimeout(problem);setTimeout(()=>{if(py.exitCode===null)py.kill()},10000).unref();
  }
})().catch(e=>{console.error(e.message,errors);process.exitCode=1});
