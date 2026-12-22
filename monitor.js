'use strict';
const $=id=>document.getElementById(id);
const txt=(id,x)=>{$(id).textContent=x??'—'};
const safe=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=(n,k=1)=>n==null?'—':n.toFixed(k);
const num=n=>n==null?'—':n.toLocaleString('en-US');
const pad=n=>String(n).padStart(2,'0');
const icons={
pause:'M8 5v14M16 5v14',play:'M6 4l13 8-13 8z',power:'M12 2v10M6 5a9 9 0 1 0 12 0',
sliders:'M3 7h4m4 0h10M3 17h10m4 0h4M7 4v6h4V4zM13 14v6h4v-6z',
info:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 11v5m0-9v.4',
pulse:'M2 12h5l3-9 4 18 3-9h5',chip:'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
box:'M3 7l9-5 9 5v10l-9 5-9-5zM3 7l9 5 9-5M12 12v10',layers:'M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
filter:'M3 5h18l-7 8v5l-4 2v-7z',left:'M15 6l-6 6 6 6',right:'M9 6l6 6-6 6',
chat:'M4 4h16v13H9l-5 4zM8 9h8m-8 4h5',clear:'M4 6h16M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7',
send:'M12 20V4m-7 7 7-7 7 7',trend:'M2 18l7-8 4 4 8-10m-6 0h6v6',
branch:'M7 6v12m0-5q10 0 10-7M9 4a2 2 0 1 1-4 0 2 2 0 1 1 4 0M19 4a2 2 0 1 1-4 0 2 2 0 1 1 4 0M9 20a2 2 0 1 1-4 0 2 2 0 1 1 4 0',
wave:'M3 10v4m4-8v12m5-16v20m5-16v12m4-8v4'
};
const icon=name=>'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+icons[name]+'"/></svg>';
document.querySelectorAll('[data-icon]').forEach(i=>i.innerHTML=icon(i.dataset.icon));

let data=null,display=null,freeze=false,stopped=false,selected=1,scrollKey='',serial=0,toastID,axis='rms',lang='zh',initialized=false,selection=null,epoch=-1,layerCount=-1,tagFrame=null;
const T=(zh,en)=>lang==='zh'?zh:en;
const tr=s=>T(...s.split('|'));
const copy=x=>x?.[lang]||x?.zh||x?.en||'';
const pattern=n=>n?'P'+pad(n):'—';
const value=n=>n==null?'—':Number(n.toPrecision(3)).toString();
const shape=a=>a?.length?a.join('×'):'–';
const titles={perf:'前向性能|Performance',hw:'硬件负载|System load',memory:'采集会话|Capture session',layers:'逐层激活|Layer activity',events:'轨迹与输出|Trajectory & output',input:'输入预览|Input preview',topics:'前两种模式|Top two patterns',latent:'层内活动|Internal activity'};
const sources={vision:'图像 · 卷积网络|Image · CNN',audio:'波形 · 一维卷积 + GRU|Wave · Conv1D + GRU',sequence:'符号序列 · Transformer|Symbols · Transformer',listen:'外部数据 · HTTP|External · HTTP'};
const fields={tone:'心情（语气推测）|Mood (tone estimate)',goal:'目的|Purpose',gist:'大意|Gist'};
const enabled=new Set(Object.keys(titles));
const isDemo=d=>['vision','audio','sequence'].includes(d?.source);
const metric=(name,n)=>'<span>'+safe(name)+'</span><b>'+safe(n)+'</b>';
function toast(msg){txt('toast',msg);$('toast').hidden=false;clearTimeout(toastID);toastID=setTimeout(()=>$('toast').hidden=true,3000)}
async function command(op,arg){
 try{
  let r=await fetch('command',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({op,arg})});
  if(r.status===410)throw Error(T('此帧已移出记录','Pass expired'));
  if(!r.ok)throw Error(T('操作未完成，请检查数据','Request failed. Check your data.'));
  return true
 }catch(e){toast(e.message);return false}
}
function language(l){
 lang=l;document.documentElement.lang=T('zh-CN','en');document.title='LLM Safety Monitor · '+T('编码监视器','Encoding Monitor');
 document.querySelectorAll('[data-t]').forEach(e=>e.textContent=tr(e.dataset.t));
 txt('lang',T('English','中文'));
 $('source').innerHTML=Object.entries(sources).map(([k,v])=>'<option value="'+k+'">'+tr(v)+'</option>').join('');
 $('panels').innerHTML=Object.entries(titles).map(([k,v])=>'<label><input type="checkbox" data-p="'+k+'">'+tr(v)+'</label>').join('');
 $('helpText').innerHTML=T(
 '<h3>每层的心情、目的、大意</h3><p>每个位置均从当前模型实际前向读取，按同一位置、同一维度的参考样本做比较。预填充取最近至多 32 个有效位置均值。生成时用当前向量更新该点的指数移动平均，新帧权重 1/8。心情指表达语气的关联。参考样本可在 references15.json 中调整。? 表示首位余弦低于 0.08、前两项差值低于 0.025 或该点留出命中未超过随机基线。留出检查使用独立示例，不表示实际问答的准确率。子层的 RMS、零值占比与相邻相似度取自相应位置的汇聚向量。</p><h3>模式如何产生</h3><p>从输入进入模型开始，按执行顺序采集模块输出。每层数值压缩为带方向的特征，各层等权拼接。与当前中心的余弦相似度低于阈值时新建模式，近 96 个有效样本以外的观测退出。模式编号没有预置语义。相同计数以最近出现者优先。</p><h3>内部数据与解释</h3><p>RMS 是激活均方根，零值占比反映稀疏度，相似度比较同一层相邻两次的方向。橙白色柱显示压缩向量的正负分量。曲线按层缩放。幅度不代表重要性，也不能证明主观感受。</p><p>“添加含义”可建立自由标注。达到匹配门槛才显示示例含义。仅凭数值无法识别的心情、目的会留空。示例网络未训练，输入说明来自信号发生器。</p><h3>编码轨迹</h3><p>横纵轴为当前窗口的前两个主成分，独立缩放。旁边标注各自解释的方差比例。每点对应一次前向，依次连线，前两组用橙色和米色区分。轴随窗口更新，不能直接当作固定概念或跨窗口比较。</p><h3>运行</h3><p>冻结只暂停显示。层筛选不改变聚类。切换网络或执行路径会重置窗口。修改阈值可用现有帧重新分组。电源按钮只关闭监控，不结束外部模型。</p>',
 '<h3>Per-layer matches</h3><p>Each site is compared with its own reference examples. The initial mean covers up to 32 recent valid positions. Decode updates use a moving average with weight 1/8 on the new vector. Tone is a reference match. Extend references15.json to define new labels. ? marks a low score (below .08), small margin (below .025) or weak held-out check. Checks on reference examples do not measure conversation accuracy. Sublayer RMS, zero fraction and cosine come from the corresponding pooled vector.</p><h3>How patterns form</h3><p>Module outputs are recorded in execution order. Signed sketches are normalized per layer and combined with equal weight. A new pattern starts when no live centroid reaches the cosine cutoff. The window holds up to 96 valid passes. Ties favor recent activity. IDs have no prescribed meaning.</p><h3>Reading the data</h3><p>RMS measures magnitude. Zeros measure sparsity. Cosine compares the same layer across adjacent calls. Orange and white bars indicate signed sketch components. Traces use independent scales. Magnitude does not establish importance or subjective experience.</p><p>Label a pass with any supported interpretation. A label is shown only on a close match. Uncalibrated tone and purpose stay unknown. Demo networks are untrained. Captions come from the input generator.</p><h3>Trajectory</h3><p>The axes are the first two principal components of this window, scaled separately. Variance shows their coverage. Points connect successive passes. Orange and ivory mark the top two groups. Axes can change with the window and have no fixed semantic meaning.</p><h3>Controls</h3><p>Freeze affects display only. Layer filtering does not change clustering. Changing networks or execution paths clears history. A cutoff change replays retained frames. Power closes the monitor, not an external model.</p>');
 scrollKey='';layout();if(data){controls();render(display||data)}
}
function layout(){
 document.querySelectorAll('[data-p]').forEach(e=>e.checked=enabled.has(e.dataset.p));
 $('allPanels').checked=enabled.size===Object.keys(titles).length;
 document.querySelectorAll('[data-panel]').forEach(e=>e.hidden=!enabled.has(e.dataset.panel));
 let cols=[];
 for(const [k,fr] of [['left','.80fr'],['core','1.93fr'],['right','1.13fr']]){
   let el=$(k);el.hidden=!el.querySelector('section:not([hidden])');if(!el.hidden)cols.push(fr)
 }
 document.querySelector('main').style.gridTemplateColumns=window.innerWidth>1095&&cols.length<3?(cols.length===1?'100%':cols.join(' ')):'';
}
function layers(n){
 if(n!==layerCount){selection=new Set(Array.from({length:n},(_,i)=>i+1));layerCount=n;selected=Math.min(1,n)}
 if(!selection.has(selected))selected=Math.min(...selection);
 const list=[...selection].sort((a,b)=>a-b);
 txt('nLayers',list.length+' / '+n);
 $('tiles').style.setProperty('--cols',Math.min(list.length>24?6:list.length>12?5:4,Math.max(1,list.length)));
 $('tiles').innerHTML=list.map(k=>'<button class="tile" data-layer="'+k+'"><b>'+pad(k)+'</b><span></span><em></em><svg viewBox="0 0 90 20" preserveAspectRatio="none"><path fill="#ff801e33"/><path fill="none" stroke="#ff8c37" stroke-width="1.35" vector-effect="non-scaling-stroke"/></svg><u><i></i><i></i></u></button>').join('');
 $('tiles').classList.toggle('many',list.length>24);
 $('layerList').innerHTML=Array.from({length:n},(_,i)=>'<label><input type="checkbox" data-n="'+(i+1)+'" '+(selection.has(i+1)?'checked':'')+'>'+pad(i+1)+'</label>').join('');
 $('allLayers').checked=list.length===n;
 const step=n>60?24:Math.max(1,Math.ceil(n/3));
 $('sets').innerHTML=Array.from({length:Math.ceil(n/step)},(_,i)=>'<button data-start="'+(i*step+1)+'" data-end="'+Math.min(n,(i+1)*step)+'">'+pad(i*step+1)+'–'+pad(Math.min(n,(i+1)*step))+'</button>').join('');
}
function showSettings(){
 $('limit').value=data?.threshold||.92;txt('limitVal',$('limit').value);
 $('preferences').showModal()
}
function redraw(){layers(Math.max(0,layerCount));if(display)frame(display.frame)}
$('limit').oninput=()=>txt('limitVal',$('limit').value);
$('applyLimit').onclick=async()=>{if(data&&+data.threshold!==+$('limit').value&&await command('threshold',+$('limit').value)){$('preferences').close();resume()}};
$('panels').onchange=e=>{let k=e.target.dataset.p;if(e.target.checked)enabled.add(k);else enabled.delete(k);if(!enabled.size)enabled.add(k);layout()};
$('allPanels').onchange=e=>{enabled.clear();(e.target.checked?Object.keys(titles):['layers']).forEach(k=>enabled.add(k));layout()};
$('allLayers').onchange=e=>{if(!e.target.checked&&selected>0)selection=new Set([selected]);else layerCount=-1;layers(display?.frame?.rows.length||0);if(display)frame(display.frame)};
$('layerList').onchange=e=>{let n=+e.target.dataset.n;if(e.target.checked)selection.add(n);else if(selection.size>1)selection.delete(n);redraw()};
$('sets').onclick=e=>{if(!e.target.dataset.start)return;selection.clear();for(let i=+e.target.dataset.start;i<=+e.target.dataset.end;i++)selection.add(i);redraw()};
$('restore').onclick=()=>{Object.keys(titles).forEach(k=>enabled.add(k));layerCount=-1;layout();if(display)frame(display.frame)};
function plot(items){
 let vals=Array(60).fill(0).concat(items).slice(-60),max=Math.max(5,Math.ceil(Math.max(...vals)/5)*5);
 let d=vals.map((v,i)=>(i?'L':'M')+(i*300/59).toFixed(1)+' '+(96-94*v/max).toFixed(1)).join(' ');
 $('plot').innerHTML='<defs><linearGradient id="fade" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#ff7411" stop-opacity=".42"/><stop offset="1" stop-color="#ff7411" stop-opacity=".05"/></linearGradient></defs><path d="'+d+'V98H0Z" fill="url(#fade)"/><path d="'+d+'" fill="none" stroke="#ff801e" stroke-width="2" vector-effect="non-scaling-stroke"/>';
 txt('max',max)
}
const track=(p,hot=true)=>'<div class="track '+(hot?'hot':'')+'"><div style="width:'+Math.max(0,Math.min(100,p||0))+'%"></div></div>';

function metrics(d){
 const h=d.hw;
 txt('clock',[Math.floor(d.elapsed/3600),Math.floor(d.elapsed/60)%60,d.elapsed%60].map(pad).join(':'));
 txt('speed',num(d.rate));txt('adapter',d.adapter);plot(d.graph);
 txt('duration',d.frame?fmt(d.frame.ms,2)+' ms':'—');txt('p95',d.p95==null?'—':fmt(d.p95,2)+' ms');
 $('meter').innerHTML=[['GPU',h.gpu],['CPU',h.cpu],[T('显存','VRAM'),h.vram,h.vram_total],[T('内存','RAM'),h.ram,h.ram_total]].map(([label,n,total],i)=>{
 let bar=total?100*n/total:n,val=n==null?'—':total?fmt(n)+' / '+fmt(total)+' GiB':fmt(n,0)+'%';
 return '<div class="row">'+metric(label,val)+'</div>'+track(bar,i===0||i===2)
 }).join('');
 txt('device',h.name||T('无可用 GPU 计数器','GPU counters unavailable'));
 txt('passes',num(d.captured));txt('groups',d.topics.groups);txt('labels',d.labels);
 txt('kept',(d.bounds.length?d.bounds[1]-d.bounds[0]+1:0)+' / '+d.capacity);txt('threshold',fmt(d.threshold,2));
}
function explainMeta(m){
 return T('第 '+m.strong+' 层幅度最高，RMS 为 '+value(m.rms)+'。','Layer '+m.strong+' has the highest RMS ('+value(m.rms)+').')+
 (m.shift?T('第 '+m.shift+' 层方向变化最大。',' Direction shifted most at layer '+m.shift+'.'):'')
}
function trends(d){
 const t=d.topics;txt('denom',T(t.total+' 次',t.total+(t.total===1?' pass':' passes')));
 const diff=t.contrast;
 $('contrast').hidden=!diff;
 if(diff)txt('contrast',t.items[0].count===1?T('各组仅出现一次，没有重复趋势。可在监视项降低阈值重新分组。','No pattern repeated. Lower the cutoff in View to regroup retained passes.'):T('第 '+diff.layer+' 层的编码差异最大，占两组均值距离平方的 '+diff.pct+'%。','Layer '+diff.layer+' differs most, accounting for '+diff.pct+'% of the squared distance between group means.'));
 $('topics').innerHTML=t.items.map((a,i)=>{
 const c=a.change,hue=i?'#dfd2bd':'#ff811e',line=a.series.map((y,j)=>(2+51*j/Math.max(1,a.series.length-1))+','+(19-y*.16)).join(' ');
 let trend=c==null?'—':c===0?T('持平','Flat'):(c>0?'↑ ':'↓ ')+Math.abs(c)+T(' 点',' pp');
 const m=a.meta,tag=copy(a.match?.annotations?.[0]?.value)||copy(a.match?.gist)||copy(m.annotations?.[0]?.value)||copy(m.gist);
 const title=tag?(a.match?T('匹配 · ','Match · '):'')+tag:diff&&a.sample_rms!=null?'L'+pad(diff.layer)+' · RMS '+value(a.sample_rms):T('代表帧 #','Example #')+m.seq;
 const detail=d.chat?'':copy(m).split(' · ').slice(-1)[0];
 return '<button type="button" class="topic" data-f="'+m.seq+'" style="--accent:'+hue+'"><div class="topicTop"><em>'+pattern(a.id)+'</em><b>'+safe(title)+'</b><strong>'+a.pct+'%</strong></div><div class="bars">'+track(a.pct)+'<span>'+a.count+'/'+t.total+'</span><svg viewBox="0 0 55 22"><polyline points="'+line+'" stroke="'+hue+'" fill="none" stroke-width="1.6"/></svg><span>'+trend+'</span></div><div class="summary">'+(detail?T('输入示例 · ','Input · ')+safe(detail.slice(0,60))+'<br>':'')+T('代表帧 · ','Example · ')+safe(explainMeta(m))+'</div></button>'
 }).join('')+(t.items.length<2?'<div class="empty">'+(t.items.length?T('暂时只有一种可区分的模式。','Only one distinct pattern so far.'):T('正在等待激活数据。','Waiting for activations.'))+'</div>':'')
}

function showInput(f){
 const m=f?.meta||{},vision=m.grid?.length>0;
 txt('origin',f?.time||'—');
 $('image').hidden=!vision;
 if(vision){
   const ctx=$('image').getContext('2d');
   ctx.fillStyle='#151515';ctx.fillRect(0,0,96,96);
   m.grid.forEach((r,i)=>r.forEach((p,j)=>{
     ctx.fillStyle='rgba(255,156,65,'+Math.max(0,Math.min(1,p))+')';
     ctx.fillRect(j*96/r.length,i*96/m.grid.length,Math.ceil(96/r.length),Math.ceil(96/m.grid.length))
   }))
 }
 txt('describe',copy(m)||(f?T('输入尺寸 ','Input shape ')+shape(f.input_shape):T('等待输入…','Awaiting input…')));
 $('curve').style.display=m.preview?.length?'block':'none';
 if(m.preview?.length){
  let line=m.preview.map((v,j)=>((200*j/Math.max(1,m.preview.length-1)).toFixed(1))+','+(34-32*Math.max(0,Math.min(1,v))).toFixed(1)).join(' ');
  $('curve').innerHTML='<polyline points="'+line+'" stroke="#ff922e" stroke-width="1.6" fill="none"/>';
 }
 txt('output',copy(m.output)||(f?T('输出尺寸 ','Output shape ')+shape(f.output_shape):''))
}
function latent(f){
 if(!f){txt('inside',T('等待第一次前向计算。','Waiting for a forward pass.'));txt('meaning','');txt('anchor','');return}
 let m=f.meta,a=f.match,delta=f.shift?f.rows[f.shift-1]:null;
 let text=delta?T('与前一帧相比，第 '+delta.id+' 层方向变化最大，余弦相似度为 '+fmt(delta.cos,3)+'。','Layer '+delta.id+' shows the largest directional shift since the last pass. Cosine similarity is '+fmt(delta.cos,3)+'.'):T('没有可比较的相邻激活方向。','No comparable activation direction in the last pass.');
 txt('inside',text);
 txt('anchor',a?T('示例 #','Match #')+a.seq+' · '+fmt(a.score,3):pattern(f.pattern));
 let lines=Object.keys(fields).map(k=>[tr(fields[k]),copy(m[k])||copy(a?.[k])]).filter(x=>x[1]);
 for(const src of [m,a])for(const it of (src?.annotations||[]))lines.push([copy(it.key)||T('含义','Meaning'),copy(it.value)]);
 $('meaning').innerHTML=lines.map(([k,v])=>'<div class="concept"><span>'+safe(k)+'</span>'+safe(v)+'</div>').join('')||'<div class="foot">'+T('尚未标注含义。你可以自定义任意维度，数值变化本身不能确定语义。','No labels yet. Define your own dimensions. A numerical change alone cannot establish meaning.')+'</div>';
}
function frame(f){
 let rows=f?.rows||[];
 if(layerCount!==rows.length)layers(rows.length);
 const peak=Math.max(.00001,...rows.map(x=>x.rms));
 txt('shapeIn',T('输入 ','In ')+shape(f?.input_shape));txt('shapeOut',T('输出 ','Out ')+shape(f?.output_shape));
 txt('pName',T('编码模式 ','Pattern ')+pattern(f?.pattern));
 for(const el of $('tiles').children){
  const i=+el.dataset.layer,r=rows[i-1];
  el.classList.toggle('chosen',i===selected);el.setAttribute('aria-pressed',i===selected);
  el.title=r.name+' · '+r.kind+' · '+shape(r.shape);
  el.querySelector('em').textContent=data?.chat&&r.kind.endsWith('DecoderLayer')?T('解码层','Decoder'):r.kind;
  el.querySelector('span').textContent=axis==='zero'?fmt(r.zero*100,0)+'%':axis==='cos'?fmt(r.cos,2):value(r.rms);
  const series=f.traces[i-1]||[],hi=Math.max(.000001,...series),lo=Math.min(...series);
  const line=series.map((v,j)=>(j?'L':'M')+(90*j/Math.max(1,series.length-1)).toFixed(1)+' '+(18-16*(v-lo)/Math.max(hi-lo,hi*.1)).toFixed(1)).join(' ');
  let paths=el.querySelectorAll('svg path');paths[0].setAttribute('d',line?line+'V20H0Z':'');paths[1].setAttribute('d',line);
  let magnitude=Math.log1p(50*r.rms/peak)/Math.log(51);
  el.style.setProperty('--glow','rgba(236,120,32,'+magnitude*.10+')');
  el.querySelector('u i').style.width=47*magnitude+'%';
  el.querySelector('u i+i').style.width=47*r.zero+'%';
 }
 const x=rows[selected-1];
 if(data?.chat&&window.layerReadout)window.layerReadout(rows,x,f);
 txt('layerName',x?pad(selected)+' · '+x.name+' / '+x.kind:'—');txt('dim',shape(x?.shape));txt('valRms',value(x?.rms));txt('valPeak',value(x?.peak));
 $('profile').innerHTML=(x?.profile||[]).map((v,i)=>'<i style="left:'+(i*100/x.profile.length)+'%;height:'+Math.min(49,Math.abs(v)*108+1)+'%;'+(v>=0?'bottom:50%':'top:50%;background:#d5cab8')+'" title="'+fmt(v,4)+'"></i>').join('');
 let change=!x||x.diff==null?'':T('与上一帧相比，幅度'+(Math.abs(x.diff)<1e-8?'持平':(x.diff>0?'增加':'减少')+value(Math.abs(x.diff)))+'。',' RMS '+(Math.abs(x.diff)<1e-8?'is unchanged':(x.diff>0?'rose by ':'fell by ')+value(Math.abs(x.diff)))+' since the last pass.');
 txt('explain',x?T('均值 '+value(x.mean)+'，零值占 '+fmt(100*x.zero)+'%。','Mean '+value(x.mean)+'. Zeros account for '+fmt(100*x.zero)+'%.')+change:T('模型开始运行时自动显示。','Monitoring starts with the first forward pass.'));
 let b=display?.bounds||[];
 txt('stamp',f?'#'+f.id+' · '+f.time:'—');
 if(!f&&data?.chat)txt('nLayers',data.chat.layers?T('已连接 '+data.chat.layers,data.chat.layers+' linked'):'—');
 $('seek').min=b[0]||0;$('seek').max=b[1]||1;$('seek').value=f?.id||0;
 $('prev').disabled=!f||f.id<=b[0];$('next').disabled=!f||f.id>=b[1];$('seek').disabled=!f;
 $('calibrate').disabled=!f||!f.pattern;
 txt('back',freeze?T('恢复实时','Resume'):T('实时','Live'));
 showInput(f);latent(f)
}
function tab(showMap){
 $('trajectory').hidden=!showMap;$('feed').hidden=showMap;
 $('pathTab').classList.toggle('active',showMap);$('logTab').classList.toggle('active',!showMap)
}
$('pathTab').onclick=()=>tab(true);$('logTab').onclick=()=>tab(false);
$('scatter').onclick=e=>{if(e.target.dataset.f){enabled.add('layers');layout();go(+e.target.dataset.f)}};
tab(true);
function trajectory(d){
 const g=d.projection;
 if(!g){txt('scatter',T('等待两次不同的编码…','Waiting for two different encodings…'));txt('variance','');return}
 const p=g.points,limits=[2,3].map(i=>{let a=p.map(r=>r[i]);return [Math.min(...a),Math.max(...a)]});
 const xy=(r,i)=>{const [min,max]=limits[i];return max-min<.00001?50:((r[i+2]-min)/(max-min)-.5)*(i===0?92:-76)+50};
 const hue=n=>n===d.topics.items[0]?.id?'#ff811e':n===d.topics.items[1]?.id?'#dfd2bd':'#969799';
 const points=p.map(r=>xy(r,0)+','+xy(r,1)).join(' ');
 $('scatter').innerHTML='<svg viewBox="0 0 100 100" preserveAspectRatio="none"><polyline vector-effect="non-scaling-stroke" fill="none" points="'+points+'" stroke="#d5b18875" stroke-width="1.15"/></svg>'+p.map(r=>{
  const title='#'+r[0]+' · '+pattern(r[1])+' ('+fmt(r[2],3)+', '+fmt(r[3],3)+')';
  return '<button data-f="'+r[0]+'" aria-label="'+title+'" title="'+title+'" class="'+(r[0]===d.frame?.id?'now':'')+'" style="left:'+xy(r,0)+'%;top:'+xy(r,1)+'%;--pt:'+hue(r[1])+'"></button>'
 }).join('');
 $('variance').innerHTML=T('解释方差','Variance')+' <b>PC1 '+g.variance[0]+'%</b><b>PC2 '+g.variance[1]+'%</b><span>'+p.length+T(' 帧 · 白心为当前帧',' passes · white center marks selection')+'</span>'
}
function render(d){
 trajectory(d);
 display=d;metrics(d);trends(d);frame(d.frame);
 const feed=$('feed'),key=d.generation+'-'+d.feed.length+'-'+d.feed.at(-1)?.seq;
 if(key!==scrollKey){
   feed.innerHTML=d.feed.slice().reverse().map(n=>'<button class="event" data-f="'+n.seq+'"><time>'+safe(n.time)+'</time><b>'+pattern(n.pattern)+'</b><span>'+safe(copy(n.output)||copy(n)||n.name)+'</span><small>#'+n.seq+' ↗</small></button>').join('')||'<div class="empty">'+T('等待模型运行…','Waiting for model activity…')+'</div>';scrollKey=key
 }
 document.body.classList.toggle('running',!freeze&&d.live);
}
function controls(){
 const d=data;
 if(!d)return;
 if(window.renderChat)window.renderChat(d);
 if(!d.loading&&sources[d.source]&&$('source').value!==d.source)$('source').value=d.source;
 $('source').hidden=!d.switchable;$('model').hidden=d.switchable&&d.source!=='listen';$('source').disabled=d.loading;txt('model',d.name);
 $('pauseDemo').hidden=!isDemo(d);txt('pauseDemo',d.paused?T('继续演示','Run demo'):T('暂停演示','Pause demo'));
 $('live').classList.toggle('paused',freeze||!d.live);
 $('live').lastElementChild.textContent=freeze?T('图表冻结','Charts frozen'):d.loading?T('加载中','Loading'):d.paused?T('演示已暂停','Demo paused'):d.live?T('实时采集','Live capture'):d.chat?T('本机运行','On device'):T('等待前向','Ready');
 $('freeze').innerHTML='<i data-icon>'+icon(freeze?'play':'pause')+'</i>'+(freeze?T('恢复','Resume'):T('冻结','Freeze'));
 $('warning').hidden=!(d.error||d.failures);
 if(!$('warning').hidden)txt('warning',(d.error||'')+' '+T('采集异常次数 ','Capture failures ')+d.failures);
}
function resume(){freeze=false;serial++;controls();if(data)render(data)}
function hold(){freeze=true;serial++;controls();document.body.classList.remove('running');txt('back',T('恢复实时','Resume'))}
async function go(n){
 hold();let mark=++serial;
 try{
  const r=await fetch('frame/'+n);if(!r.ok){toast(T('该帧已移出记录','Frame expired'));return}
  const f=await r.json();if(mark!==serial)return;
  display={...display,frame:f,bounds:data.bounds};frame(f);trajectory(display);txt('duration',fmt(f.ms,2)+' ms')
 }catch{toast(T('无法读取','Unavailable'))}
}
$('freeze').onclick=()=>freeze?resume():hold();
$('back').onclick=resume;$('prev').onclick=()=>go(display.frame.id-1);$('next').onclick=()=>go(display.frame.id+1);
$('seek').onpointerdown=hold;$('seek').oninput=e=>go(+e.target.value);
$('feed').onclick=e=>{let el=e.target.closest('[data-f]');if(el){enabled.add('layers');layout();go(+el.dataset.f)}};
$('topics').onclick=e=>{let el=e.target.closest('[data-f]');if(el){
 const l=display.topics.contrast?.layer;
 if(l){selected=l;selection.add(l);layers(layerCount)}
 enabled.add('layers');layout();go(+el.dataset.f)
}};
$('tiles').onclick=e=>{let el=e.target.closest('.tile');if(el){selected=+el.dataset.layer;frame(display.frame)}};
$('axes').onclick=e=>{if(e.target.dataset.key){axis=e.target.dataset.key;for(let b of $('axes').children)b.classList.toggle('active',b.dataset.key===axis);frame(display?.frame)}};
$('settings').onclick=showSettings;$('selectLayers').onclick=showSettings;
$('lang').onclick=()=>language(T('en','zh'));
$('source').onchange=async e=>{let choice=e.target.value;if(await command('source',choice)){freeze=false;if(choice==='listen')howto()}};
$('pauseDemo').onclick=()=>command('pause',!data.paused);
$('quit').onclick=async()=>{if(confirm(T('结束本次监控？','End this monitoring session?'))&&await command('quit')){stopped=true;hold();$('live').lastElementChild.textContent=T('已停止','Stopped');txt('warning',T('监视器已关闭，可以关闭此页。','Monitor stopped. You can close this page.'));$('warning').hidden=false}};
$('help').onclick=()=>$('guide').showModal();
function howto(){
 let endpoint=new URL('ingest',location.href).href;
 $('howto').innerHTML='<h3>PyTorch</h3><p>'+T('在你自己的项目中导入监视器，在第一次前向前挂接。它会单独打开一个模型窗口。','Import the monitor in your project before the first forward. This opens a separate model window.')+'</p><pre>from monitor13 import watch\nwith watch(model, lang="'+lang+'") as view:\n    result = model(inputs)\n    view.wait()</pre><h3>HTTP / JSON</h3><p>'+T('在左侧选择外部数据，可从其他框架向以下本机地址提交矩阵。仅向可信程序提供地址。','Select External in the model menu to post arrays from another framework. Keep this loopback URL private.')+'</p><pre>'+safe(endpoint)+'</pre><button id="copyURL">'+T('复制接收地址','Copy endpoint')+'</button><p>'+T('外部框架必须能导出激活数据。仅返回文字的在线接口无法观测内部层。','A provider must expose activations. Text-only endpoints cannot reveal internal layers.')+'</p>';
 $('copyURL').onclick=async()=>{try{await navigator.clipboard.writeText(endpoint);toast(T('已复制','Copied'))}catch{toast(T('请选择上方地址复制','Select the URL above to copy it'))}};
 $('connection').showModal()
}
$('connect').onclick=howto;
document.querySelectorAll('.close').forEach(b=>b.onclick=()=>b.closest('dialog').close());
function addDimension(){
 const row=document.createElement('fieldset');
 row.innerHTML='<div><input maxlength="80" name="keyzh" placeholder="'+T('维度名 · 中文','Dimension · 中文')+'"><input maxlength="80" name="keyen" placeholder="'+T('维度名 · English','Dimension · English')+'"></div><div><input maxlength="180" name="valzh" placeholder="'+T('含义 · 中文','Value · 中文')+'"><input maxlength="180" name="valen" placeholder="'+T('含义 · English','Value · English')+'"></div>';
 $('fields').appendChild(row);
 row.querySelector(lang==='zh'?'[name=keyzh]':'[name=keyen]').focus()
}
$('addDimension').onclick=addDimension;
$('calibrate').onclick=()=>{
 tagFrame=display.frame.id;hold();txt('noteContext','#'+tagFrame+' · '+pattern(display.frame.pattern)+' · '+display.name);
 $('fields').replaceChildren();
 for(const name of Object.keys(fields)){
   const row=document.createElement('fieldset');row.dataset.dimension=name;
   row.innerHTML='<label>'+tr(fields[name])+'</label><div><input name="valzh" maxlength="180" placeholder="中文"><input name="valen" maxlength="180" placeholder="English"></div>';
   $('fields').appendChild(row)
 }
 $('notes').showModal()
};
$('clearLabels').onclick=async()=>{if(confirm(T('清空本会话的自由标注？','Clear session labels?'))&&await command('clear_labels')){$('notes').close();resume()}};
$('noteForm').onsubmit=async e=>{
 e.preventDefault();const obj={id:tagFrame,annotations:[]};
 for(const row of $('fields').children){
  const read=k=>row.querySelector('[name='+k+']').value.trim();
  const pair=k=>({zh:read(k+'zh'),en:read(k+'en')});
  if(!(read('valzh')||read('valen')))continue;
  if(row.dataset.dimension)obj[row.dataset.dimension]=pair('val');
  else obj.annotations.push({key:pair('key'),value:pair('val')})
 }
 if(!obj.annotations.length&&!Object.keys(fields).some(k=>obj[k])){toast(T('请填写至少一项含义','Enter at least one value'));return}
 if(await command('label',obj)){$('notes').close();await go(tagFrame);toast(T('已标注，可恢复实时监控','Label saved. Resume to track matches.'))}
};
window.addEventListener('resize',layout);
async function poll(){
 if(stopped)return;
 try{
  let r=await fetch('state',{cache:'no-store'});if(!r.ok)throw Error();
  data=await r.json();if(stopped)return;
  if(!initialized){language(data.lang);initialized=true}
  if(epoch!==data.generation){
   freeze=false;serial++;epoch=data.generation;layerCount=-1;$('notes').close()
  }
  controls();if(!freeze)render(data)
 }catch(e){if(!stopped){$('live').lastElementChild.textContent=T('重连中','Reconnecting');console.error(e)}}
 if(!stopped)setTimeout(poll,document.hidden?2000:freeze?750:215)
}
language('zh');poll();
