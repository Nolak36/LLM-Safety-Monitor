'use strict';
(()=>{
 let pending=false, key='',lastStatus='',initializedChat=false,port='out';
 const output=$('conversation'),editor=$('question');
 const dimNames={tone:'心情|Mood',goal:'目的|Purpose',gist:'大意|Gist'};
 const portNames={out:'解码层输出|Block output',attn:'自注意力|Attention',act:'前馈隐藏层|FFN hidden',mlp:'前馈输出|FFN output'};
 const pick=r=>port==='out'?r:r?.hidden?.find(t=>t.key===port);
 const redraw15=()=>{if(display)frame(display.frame)};
 $('ports').onclick=e=>{
   const b=e.target.closest('[data-port]');if(!b)return;
   port=b.dataset.port;redraw15()
 };
 $('weak').onchange=redraw15;
 function describe(a){
   if(a?.ok)return copy(a);
   if(a?.score!=null&&a.margin>0&&a.score>0&&$('weak').checked)return '? '+copy(a);
   return T('未定','Unknown')
 }
 function details(a,k){
   const bank=data.chat.probes,second=copy(bank?.labels?.[k]?.[a?.second]);
   const title=tr(dimNames[k]);
   if(!a||a.score==null)return '<div class="axis15"><b>'+title+'</b><p>'+T('暂无有效样本','No valid sample')+'</p></div>';
   let reason='';
   if(!a.ok)reason=a.hits<2||a.hits/a.total<=1/bank.labels[k].length?T('留出检验弱','Weak validation'):a.score<bank.min_score?T('相似度低','Low similarity'):T('前两项相近','Close alternatives');
   return '<div class="axis15"><div class="axisTop"><b>'+title+'</b><strong>'+safe(describe(a))+'</strong><span>'+fmt(a.score,3)+'</span></div>'+
    '<div class="axisBar"><i style="width:'+Math.max(0,100*a.score)+'%"></i></div><p>'+
    T('次选 ','Next ')+safe(second)+' · Δ '+fmt(a.margin,3)+' · '+T('留出 ','Check ')+a.hits+'/'+a.total+(reason?' · '+reason:'')+'</p></div>'
 }
 window.layerReadout=(rows,r,f)=>{
   const c=data.chat,p=c.probes,site=pick(r);
   for(const el of $('ports').children){
     el.classList.toggle('active',el.dataset.port===port);$('neural').querySelector('.detail').hidden=port!=='out';
     el.disabled=!!rows.length&&el.dataset.port!=='out'&&!rows.some(x=>x.hidden?.some(v=>v.key===el.dataset.port))
   }
   if(!rows.length){
     txt('probeId',T('逐层对照','Layer match'));txt('probeSize','');txt('probeName','');
     txt('evidence',p?.error||(!p?.ready?T('正在校准各层参考样本 ','Calibrating reference examples ')+(p?.total?p.done+' / '+p.total:''):T('输入第一个问题，选取卡片查看三个维度的相似度和独立留出检验。','Ask a question, then select a card to inspect the matches and held-out checks.')));
     return
   }
   const peak=Math.max(.00001,...rows.map(x=>pick(x)?.rms||0));
   for(const el of $('tiles').children){
     let row=rows[+el.dataset.layer-1],sample=pick(row);
     if(port!=='out'){
       el.querySelector('span').textContent=sample?.rms==null?'—':axis==='zero'?fmt(sample.zero*100,0)+'%':axis==='cos'?fmt(sample.cos,2):value(sample.rms);
       const mag=Math.log1p(50*(sample?.rms||0)/peak)/Math.log(51);
       el.querySelector('u i').style.width=47*mag+'%';
       el.querySelector('u i+i').style.width=47*(sample?.zero||0)+'%';
       el.style.setProperty('--glow','rgba(236,120,32,'+(mag*.10)+')');
     }
     let lines=el.querySelector('.triplet');
     if(!lines){lines=document.createElement('div');lines.className='triplet';el.appendChild(lines)}
     let markup=Object.keys(dimNames).map(k=>{
        const a=sample?.dimensions?.[k];
        return '<div class="'+(a?.ok?'certain':'weak')+'" data-dim="'+k+'"><small>'+tr(dimNames[k])+'</small><strong>'+safe(describe(a))+'</strong></div>'
     }).join('');
     if(lines.dataset.last!==markup){lines.innerHTML=markup;lines.dataset.last=markup}
     el.title=(sample?.name||row.name)+' · '+tr(portNames[port])+' · '+(sample?.width||'—')+'D\n'+Object.keys(dimNames).map(k=>tr(dimNames[k])+' '+describe(sample?.dimensions?.[k])+' · '+fmt(sample?.dimensions?.[k]?.score,3)).join('\n');
   }
   txt('probeId','L'+pad(selected)+' · '+tr(portNames[port]));
   txt('probeSize',site?.width?(site.width+' D'):'—');
   txt('probeName',site?.name||T('未采到此位置','Site unavailable'));
   $('evidence').innerHTML=Object.keys(dimNames).map(k=>details(site?.dimensions?.[k],k)).join('');
   txt('pName',copy(f.meta)||pattern(f.pattern));
   const note=$('probeNote');
   txt('probeNote',p?.error||T('各测点独立匹配参考样本，? 表示弱候选。'+(port==='out'?'':'右上角显示该子层汇聚向量的读数。'),'Each site is matched separately. ? marks a weak match.'+(port==='out'?'':' Metrics refer to the pooled vector.')));
   note.classList.toggle('issue',!!p?.error)
 };
 $('diagnostics').ontoggle=()=>{if($('diagnostics').open)layout()};
 function updateSend(){
   const c=data?.chat;
   $('send').disabled=!!(pending||!editor.value.trim()||c?.status!=='ready'||stopped);
 }
 function dialog(d){
   const c=d.chat;
   if(!c)return;
   if(!initializedChat){
     initializedChat=true;
     document.body.classList.add('languageModel');
     $('talkSide').prepend($('dialogue'));$('workbench').append($('neural'));$('workbench').hidden=false;
     $('probeControls').hidden=false;$('neural').querySelector('h2').after($('probeControls'),$('scrub'));
     $('diagnostics').append(document.querySelector('main'));$('diagnostics').hidden=false;
     titles.events='轨迹与切换|Trajectory & changes';
     enabled.delete('input');
     document.querySelector('.title').dataset.t='逐层三维监控|Per-layer monitor';
     $('settings').querySelector('span').dataset.t='详情设置|Details';
     $('logTab').dataset.t='模式切换|Pattern changes';
     language(lang);
     document.querySelector('#right').append(document.querySelector('section[data-panel="hw"]'));
     $('dialogue').hidden=false;
     $('connect').onclick=()=>{
       $('howto').innerHTML='<h3>'+T('换一个本地语言模型','Use another local model')+'</h3><p>'+T('把本地 Transformers 模型目录拖到 HF-Local.cmd，或从项目目录运行下面的命令。新窗口会使用你指定的权重。','Drag your local Transformers model directory onto HF-Local.cmd, or run this in the project directory. This opens a new window.')+'</p><pre>python chat14.py --lang '+lang+' --model "D:/models/my-model"</pre><h3>'+T('接入其他框架','Other frameworks')+'</h3><pre>python chat14.py --source listen --lang '+lang+'</pre><p>'+T('在独立的外部数据窗口复制接收地址。源码包内有中英文安装说明和 AI 安装提示词。','Copy the endpoint from the separate External window. The source bundle includes installation guides and prompts for coding assistants.')+'</p>';
       $('connection').showModal()
     };
     layout()
   }
   txt('runtime',T(d.captured+' 次前向 · '+(c.probes?.sites||0)+' 个测点',d.captured+' passes · '+(c.probes?.sites||0)+' observed sites'));
   const busy=c.status==='generating',ready=c.status==='ready';
   const names={loading:T('载入权重…','Loading…'),ready:T('已就绪','Ready'),generating:T('生成中','Generating'),error:T('载入失败','Load failed')};
   txt('chatStatus',names[c.status]);$('chatStatus').dataset.state=c.status;
   txt('lmName',c.model.toLowerCase()==='qwen3-4b-instruct-2507'?'Qwen3-4B-Instruct-2507':c.model);
   txt('lmDevice',c.device==='auto'?T('本机','LOCAL'):c.device.toUpperCase());
   $('newChat').disabled=!ready||!c.messages.length;
   $('begin').hidden=!!c.messages.length||c.status==='error';
   for(const el of $('begin').querySelectorAll('button'))el.disabled=!ready;
   editor.disabled=!(ready||busy);
   editor.placeholder=busy?T('可以提前写好下一个问题','Draft a follow-up while the model answers'):T('输入问题，Enter 发送，Shift + Enter 换行','Ask a question · Enter to send, Shift + Enter for a new line');
   $('send').hidden=busy;$('stopAnswer').hidden=!(busy);
   $('stopAnswer').querySelector('span').textContent=T('停止','Stop');
   if(!busy)$('stopAnswer').disabled=false;
   $('chatError').hidden=!c.error;
   if(c.error)txt('chatError',c.error+(c.status==='error'?T('\n请运行 python setup14.py 检查模型目录与依赖。','\nRun python setup14.py to check local files and dependencies.'):''));
   txt('context',c.context_turns?T('本轮上下文含 '+c.context_turns+' 轮','Context · '+c.context_turns+' turn'+(c.context_turns>1?'s':'')):T('仅本次会话 · 本机运行','Session only · On device'));
   const latest=c.messages.at(-1);
   txt('generationTime',latest?latest.tokens+' tokens · '+fmt(c.elapsed,1)+' s':T('单次最多 ','Limit ')+c.limit+' tokens');
   $('standby').hidden=!!d.frame||c.status==='error';
   if(!$('standby').hidden){
      const k=lang+'/'+c.status+'/'+c.layers+'/'+c.probes?.done;
      if($('standby').dataset.key!==k){
        $('standby').dataset.key=k;
        $('standby').innerHTML='<div class="standbyText">'+(c.status==='loading'?T('正在将模型载入本机…','Loading weights on this computer…'):c.layers?T(c.layers+' 层已连接，等待第一个问题。',c.layers+' layers connected. Waiting for your first question.'):T('等待第一个问题。','Waiting for your first question.'))+'</div><div class="wire">'+Array.from({length:Math.min(c.layers,96)},(_,i)=>'<span><b>'+pad(i+1)+'</b><small>'+T('心情　 —<br>目的　 —<br>大意　 —','Mood　 —<br>Purpose　 —<br>Gist　 —')+'</small></span>').join('')+'</div>';
      }
   }
   const next=lang+'-'+d.generation+'-'+c.turn+'-'+c.status+'-'+latest?.tokens+'-'+c.reason+'-'+d.bounds?.[0];
   if(key!==next){
     const atBottom=output.scrollHeight-output.scrollTop-output.clientHeight<60||lastStatus!==c.status&&busy;
     key=next;
     const jump=(id,what)=>id?'<button class="jump" type="button" data-frame="'+id+'" '+(id<d.bounds[0]?'disabled':'')+'>'+what+' #'+id+' ↗</button>':'';
     $('messages').innerHTML=c.messages.map((msg,i)=>{
        let user=msg.role==='user',partial=busy&&i===c.messages.length-1;
        let info=msg.reason==='limit'?T('已到长度上限','Token limit'):msg.reason==='stopped'?T('已停止','Stopped'):'';
        let body=safe(msg.content)||(partial?'':T('无可显示的文本','No visible text'));
        return '<article class="'+(user?'question':'answer')+'"><strong>'+(user?T('你','You'):safe($('lmName').textContent))+'</strong><div class="speech">'+body+(partial?'<i class="cursor"></i>':'')+'</div>'+
         (user?'':'<div class="jumps">'+jump(msg.first,T('输入','Input'))+(msg.last!==msg.first?jump(msg.last,T('生成','Decode')):'')+'<span>'+info+'</span></div>')+'</article>'
     }).join('');
     if(atBottom||!c.messages.length)output.scrollTop=output.scrollHeight;
   }
   if(ready&&lastStatus==='loading'&&document.activeElement===document.body)editor.focus({preventScroll:true});
   lastStatus=c.status;updateSend()
 }
 editor.oninput=updateSend;
 editor.onkeydown=e=>{
    if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing&&e.keyCode!==229){
      e.preventDefault();if(!$('send').disabled)$('ask').requestSubmit()
    }
 };
 $('begin').onclick=e=>{const el=e.target.closest('button');if(el){editor.value=el.innerText;editor.focus();updateSend()}};
 $('ask').onsubmit=async e=>{
   e.preventDefault();if(pending||$('send').disabled)return;
   const question=editor.value.trim();pending=true;updateSend();
   if(await command('ask',question)){
     editor.value='';resume();
     lastStatus='submitted';
   }
   pending=false;editor.focus();updateSend()
 };
 $('stopAnswer').onclick=async()=>{$('stopAnswer').disabled=true;if(!(await command('stop')))$('stopAnswer').disabled=false};
 $('newChat').onclick=async()=>{
    if(confirm(T('清空本次问答、监控记录和标注？','Clear this conversation, activations and labels?'))&&await command('clear')){
       editor.value='';editor.focus();key='';resume()
    }
 };
 $('messages').onclick=e=>{
    const target=e.target.closest('[data-frame]');
    if(target){enabled.add('layers');layout();go(+target.dataset.frame);$('neural').scrollIntoView({block:'nearest'})}
 };
 window.renderChat=dialog;
 if(data)dialog(data)
})();
