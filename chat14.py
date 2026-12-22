"""Local causal language model chat with forward-pass telemetry. No remote inference."""
from __future__ import annotations

import argparse
from pathlib import Path
import os
import sys
from threading import Event, Thread
from time import monotonic

from monitor13 import DEMO, Monitor


class TokenStream:
    """Single-sequence HF streamer. Decode the full suffix to handle split UTF-8."""
    def __init__(self, app, tokenizer):
        self.app=app
        self.tokenizer=tokenizer
        self.prefill=True
        self.ids=[]

    def put(self, value):
        if self.prefill:
            self.prefill=False
            return
        self.ids.extend(value.reshape(-1).tolist())
        text=self.tokenizer.decode(self.ids,skip_special_tokens=True,
                                   clean_up_tokenization_spaces=False).rstrip('\ufffd')
        self.app.partial(text,len(self.ids))

    def end(self):
        pass


class ChatMonitor(Monitor):
    def __init__(self,model_path=None,*,browser=True,lang='zh',device='auto',
                 max_tokens=256,threshold=.60,references=None):
        if model_path is None:
            from setup14 import default_model
            model_path=default_model()
        path=Path(model_path).expanduser().resolve()
        if not 1<=max_tokens<=2048 or device not in ('auto','cpu','cuda'):
            raise ValueError('Check max_tokens or device')
        super().__init__(path.name,lang=lang,browser=browser,threshold=threshold,
                         source='chat',adapter='PyTorch')
        self.model_path=path
        self.device=device
        self.max_tokens=max_tokens
        self.references=references
        self.tap=self.reader=self.begin_handle=None
        self.messages=[]
        self.status='loading'
        self.problem=''
        self.reason=''
        self.turn=0
        self.context_turns=0
        self.start_time=0.
        self.elapsed=0.
        self.layer_names=[]
        self.dropped=0
        self.cancel=Event()
        self.worker=None
        self.model=None
        self.tokenizer=None

    def start(self):
        with self.lock:
            if self.server:return self
            super().start()
            self.worker=Thread(target=self._load,name='load-model',daemon=True)
            self.worker.start()
        return self

    def _load(self):
        try:
            root=self.model_path
            if not (root/'config.json').is_file() or not any(root.glob('*.safetensors')):
                raise FileNotFoundError('Local config.json or safetensors missing')
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from torchprobe13 import TorchProbe
            from hf13 import stacked_layers
            from probes15 import LocalProbes,load_bank,DEFAULT
            from tap15 import HiddenTap
            device=self.device
            if device=='auto':
                device='cuda' if torch.cuda.is_available() else 'cpu'
            if device=='cuda' and not torch.cuda.is_available():
                raise RuntimeError('CUDA unavailable')
            dtype=torch.float32 if device=='cpu' else (
                torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
            opts=dict(local_files_only=True,trust_remote_code=False)
            tokenizer=AutoTokenizer.from_pretrained(root,**opts)
            model=AutoModelForCausalLM.from_pretrained(root,use_safetensors=True,
                                                     dtype=dtype,**opts).eval().to(device)
            names=stacked_layers(model)
            if not names:
                names=[n for n,m in model.named_modules() if not any(m.children())]
            bank=load_bank(self.references or DEFAULT)
            self.tap=HiddenTap(model,names)
            self.reader=LocalProbes(self.tap.paths,bank)
            self.layer_names=names
            try:
                self.reader.fit(model,tokenizer,self.tap,self.stop)
            except Exception as exc:
                self.reader.groups.clear()
                self.reader.problem=self._problem(exc)
            with self.lock:
                if self.stop.is_set():return
                self.model,self.tokenizer,self.device=model,tokenizer,device
                self.begin_handle=model.register_forward_pre_hook(self._start_layer_pass)
                self.probe=TorchProbe(model,self._emit,layers=names)
                self.layer_names=names or []
                self.status='ready'
        except Exception as exc:
            with self.lock:
                self.status='error'
                self.problem=self._problem(exc)

    def _start_layer_pass(self,module,args):
        self.tap.begin(None)

    def _problem(self,exc):
        message=str(exc).replace(str(self.model_path),'[model]').replace(str(Path.home()),'~')
        return f'{type(exc).__name__} · {message[:300]}'

    def info(self):
        with self.lock:
            d=super().info()
            d['failures']+=self.dropped
            busy=self.status=='generating'
            elapsed=(monotonic()-self.start_time if busy else self.elapsed)
            d['chat']=dict(status=self.status,error=self.problem,reason=self.reason,
                           model=self.model_path.name,device=self.device,turn=self.turn,
                           layers=len(self.layer_names),limit=self.max_tokens,
                           probes=self.reader.public() if self.reader else None,
                           elapsed=round(elapsed,2),context_turns=self.context_turns,
                           messages=[m.copy() for m in self.messages])
            d['loading']=self.status=='loading'
            return d

    def post(self,op,arg):
        with self.lock:
            if op=='stop':
                if self.status=='generating':self.cancel.set()
                return
            if op in ('clear','ask','reset'):
                if self.status!='ready' or self.stop.is_set():raise ValueError('not ready')
                if op!='ask':
                    self.messages.clear()
                    self.turn=self.context_turns=0
                    self.elapsed=0.
                    self.meta={}
                    self.problem=self.reason=self.error=''
                    self.dropped=0
                    self.reader.reset()
                    super().post('reset',None)
                    return
                if not isinstance(arg,str) or not arg.strip() or len(arg)>4096:
                    raise ValueError('invalid question')
                arg.encode('utf-8')
                self.turn+=1
                self.reason=self.problem=''
                self.status='generating'
                self.start_time=monotonic()
                self.cancel.clear()
                self.messages=self.messages[-22:]
                self.messages.extend([dict(role='user',content=arg.strip()),
                                      dict(role='assistant',content='',tokens=0,first=None,last=None,
                                           turn=self.turn)])
                self.worker=Thread(target=self._generate,name='local-generation',daemon=True)
                self.worker.start()
                return
            return super().post(op,arg)

    def _emit(self,record):
        # This callback runs before generate() gives the new token to the streamer.
        # Its only semantic inputs are the activations of this pass.
        tensors=self.tap.finish()
        with self.lock:
            if self.layer_names and [r['name'] for r in record['layers']]!=self.layer_names:
                self.dropped+=1
                return
            before=self.stream.seq
            first=self.messages[-1]['first'] is None
            self.describe({'zh':f'第 {self.turn} 轮 · '+('输入编码' if first else '逐步生成'),
                           'en':f'Turn {self.turn} · '+('Prefill' if first else 'Decoding')})
            readings=self.reader.read(tensors,first)
            super()._emit(record,readings)
            if self.messages and self.stream.seq>before:
                message=self.messages[-1]
                if message['first'] is None:message['first']=self.stream.seq
                message['last']=self.stream.seq

    def partial(self,text,count):
        with self.lock:
            self.messages[-1].update(content=text,tokens=count)

    def _batch(self):
        tokenizer=self.tokenizer
        limit=getattr(self.model.config,'max_position_embeddings',None) or 8192
        max_prompt=min(8192,limit-self.max_tokens)
        with self.lock:
            dialogs=[{k:m[k] for k in ('role','content')} for m in self.messages[:-1]]
        while dialogs:
            if tokenizer.chat_template:
                prompt=tokenizer.apply_chat_template(dialogs,tokenize=False,
                                  add_generation_prompt=True,enable_thinking=False)
                add_special=False
            else:
                prompt='\n'.join(('User' if row['role']=='user' else 'Assistant')+': '+
                                 row['content'] for row in dialogs)+'\nAssistant:'
                add_special=True
            batch=tokenizer(prompt,return_tensors='pt',add_special_tokens=add_special)
            if 0<batch.input_ids.shape[-1]<=max_prompt:
                with self.lock:self.context_turns=(len(dialogs)+1)//2
                return batch.to(self.model.device)
            dialogs=dialogs[2:]
        raise ValueError('Input exceeds context budget. Shorten it or lower --max-new-tokens.')

    def _generate(self):
        finish='eos'
        try:
            import torch
            from transformers import StoppingCriteria,StoppingCriteriaList
            session=self
            class Cancelled(StoppingCriteria):
                def __call__(self,*args,**kwargs):
                    return session.cancel.is_set() or session.stop.is_set()
            batch=self._batch()
            stream=TokenStream(self,self.tokenizer)
            pad=self.tokenizer.pad_token_id
            if pad is None:pad=self.tokenizer.eos_token_id
            with torch.inference_mode():
                if not self.cancel.is_set():
                    self.model.generate(**batch,streamer=stream,
                        stopping_criteria=StoppingCriteriaList([Cancelled()]),
                        max_new_tokens=self.max_tokens,do_sample=False,num_beams=1,
                        pad_token_id=pad,temperature=1.,top_p=1.,top_k=50,
                        return_dict_in_generate=False)
            if self.cancel.is_set() or self.stop.is_set():finish='stopped'
            elif len(stream.ids)>=self.max_tokens:finish='limit'
        except Exception as exc:
            finish='failed'
            with self.lock:self.problem=self._problem(exc)
        finally:
            with self.lock:
                if self.status=='generating':self.elapsed=monotonic()-self.start_time
                self.reason=finish
                self.messages[-1]['reason']=finish
                if finish=='failed' or (finish=='stopped' and not self.messages[-1]['content']):
                    del self.messages[-2:]
                    self.turn-=1
                    self.context_turns=min(self.turn,self.context_turns)
                self.status='ready'

    def close(self):
        self.cancel.set()
        self.stop.set()
        if self.worker and self.worker.is_alive():
            self.worker.join()
        if self.begin_handle:self.begin_handle.remove()
        if self.tap:self.tap.close()
        super().close()
        if self.worker is None or not self.worker.is_alive():
            self.model=self.tokenizer=self.reader=self.tap=None


def main():
    if sys.stdout is None:sys.stdout=open(os.devnull,'w')
    if sys.stderr is None:sys.stderr=open(os.devnull,'w')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',choices=['chat',*DEMO],default='chat')
    parser.add_argument('--lang',choices=['zh','en'],default='zh')
    parser.add_argument('--model',type=Path)
    parser.add_argument('--no-browser',action='store_true')
    parser.add_argument('--references',type=Path,help='Local JSON of labeled activation examples')
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    parser.add_argument('--max-new-tokens',type=int,default=256)
    parser.add_argument('--threshold',type=float)
    args=parser.parse_args()
    opts=dict(lang=args.lang,browser=not args.no_browser)
    if args.threshold is not None:opts['threshold']=args.threshold
    if args.source=='chat':
        os.environ['HF_HUB_OFFLINE']='1'
        os.environ['TRANSFORMERS_OFFLINE']='1'
        session=ChatMonitor(args.model,device=args.device,max_tokens=args.max_new_tokens,
                            references=args.references,**opts)
    else:
        session=Monitor(DEMO[args.source],source=args.source,**opts)
    with session:
        print(session.url,flush=True)
        session.wait()


if __name__=='__main__':main()
