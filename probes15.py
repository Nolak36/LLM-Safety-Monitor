"""Layer-local prototype probes. Live input is exclusively numeric tensor data."""
from collections import defaultdict
from pathlib import Path
import json

import torch
from torch.nn.functional import normalize

AXES=('tone','goal','gist')
DEFAULT=Path(__file__).with_name('references15.json')
MIN_SCORE=.08
MIN_MARGIN=.025


def load_bank(path=DEFAULT):
    registry=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    for axis in AXES:
        classes=registry[axis]
        if not isinstance(classes,list) or not 2<=len(classes)<=64:
            raise ValueError('Expected 2 to 64 references per axis')
        seen=set()
        for item in classes:
            for k in ('zh','en'):
                if not isinstance(item[k],str) or not item[k].strip() or len(item[k])>120:
                    raise ValueError('Invalid reference description')
            for field in ('examples','check'):
                strings=item[field]
                if not isinstance(strings,list) or not 1<=len(strings)<=32:
                    raise ValueError('Provide independent examples and checks')
                for sample in strings:
                    if not isinstance(sample,str) or not sample.strip() or len(sample)>1024:
                        raise ValueError('Invalid reference sample')
                    marker=' '.join(sample.casefold().split())
                    if marker in seen:raise ValueError('Repeated sample in '+axis)
                    seen.add(marker)
    return registry


def unit(x):
    return normalize(x.float(),dim=-1,eps=1.e-7)


def empty_axis():
    return dict(zh='',en='',score=None,margin=None,ok=False,hits=0,total=0,index=-1)


def blank():
    return {axis:empty_axis() for axis in AXES}


class Group:
    """One batch of independent heads with identical widths. Never reduce over sites."""
    def __init__(self, names, features, registry, indices):
        # features: [sites, examples, dimensions]
        self.names=names
        self.width=features.shape[-1]
        self.registry=registry
        self.heads={}
        self.checks={}
        self.previous=None
        self.last_raw=None
        x=unit(features)
        for axis in AXES:
            classes=registry[axis]
            partitions=indices[axis]
            centers=torch.stack([x[:,train].mean(1) for train,_ in partitions],dim=1)
            origin=centers.mean(1,keepdim=True)
            directions=unit(centers-origin).transpose(1,2).contiguous()
            self.heads[axis]=(origin,directions)
            check_ids=[idx for _,hold in partitions for idx in hold]
            target=[i for i,(_,hold) in enumerate(partitions) for _ in hold]
            test=unit(x[:,check_ids]-origin) @ directions
            best,keys=test.topk(2,dim=-1)
            separated=(best[:,:,0]-best[:,:,1])>1e-6
            truth=torch.tensor(target,device=x.device)
            hits=((keys[:,:,0]==truth)&separated).sum(1).tolist()
            self.checks[axis]=(hits,len(target))

    def score(self, tensors, restart):
        template=self.heads[AXES[0]][0][0,0]
        missing=torch.zeros_like(template)
        raw=torch.stack([tensors[k][0] if k in tensors and tensors[k].shape==(1,self.width)
                         else missing for k in self.names]).float()
        good=torch.isfinite(raw).all(-1)&(raw.norm(dim=-1)>1.e-7)
        raw=torch.where(good[:,None],raw,0.)
        x=unit(raw)
        cos=torch.full_like(good,-2,dtype=torch.float32)
        if not restart and self.last_raw is not None:
            cos=torch.where(good & (self.last_raw.norm(dim=-1)>0),
                            (x*self.last_raw).sum(-1).clamp(-1.,1.),cos)
        self.last_raw=x
        metrics=torch.stack([raw.square().mean(-1).sqrt(),(raw==0).float().mean(-1),
                             cos,good.float()],dim=1)
        # A prefill vector seeds each site's own moving average. No cross-layer mixing.
        if not restart and self.previous is not None:
            use_previous=good & (self.previous.norm(dim=-1)>0)
            x=torch.where(use_previous[:,None],.875*self.previous+.125*x,x)
        self.previous=x
        choices=[]
        for axis in AXES:
            origin,directions=self.heads[axis]
            scores=unit(x.unsqueeze(1)-origin).bmm(directions).squeeze(1)
            values,keys=scores.topk(2,dim=1)
            choices.append(torch.cat((values,keys.float()),dim=-1))
        # A single transfer per group, without exporting any hidden tensor.
        packed=torch.stack(choices+[metrics],dim=1).tolist()
        readings={}
        for i,name in enumerate(self.names):
            rms,zero,cos,valid_input=packed[i][-1]
            if not valid_input:continue
            dims={}
            for axis,(top,nxt,winner,second) in zip(AXES,packed[i]):
                hits,total=self.checks[axis]
                labels=self.registry[axis]
                margin=top-nxt
                credible=hits[i]/total>1./len(labels) and hits[i]>=2
                valid=credible and top>=MIN_SCORE and margin>=MIN_MARGIN
                idx=int(winner)
                item=labels[idx]
                dims[axis]=dict(zh=item['zh'],en=item['en'],score=round(top,4),
                                margin=round(margin,4),ok=valid,hits=hits[i],total=total,
                                index=idx,second=int(second))
            readings[name]=dict(dimensions=dims,width=self.width,rms=rms,zero=zero,
                                cos=cos if cos>=-1 else None)
        return readings


class LocalProbes:
    def __init__(self,paths,registry):
        self.paths=paths
        self.registry=registry
        self.groups=[]
        self.problem=''
        self.count=0
        self.total=0
        self.calibrated=False

    @torch.inference_mode()
    def fit(self,model,tokenizer,tap,stop=None):
        texts=[]
        indices=defaultdict(list)
        for axis in AXES:
            for item in self.registry[axis]:
                parts=[]
                for k in ('examples','check'):
                    start=len(texts)
                    texts.extend(item[k])
                    parts.append(list(range(start,len(texts))))
                indices[axis].append(parts)
        self.total=len(texts)
        # Encode reference inputs only once before any user forward is observed.
        base=model.base_model
        pad=tokenizer.pad_token_id
        if pad is None:pad=tokenizer.eos_token_id or 0
        length=min(getattr(model.config,'max_position_embeddings',None) or 96,96)
        groups=defaultdict(list)
        batches=defaultdict(list)
        for offset in range(0,len(texts),12):
            if stop and stop.is_set():return
            chunk=texts[offset:offset+12]
            if tokenizer.chat_template:
                chunk=[tokenizer.apply_chat_template([{'role':'user','content':t}],
                       tokenize=False,add_generation_prompt=True,enable_thinking=False) for t in chunk]
            ids=tokenizer(chunk,add_special_tokens=not bool(tokenizer.chat_template),
                          return_attention_mask=False)['input_ids']
            ids=[r[-length:] if r else [pad] for r in ids]
            width=max(map(len,ids))
            inp=torch.tensor([r+[pad]*(width-len(r)) for r in ids],device=model.device)
            mask=torch.tensor([[1]*len(r)+[0]*(width-len(r)) for r in ids],device=model.device)
            tap.begin(mask)
            try:
                base(input_ids=inp,attention_mask=mask,use_cache=False,return_dict=True)
            finally:
                batch=tap.finish()
            if offset==0:
                for k,v in batch.items():
                    groups[(v.device,v.shape[-1])].append(k)
            for key,names in groups.items():
                batches[key].append(torch.stack([batch[n] for n in names]))
            self.count+=len(chunk)
        for key,names in groups.items():
            features=torch.cat(batches.pop(key),dim=1)
            self.groups.append(Group(names,features,self.registry,indices))
        self.calibrated=bool(self.groups)

    def reset(self):
        for group in self.groups:group.previous=group.last_raw=None

    @torch.inference_mode()
    def read(self,tensors,first):
        sites={}
        for group in self.groups:
            sites.update(group.score(tensors,first))
        def result(name):
            if name in sites:return sites[name]
            return dict(dimensions=blank(),width=int(tensors[name].shape[-1]) if name in tensors else 0)
        mapped={}
        for layer,ports in self.paths.items():
            out=result(ports['out'])
            out['hidden']=[dict(key=key,name=name,**result(name))
                           for key,name in ports.items() if key!='out']
            mapped[layer]=out
        return mapped

    def public(self):
        return dict(done=self.count,total=self.total,ready=self.calibrated,error=self.problem,
                    sites=sum(len(g.names) for g in self.groups),min_score=MIN_SCORE,
                    min_margin=MIN_MARGIN,labels={axis:[{k:item[k] for k in ('zh','en')}
                                         for item in self.registry[axis]] for axis in AXES})
