"""Model-independent, online activation analysis. No tokenizer, vocabulary or language model."""
from collections import deque
import math, threading,time
import numpy as np
from patterns13 import Patterns

def number(x):
    v=float(x)
    if not math.isfinite(v):raise ValueError('non-finite metric')
    return v

def dims(x):
    if x is None:return []
    if len(x)>32 or any(type(n) is not int or n<0 or n>2**48 for n in x):
        raise ValueError('shape')
    return list(x)

def unit(v):
    norm=np.linalg.norm(v)
    return v/norm if norm>1e-12 else v*0.

def summarize(name,tensor,kind='Tensor'):
    """For array providers. Use a bounded, position-sensitive 32-dimensional sketch."""
    if hasattr(tensor,'detach'):tensor=tensor.detach().float().cpu().numpy()
    a=np.asarray(tensor)
    if not a.size or a.dtype.kind not in 'fubi':raise ValueError('need real-valued data')
    flat=a.flat[np.linspace(0,a.size-1,min(4096,a.size),dtype=np.int64)].astype(np.float64)
    if not np.isfinite(flat).all():raise ValueError('NaN or infinity')
    bucket=np.arange(len(flat))*16//len(flat)
    idx=np.arange(len(flat),dtype=np.int64)
    size=np.maximum(1,np.bincount(bucket,minlength=16))
    pooled=np.bincount(bucket,weights=flat,minlength=16)/size
    signs=np.where(((idx*1103515245+12345)>>15)&1,-1.,1.)
    proj=np.bincount(bucket,weights=flat*signs,minlength=16)/np.sqrt(size)
    v=np.concatenate((pooled,proj))
    return dict(name=str(name),kind=str(kind),shape=list(a.shape),vector=v.tolist(),
                rms=float(np.sqrt(np.mean(flat**2))),zero=float(np.mean(flat==0)),
                mean=float(flat.mean()),peak=float(np.abs(flat).max()))

def bilingual(obj):
    if not isinstance(obj,dict):return {}
    return {k:obj[k].strip()[:260] for k in ('zh','en') if isinstance(obj.get(k),str) and obj[k].strip()}

def annotations(data):
    # Accept named dimensions in any language, plus optional legacy inputs.
    result={k:bilingual(data.get(k)) for k in ('tone','goal','gist')}
    items=data.get('annotations',[])
    if not isinstance(items,list):raise ValueError('annotations')
    result['annotations']=[]
    for item in items:
        if not isinstance(item,dict):raise ValueError('annotation')
        key,val=bilingual(item.get('key')),bilingual(item.get('value'))
        if val:result['annotations'].append(dict(key=key,value=val))
    return result

def cleanmeta(meta):
    if not isinstance(meta,dict):return {}
    result=bilingual(meta)
    result.update(annotations(meta))
    result['output']=bilingual(meta.get('output'))
    result['preview']=[number(x) for x in meta.get('preview',[])[:512]]
    result['grid']=[[number(x) for x in line[:64]] for line in meta.get('grid',[])[:64]]
    return result

def normalize_row(r):
    if not isinstance(r,dict):raise ValueError('layer')
    if 'values' in r:
        r=summarize(r['name'],r['values'],r.get('kind','Tensor'))
    v=np.asarray(r['vector'],dtype=np.float64)
    if v.ndim!=1 or not 1<=len(v)<=512 or not np.isfinite(v).all() or np.max(abs(v))>1e100:
        raise ValueError('vector')
    row={k:number(r[k]) for k in ('rms','mean','zero','peak')}
    if row['rms']<0 or row['peak']<0 or not 0<=row['zero']<=1:raise ValueError('range')
    return dict(**row,name=str(r['name'])[:160],kind=str(r.get('kind','Tensor'))[:60],
                shape=dims(r['shape']),vector=v.tolist())

def slug(n):return f'P{n:02d}' if n else '—'

def project(history,prior=None):
    """Two principal coordinates of recent normalized passes, local to this window."""
    rows=[(f['id'],f['pattern'],v) for f,v in history if f['pattern']][-96:]
    if len(rows)<2:return None
    # Keep the Gram matrix small. Reduce the time horizon for very wide models.
    rows=rows[-max(2,1_048_576//rows[0][2].size):]
    x=np.stack([row[2] for row in rows])
    x-=x.mean(axis=0)
    gram=x@x.T
    total=float(np.trace(gram))
    if total<1.e-14:return None
    w,u=np.linalg.eigh(gram)
    w=np.maximum(w[:-3:-1],0.)
    pts=u[:,:-3:-1]*np.sqrt(w)
    # Resolve the sign ambiguity of each axis using overlapping frames.
    prev={p[0]:p[2:] for p in (prior or {}).get('points',[])}
    for j in range(2):
        corr=sum(pts[i,j]*prev[idx][j] for i,(idx,_,_) in enumerate(rows) if idx in prev)
        if corr<0:pts[:,j]*=-1
    return dict(variance=[round(float(s*100/total),1) for s in w],
                points=[[n,p,round(float(a),6),round(float(b),6)]
                        for (n,p,_),(a,b) in zip(rows,pts)])

class Activity:
    def __init__(self,name='Model',adapter='Python',threshold=.92):
        self.lock=threading.RLock()
        self.seq=0
        self.threshold=threshold
        self.reset(name,adapter)
    def reset(self,name,adapter):
        with self.lock:
            self.name=name
            self.adapter=adapter
            self.generation=getattr(self,'generation',0)+1
            self.history=deque(maxlen=512)
            self.proto={}
            self.patterns=Patterns(window=96,threshold=self.threshold)
            self.topology=None
            self.prev=None
            self.arrivals=deque(maxlen=10000)
            self.fps=deque(maxlen=60)
            self.changes=0
            self.started=time.monotonic()
            self.last=None
            self.feed=deque(maxlen=40)
            self.captured=0
            self.map_id=-1
            self.projection=None
    def calibrate(self,seq,label):
        label=annotations(label)
        with self.lock:
            row=self._entry(int(seq))
            if row is None:raise LookupError('expired')
            if not row[0]['pattern']:raise ValueError('empty activation')
            if not any(label.values()):raise ValueError('label')
            self.proto[seq]=(row[1].copy(),label)
            while len(self.proto)>128:del self.proto[next(iter(self.proto))]
    def _find(self,v):
        if not self.proto:return None
        best=max((float(v@a),idx) for idx,(a,label) in self.proto.items())
        if best[0]<max(self.threshold,.90):return None
        return dict(score=round(min(1,best[0]),4),seq=best[1],**self.proto[best[1]][1])
    def _entry(self,n):
        if not self.history or n<self.history[0][0]['id'] or n>self.seq:return None
        return self.history[n-self.history[0][0]['id']]
    def _frame(self,n):
        entry=self._entry(n)
        if entry is None:return None
        f,v=entry
        end=n-self.history[0][0]['id']
        window=[self.history[k][0]['rows'] for k in range(max(0,end-23),end+1)]
        return {**f,'traces':[[float('%.6g'%x['rms']) for x in seq] for seq in zip(*window)],
                'match':self._find(v)}
    def frame(self,n):
        with self.lock:return self._frame(n)
    def ingest(self,record,meta=None,readings=None):
        raw=record['layers']
        if not isinstance(raw,(list,tuple)) or not 1<=len(raw)<=8192:raise ValueError('layer count')
        rows=[normalize_row(r) for r in raw]
        if readings is not None:
            for row in rows:
                entry=readings.get(row['name'])
                if entry is not None:
                    row.update(width=entry['width'],dimensions=entry['dimensions'],hidden=entry['hidden'])
        ms=number(record.get('ms',0))
        if ms<0:raise ValueError('ms')
        context=cleanmeta(meta)
        in_shape=dims(record.get('input_shape'))
        out_shape=dims(record.get('output_shape'))
        layout=tuple((r['name'],r['kind'],len(r['vector'])) for r in rows)
        vs=[]
        for i,r in enumerate(rows,1):
            x=np.asarray(r.pop('vector'),dtype=np.float64)
            if x.size==32:
                # Subtract the DC component within the pooled part only.
                x[:16]-=x[:16].mean()
            vs.append(unit(x))
            r['profile']=[round(float(t),4) for t in vs[-1][:32]]
            r['id']=i
        # Every executed layer has equal weight, independent of width/magnitude.
        v=unit(np.concatenate(vs))
        with self.lock:
            if self.topology is not None and self.topology!=layout:
                changes=self.changes+1
                self.reset(self.name,self.adapter)
                self.changes=changes
            self.topology=layout
            if not self.history:
                # Bound retained rows for deep models without truncating a pass.
                self.history=deque(maxlen=max(2,min(512,16384//len(rows))))
            now=time.monotonic()
            self.captured+=1
            self.seq+=1
            self.arrivals.append(now)
            self.last=now
            previous=self.history[-1][0] if self.history else None
            for i,(row,x) in enumerate(zip(rows,vs)):
                if self.prev is None:
                    row.update(cos=None,diff=None)
                else:
                    a=self.prev[i]
                    row['cos']=max(-1.,min(1.,float(x@a))) if x.any() and a.any() else None
                    row['diff']=row['rms']-previous['rows'][i]['rms']
            self.prev=vs
            strongest=max(rows,key=lambda r:r['rms'])
            comparable=[r for r in rows if r['cos'] is not None]
            shift=min(comparable,key=lambda r:r['cos']) if comparable else None
            f=dict(id=self.seq,model=self.name,time=time.strftime('%H:%M:%S'),ms=ms,
                   input_shape=in_shape,output_shape=out_shape,rows=rows,meta=context,
                   strong=strongest['id'],shift=shift['id'] if shift else None)
            pid=self._assign(f,v,previous,self.patterns,self.feed)
            f['similarity']=float(v@self.history[-1][1]) if previous and pid and previous['pattern'] else None
            self.history.append((f,v))
            return pid
    @staticmethod
    def _assign(f,v,previous,patterns,feed):
        context=f['meta']
        r=f['rows'][f['strong']-1]
        rep=dict(seq=f['id'],strong=r['id'],name=r['name'],rms=r['rms'],shift=f['shift'],
                 cos=f['rows'][f['shift']-1]['cos'] if f['shift'] else None,
                 zero=r['zero'],zh=context.get('zh',''),en=context.get('en',''),
                 tone=context.get('tone'),goal=context.get('goal'),gist=context.get('gist'),
                 annotations=context.get('annotations'))
        pid=f['pattern']=int(patterns.add(v,rep))
        if not previous or previous['pattern']!=pid or context.get('output') or context.get('gist'):
            feed.append(dict(seq=f['id'],pattern=pid,time=f['time'],name=r['name'],
                             rms=r['rms'],zh=rep['zh'],en=rep['en'],output=context.get('output')))
        return pid
    def regroup(self,threshold):
        """Replay retained vectors without invoking the model or losing anchors."""
        with self.lock:
            groups=Patterns(window=96,threshold=threshold)
            history=deque(maxlen=self.history.maxlen)
            feed=deque(maxlen=self.feed.maxlen)
            previous=None
            for old,v in self.history:
                f=dict(old)
                self._assign(f,v,previous,groups,feed)
                history.append((f,v))
                previous=f
            self.history,self.patterns,self.feed=history,groups,feed
            self.threshold=threshold
            self.map_id=-1
            self.generation+=1
    def output(self,values):
        # A disclosed public result is attached only after encoding. It cannot
        # affect any cluster, the model's output, or the vector matcher.
        with self.lock:
            if not self.history:return
            f,v=self.history[-1]
            value=bilingual(values)
            self.history[-1]=(dict(f,meta=dict(f['meta'],output=value)),v)
            self.feed.append(dict(seq=f['id'],pattern=f['pattern'],time=f['time'],name=self.name,
                                  rms=None,output=value,zh='',en=''))
    def rate(self):
        cutoff=time.monotonic()-1
        while self.arrivals and self.arrivals[0]<=cutoff:self.arrivals.popleft()
        return len(self.arrivals)
    def beat(self):
        with self.lock:self.fps.append(self.rate())
    def info(self):
        with self.lock:
            if self.map_id!=self.seq:
                try:self.projection=project(self.history,self.projection)
                except np.linalg.LinAlgError:self.projection=None
                self.map_id=self.seq
            d=self.patterns.snapshot([s[-1] for s in self.topology] if self.topology else None)
            contrast=d.get('contrast')
            if contrast:contrast['name']=self.topology[contrast['layer']-1][0]
            for item in d['items']:
                key=item['meta']['seq']
                e=self._entry(key)
                item['match']=self._find(e[1]) if e else None
                if e and contrast:
                    item['sample_rms']=e[0]['rows'][contrast['layer']-1]['rms']
            l=sorted(e[0]['ms'] for e in list(self.history)[-60:])
            return dict(name=self.name,adapter=self.adapter,generation=self.generation,threshold=self.threshold,
                        changes=self.changes,captured=self.captured,capacity=self.history.maxlen,projection=self.projection,
                        live=self.last is not None and time.monotonic()-self.last<1.5,
                        rate=self.rate(),graph=list(self.fps),elapsed=int(time.monotonic()-self.started),
                        p95=l[math.ceil(.95*len(l))-1] if l else None,labels=len(self.proto),
                        frame=self._frame(self.seq),topics=d,feed=list(self.feed),
                        bounds=[self.history[0][0]['id'],self.seq] if self.history else [])
