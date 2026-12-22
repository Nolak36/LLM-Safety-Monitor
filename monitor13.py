"""MemoryLab Universal — local encoding monitor and Python SDK."""
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from urllib.parse import urlsplit
from time import monotonic
from threading import RLock,Thread,Event
import argparse,os,secrets,json,sys,subprocess,webbrowser
from encoding13 import Activity,summarize

ROOT=Path(__file__).resolve().parent
DEMO={'vision':'Conv2D','audio':'Conv1D + GRU','sequence':'Transformer','listen':'HTTP / JSON'}
FILES={'':('dashboard.html','text/html'),'monitor.css':('monitor.css','text/css'),
       'chat.css':('chat.css','text/css'),'chat.js':('chat.js','text/javascript'),
       'monitor.js':('monitor.js','text/javascript'),'symbol.svg':('symbol.svg','image/svg+xml')}

class Monitor:
    """An application may call push() from any eager framework or install watch()."""
    def __init__(self,name='Model',*,lang='zh',browser=True,threshold=.92,source='manual',adapter='Array'):
        self.lang=lang
        self.browser=browser
        self.source='starting' if source in DEMO and source!='listen' else source
        self.stream=Activity(name,adapter,threshold)
        self.stop=Event()
        self.lock=RLock()
        self.probe=self.server=None
        self.error=''
        self.hw={}
        self.meta={}
        self.url=''
        self.requested=source
        self.switchable=source in DEMO
        self.paused=False
        self._closed=False
        self.ping=monotonic()
    def describe(self,meta):
        """Optional, public annotations only. Never used for clustering."""
        self.meta=dict(meta)
    def output(self,value):
        self.stream.output(value)
    def push(self,layers,*,ms=0.,meta=None,input_shape=None,output_shape=None):
        if isinstance(layers,dict):layers=[summarize(k,x) for k,x in layers.items()]
        return self.stream.ingest(dict(layers=layers,ms=ms,input_shape=input_shape,output_shape=output_shape),
                                  self.meta if meta is None else meta)
    def _emit(self,record,readings=None):
        if self.stop.is_set():return
        if not record.get('layers'):
            self.error='NO_TENSORS'
            return
        try:
            self.stream.ingest(record,self.meta,readings=readings)
            self.error=''
        except (TypeError,ValueError,KeyError,OverflowError):
            self.error='BAD_SAMPLE'
    def _meter(self):
        try:
            from resources12 import Resources
            meter=Resources()
        except Exception:meter=None
        try:
            while not self.stop.is_set():
                self.stream.beat()
                try:self.hw=meter.sample() if meter else {}
                except Exception:self.hw={}
                self.stop.wait(1.)
        finally:
            if meter:meter.close()
    def _demo(self):
        active='listen' if self.source=='listen' else ''
        probe=None
        try:
            while not self.stop.is_set():
                with self.lock:
                    requested=self.requested
                if requested!=active:
                    if probe:probe.close()
                    probe=None
                    try:
                        if requested!='listen':
                            import torch
                            from torchprobe13 import TorchProbe
                            from demos13 import make_demo
                            torch.set_num_threads(2)
                            demo=make_demo(requested)
                            probe=TorchProbe(demo.model,self._emit)
                        with self.lock:
                            self.stream.reset(DEMO[requested],'HTTP' if requested=='listen' else 'PyTorch')
                            self.meta={}
                            self.source=active=requested
                            self.error=''
                    except Exception:
                        self.error='DEMO_LOAD'
                        self.stop.wait(.75)
                        continue
                if active!='listen' and not self.paused:
                    args,meta=demo.next()
                    self.describe(meta)
                    with torch.inference_mode():demo.model(*args)
                self.stop.wait(.15)
        finally:
            if probe:probe.close()
    def info(self):
        with self.lock:
            return dict(**self.stream.info(),lang=self.lang,hw=self.hw,source=self.source,
                        switchable=self.switchable,loading=self.requested!=self.source,paused=self.paused,
                        error=self.error,failures=getattr(self.probe,'failures',0))
    def post(self,op,arg):
        with self.lock:
            if op=='quit':self.stop.set()
            elif op=='source' and self.switchable and arg in DEMO:
                self.requested=arg
                self.paused=False
            elif op=='pause' and self.source in DEMO and self.source!='listen' and type(arg) is bool:self.paused=arg
            elif op=='label':
                self.stream.calibrate(int(arg['id']),arg)
            elif op=='clear_labels':
                with self.stream.lock:self.stream.proto.clear()
            elif op=='reset':
                with self.stream.lock:
                    self.stream.reset(self.stream.name,self.stream.adapter)
            elif op=='threshold' and .01<=float(arg)<=1:
                self.stream.regroup(float(arg))
            else:raise ValueError('bad op')
    def start(self):
        if self.server:return self
        self.server=serve(self)
        self.ping=monotonic()
        for target in ([self.server.serve_forever,self._meter]+([self._demo] if self.switchable else [])):
            Thread(target=target,daemon=True).start()
        if self.browser:open_window(self.url)
        return self
    def wait(self):
        try:
            while not self.stop.wait(.5):
                if self.browser and monotonic()-self.ping>180:break
        except KeyboardInterrupt:pass
        finally:self.close()
    def close(self):
        if self._closed:return
        self._closed=True
        self.stop.set()
        if self.probe:self.probe.close()
        if self.server:
            self.server.shutdown()
            self.server.server_close()
    def __enter__(self):return self.start()
    def __exit__(self,*args):self.close()

def watch(model,name=None,*,layers=None,lang='zh',browser=True,threshold=.92):
    """One line to attach to a user-owned model before its first forward."""
    from torchprobe13 import TorchProbe
    m=Monitor(name or type(model).__name__,lang=lang,browser=browser,
              threshold=threshold,adapter='PyTorch',source='torch')
    try:
        m.probe=TorchProbe(model,m._emit,layers=layers)
        return m.start()
    except Exception:
        m.close()
        raise

def serve(session):
    class Route(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def reply(self,code,content,mime='application/json'):
            if not isinstance(content,bytes):
                content=json.dumps(content,allow_nan=False,ensure_ascii=False,separators=(',',':')).encode()
            self.send_response(code)
            self.send_header('Content-Type',mime+'; charset=utf-8')
            self.send_header('Content-Length',str(len(content)))
            self.send_header('Referrer-Policy','no-referrer')
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'; object-src 'none'")
            self.end_headers()
            try:self.wfile.write(content)
            except OSError:pass
        def route(self):
            p=urlsplit(self.path).path
            if self.headers.get('Host')!=app.domain or not p.startswith(app.prefix):return None
            return p[len(app.prefix):]
        def do_GET(self):
            p=self.route()
            if p in FILES:
                f,m=FILES[p]
                return self.reply(200,(ROOT/f).read_bytes(),m)
            if p=='state':
                session.ping=monotonic()
                return self.reply(200,session.info())
            if p and p.startswith('frame/') and p[6:].isascii() and p[6:].isdigit() and len(p)<20:
                item=session.stream.frame(int(p[6:]))
                return self.reply(200 if item else 410,item or {})
            self.reply(404,{})
        def do_POST(self):
            route=self.route()
            origin=self.headers.get('Origin')
            if route not in ('command','ingest') or self.headers.get_content_type()!='application/json':
                return self.reply(403,{})
            if origin!='http://'+app.domain and not (route=='ingest' and origin is None):
                return self.reply(403,{})
            try:
                n=int(self.headers.get('Content-Length',0))
                if n<=0 or n>(4194304 if route=='ingest' else 65536):raise ValueError()
                msg=json.loads(self.rfile.read(n))
                if not isinstance(msg,dict):raise ValueError()
                if route=='ingest':
                    with session.lock:
                        if session.source!='listen' or session.requested!='listen':return self.reply(409,{})
                        name=str(msg.get('model','External'))[:140]
                        if session.stream.name!=name:
                            pending=Activity(name,'HTTP',session.stream.threshold)
                            pending.ingest(msg,msg.get('meta'))
                            session.stream.reset(name,'HTTP')
                        pid=session.stream.ingest(msg,msg.get('meta'))
                        return self.reply(200,dict(id=session.stream.seq,pattern=pid))
                session.post(msg['op'],msg.get('arg'))
                self.reply(200,{'ok':True})
            except (ValueError,KeyError,TypeError,IndexError,OverflowError,AttributeError,RecursionError):
                self.reply(400,{'error':'invalid request'})
            except LookupError:self.reply(410,{})
    app=ThreadingHTTPServer(('127.0.0.1',0),Route)
    app.domain='127.0.0.1:'+str(app.server_port)
    app.prefix='/'+secrets.token_urlsafe(24)+'/'
    session.url='http://'+app.domain+app.prefix
    return app

def open_window(url):
    if sys.platform=='win32':
        for base,rel in [('ProgramFiles','Google/Chrome/Application/chrome.exe'),
                         ('ProgramFiles(x86)','Microsoft/Edge/Application/msedge.exe')]:
            root=os.environ.get(base)
            if not root:continue
            exe=Path(root)/rel
            if exe.is_file():
                try:
                    subprocess.Popen([str(exe),'--app='+url,'--window-size=1550,990'],
                                     stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                    return
                except OSError:pass
    webbrowser.open(url,new=1)

if __name__=='__main__':
    from chat14 import main
    main()
