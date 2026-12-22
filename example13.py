"""Standalone emitter using only the Python standard library and a tiny RNN.
Select External in the dashboard, copy the private endpoint, then run
python example13.py --url "http://127.0.0.1:PORT/SESSION/ingest"
"""
import argparse
from http.client import HTTPConnection
import json
import math
import time
from urllib.parse import urlsplit


def send(url, payload):
    endpoint=urlsplit(url)
    if (endpoint.scheme!='http' or endpoint.hostname!='127.0.0.1'
        or not endpoint.port or not endpoint.path.endswith('/ingest')):
        raise ValueError('Copy the complete loopback /ingest URL from the monitor')
    conn=HTTPConnection('127.0.0.1',endpoint.port,timeout=4)
    try:
        conn.request('POST',endpoint.path,json.dumps(payload,allow_nan=False).encode('utf-8'),
                     {'Content-Type':'application/json'})
        reply=conn.getresponse()
        if reply.status!=200:
            raise RuntimeError(f'HTTP {reply.status}. Select External and check the current endpoint.')
        return json.loads(reply.read())
    finally:
        conn.close()


def signals(n):
    # Untrained recurrent network. No strings, prompts or class labels in the input.
    state=[0.]*12
    for t in range(n):
        x=[math.sin(.22*t),math.cos(.15*t)]
        start=time.perf_counter()
        drive=[math.cos(i*.41)*x[0]+math.sin(i*.74)*x[1] for i in range(12)]
        state=[math.tanh(v+.65*state[i-1]-.25*state[i-3]) for i,v in enumerate(drive)]
        out=[sum(state[i::3])/4 for i in range(3)]
        yield dict(model='Python RNN',input_shape=[2],output_shape=[3],
                   ms=1000*(time.perf_counter()-start),
                   layers=[dict(name='in',kind='Linear',values=drive),
                           dict(name='state',kind='Tanh RNN',values=state),
                           dict(name='out',kind='Mean',values=out)])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',required=True)
    parser.add_argument('--frames',type=int,default=240)
    args=parser.parse_args()
    for i,payload in enumerate(signals(args.frames),1):
        result=send(args.url,payload)
        if i%24==0:print(i,result)
        time.sleep(.12)
