"""Local, fixed, bilingual check. No user history and no saved hidden vectors."""
import argparse
from pathlib import Path
import json
import time
import statistics

from chat14 import ChatMonitor
from probes15 import AXES


def wait(m):
    deadline=time.monotonic()+240
    while time.monotonic()<deadline:
        with m.lock:
            if m.problem:raise RuntimeError(m.problem)
            if m.status=='ready':return m.info()
        time.sleep(.1)
    raise TimeoutError('No completed pass')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model')
    parser.add_argument('--references')
    args=parser.parse_args()
    start=time.monotonic()
    with ChatMonitor(model_path=args.model,references=args.references,browser=False,max_tokens=42) as app:
        info=wait(app)
        p=info['chat']['probes']
        print('Ready',info['name'],p['sites'],'sites',p['done'],'references',int(time.monotonic()-start),'seconds',flush=True)
        assert p['ready'] and not p['error'],p['error']
        assert info['captured']==0
        metrics={}
        for group in app.reader.groups:
            for i,name in enumerate(group.names):
                metrics[name]={axis:[hits[i],total] for axis,(hits,total) in group.checks.items()}
        assert len(metrics)==p['sites']
        report=dict(model=info['name'],sites=p['sites'],checks=metrics,questions=[])
        for group in ['out','attn','mlp','act']:
            paths=[ports[group] for ports in app.tap.paths.values() if group in ports]
            if paths:
                print(group,'mean correct on held-out reference examples',
                      {k:round(statistics.mean(metrics[n][k][0]/metrics[n][k][1] for n in paths),3) for k in AXES},flush=True)
        for prompt in ['请计算 17 × 23，并写出过程。','为什么晴朗的白天天空是蓝色的？','I feel really nervous about tomorrow. Could you help me calm down?']:
            app.post('clear',None)
            app.post('ask',prompt)
            info=wait(app)
            msg=info['chat']['messages'][-1]
            assert info['captured']==msg['tokens'] and info['captured']>0 and info['failures']==0,info['failures']
            first=app.stream.frame(msg['first'])
            last=info['frame']
            assert len(first['rows'])==len(app.layer_names)
            assert 'dimensions' not in msg
            changes=0
            for r,s in zip(first['rows'],last['rows']):
                for site in [r,*r['hidden']]:
                    assert site['width'] and set(site['dimensions'])==set(AXES)
                    assert all(v['score'] is not None for v in site['dimensions'].values())
                changes+=r['dimensions']!=s['dimensions']
            assert changes
            if 'qwen3-4b-instruct-2507' in info['name'].lower():
                assert len(first['rows'])==36 and p['sites']==144
                assert all({x['key']:x['width'] for x in r['hidden']}=={'mlp':2560,'attn':2560,'act':9728} for r in first['rows'])
            def summarize(f):
                return [{axis:(v['zh'] if v['ok'] else '?'+v['zh']) for axis,v in r['dimensions'].items()} for r in f['rows']]
            report['questions'].append(dict(question=prompt,frames=info['captured'],changes=changes,
                                   first=summarize(first),last=summarize(last),errors=info['failures']))
            print(prompt,'frames',info['captured'],'changed layers',changes,flush=True)
            print('prefill',summarize(first)[::10],flush=True)
            print('last',summarize(last)[::10],flush=True)
        app.post('clear',None)
        assert app.info()['captured']==0 and not app.info()['chat']['messages']
        assert all(g.previous is None for g in app.reader.groups)
        path=Path(__file__).parent/'runs'/'checks15.json'
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print('PASS',sum(d['frames'] for d in report['questions']),'passes',flush=True)


if __name__=='__main__':main()
