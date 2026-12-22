"""CPU check of probe transparency and metadata independence on the 3 demos.

Run with python -B verify13.py. Each input is forwarded twice on the same
model. The recorded tensors are then used for all three metadata conditions.
"""
from collections import Counter
import json
import os
from pathlib import Path

if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'

import torch
from demos13 import make_demo
from encoding13 import Activity
from torchprobe13 import TorchProbe

FRAMES = 96


def replay(key, records, contexts):
    stream = Activity(key, 'PyTorch')
    ids = [stream.ingest(record, meta)
           for record, meta in zip(records, contexts, strict=True)]
    info = stream.info()
    topics = info['topics']
    if info['changes'] or info['captured'] != FRAMES or topics['total'] != FRAMES:
        raise AssertionError(f'{key}: incomplete or reset activity window')
    counts = Counter(ids)
    if 0 in counts or topics['groups'] != len(counts):
        raise AssertionError(f'{key}: invalid pattern distribution')
    top = []
    for item in topics['items']:
        count = counts[item['id']]
        if item['count'] != count or item['pct'] != round(100*count/FRAMES, 1):
            raise AssertionError(f'{key}: pattern count or percentage mismatch')
        top.append({k: item[k] for k in ('id', 'count', 'pct')})
    return ids, top, info['threshold']


@torch.inference_mode()
def check(key):
    demo = make_demo(key)
    inputs, contexts = zip(*(demo.next() for _ in range(FRAMES)))
    baseline = torch.stack([demo.model(*args) for args in inputs])
    records = []
    with TorchProbe(demo.model, records.append) as probe:
        observed = torch.stack([demo.model(*args) for args in inputs])
    if len(records) != FRAMES:
        raise AssertionError(f'{key}: captured {len(records)} of {FRAMES} frames')
    names = [row['name'] for row in records[0]['layers']]
    expected = [name for name, layer in demo.model.named_modules() if not list(layer.children())]
    if names != expected or any([r['name'] for r in rec['layers']] != names for rec in records):
        raise AssertionError(f'{key}: missing layers or inconsistent execution order')

    # Replay identical probe outputs. One condition omits the entire context,
    # the other supplies a different, unrelated caption for every frame.
    altered = [dict(meta, zh=f'虚构说明 {i}', en=f'Incorrect caption {i}')
               for i, meta in enumerate(contexts)]
    ids, top, threshold = replay(key, records, contexts)
    empty_ids, empty_top, _ = replay(key, records, [None] * FRAMES)
    altered_ids, altered_top, _ = replay(key, records, altered)
    result = dict(frames=len(records), layers=len(names), layer_names=names,
                  probe_failures=probe.failures, outputs_equal=torch.equal(observed, baseline),
                  max_absolute_difference=float((observed - baseline).abs().max()),
                  threshold=threshold, groups=len(set(ids)), top_two=top,
                  without_metadata_equal=ids == empty_ids and top == empty_top,
                  changed_captions_equal=ids == altered_ids and top == altered_top,
                  assignments=ids)
    if probe.failures or not all(result[k] for k in
            ('outputs_equal', 'without_metadata_equal', 'changed_captions_equal')):
        raise AssertionError((key, result))
    return result


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report = dict(device='cpu', torch_threads=torch.get_num_threads(),
                  interop_threads=torch.get_num_interop_threads(),
                  torch_version=str(torch.__version__), demos={})
    for key in ('vision', 'audio', 'sequence'):
        result = check(key)
        report['demos'][key] = result
        print(key, {k: v for k, v in result.items() if k not in ('assignments', 'layer_names')})
    path = Path(__file__).resolve().parent / 'runs' / 'verified.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
