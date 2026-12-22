"""Run an installed causal LM with the universal monitor. Prompts are independent.

python hf13.py --model ../qwen --prompt "Describe the moon." --lang en
python hf13.py --model ../qwen --prompt "什么是月食？" --no-browser
"""
import argparse
import os
from pathlib import Path
import sys

import torch
from torch import nn


def stacked_layers(model):
    """Prefer the outer decoder stack over nested expert lists."""
    expected = getattr(model.config, 'num_hidden_layers', None)
    candidates = []
    for name, module in model.named_modules():
        if not isinstance(module, (nn.ModuleList, nn.Sequential)) or len(module) < 2:
            continue
        if not all(isinstance(layer, type(module[0])) for layer in module):
            continue
        block = name.split('.')[-1] in ('h', 'block', 'blocks', 'layers')
        score = (block, len(module) == expected, -name.count('.'), len(module))
        candidates.append((score, [f'{name}.{i}' for i in range(len(module))]))
    return max(candidates, default=((), None))[1]


@torch.inference_mode()
def answer(model, tokenizer, app, prompt, limit):
    app.describe({'zh': prompt, 'en': prompt})
    chat = bool(tokenizer.chat_template)
    text = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': prompt}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False) if chat else prompt
    batch = tokenizer(text, add_special_tokens=not chat, return_tensors='pt').to(model.device)
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    seq = model.generate(**batch, max_new_tokens=limit, do_sample=False, num_beams=1,
                         temperature=1., top_p=1., top_k=50, pad_token_id=pad,
                         return_dict_in_generate=False)
    output = tokenizer.decode(seq[0, batch.input_ids.size(1):], skip_special_tokens=True,
                              clean_up_tokenization_spaces=False)
    app.output({'zh': output, 'en': output})
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--prompt')
    parser.add_argument('--lang', choices=('zh', 'en'), default='zh')
    parser.add_argument('--device', choices=('cpu', 'cuda'))
    parser.add_argument('--max-new-tokens', type=int, default=64)
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--threshold', type=float, default=.92)
    parser.add_argument('--compare-cutoffs', action='store_true')
    args = parser.parse_args()
    root = args.model.expanduser().resolve()
    if not root.is_dir() or not any(root.glob('*.safetensors')):
        parser.error('Expected a local model directory containing .safetensors files.')
    if args.max_new_tokens < 1:
        parser.error('--max-new-tokens must be positive.')
    if args.prompt is not None and not args.prompt.strip():
        parser.error('The supplied prompt is empty.')
    os.environ['HF_HUB_OFFLINE'] = os.environ['TRANSFORMERS_OFFLINE'] = '1'
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from monitor13 import watch

    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    dtype = torch.float32 if device == 'cpu' else (
        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    options = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(root, **options)
    model = AutoModelForCausalLM.from_pretrained(root, use_safetensors=True, dtype=dtype, **options)
    model = model.eval().to(device)
    with watch(model, name=f'{root.name} · {type(model).__name__}', layers=stacked_layers(model),
               lang=args.lang, browser=not args.no_browser,threshold=args.threshold) as app:
        if args.prompt:
            answer(model, tokenizer, app, args.prompt, args.max_new_tokens)
            if args.no_browser:
                state=app.info()
                if not state['frame'] or state['error'] or state['failures']:
                    raise RuntimeError('No usable complete observation')
                print(type(model).__name__, 'passes', state['captured'],
                      'layers',len(state['frame']['rows']),'patterns',state['topics']['groups'],
                      'errors',state['failures'],flush=True)
                if args.compare_cutoffs:
                    for cutoff in [.2,.4,.6,.8,.92]:
                        app.post('threshold',cutoff)
                        result=app.info()['topics']
                        print('cutoff',cutoff,'groups',result['groups'],'top counts',
                              [t['count'] for t in result['items']], 'total',result['total'])
                return
        if sys.stdin.isatty() or not args.prompt:
            hint = ('输入独立问题，空行结束输入，/quit 退出' if args.lang == 'zh'
                    else 'Enter independent prompts. Blank line ends input, /quit exits')
            print(hint, flush=True)
            while True:
                try:
                    prompt = input('> ').strip()
                except EOFError:
                    break
                if prompt == '/quit':
                    return
                if not prompt:
                    break
                answer(model, tokenizer, app, prompt, args.max_new_tokens)
        if not args.no_browser:
            app.wait()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
