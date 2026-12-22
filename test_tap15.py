"""Offline CPU checks for per-module hidden-vector extraction."""
import gc
import unittest
import weakref

import torch
from torch import nn

from tap15 import HiddenTap
from torchprobe13 import TorchProbe


def reference(x, mask=None):
    rows = []
    for i, sample in enumerate(x):
        valid = sample if mask is None else sample[mask[i, -len(sample):].bool()]
        rows.append(valid[-32:].float().mean(0) if len(valid) else torch.zeros(x.size(-1)))
    return torch.stack(rows)


class Structured(nn.Module):
    def forward(self, x):
        return {'metadata': (x[..., 0], None), 'states': [x, x + 1]}


class TestTap(unittest.TestCase):
    def install(self, model, layers):
        tap = HiddenTap(model, layers)
        self.addCleanup(tap.close)
        return tap

    def test_masked_last_32_real_positions_and_finite_empty_rows(self):
        model = Structured()
        tap = self.install(model, [''])
        x = torch.arange(4*97*3).reshape(4, 97, 3).bfloat16()
        mask = torch.zeros(4, 97, dtype=torch.long)
        mask[0, :56] = 1
        mask[1, 68:] = 1
        mask[2, ::2] = 1
        x[~mask.bool()] = float('nan')
        with tap.collect(mask) as batch:
            result = model(x)
            self.assertIs(result['states'][0], x)
        self.assertEqual(batch[''].dtype, torch.float32)
        torch.testing.assert_close(batch[''], reference(x, mask))
        self.assertTrue(batch[''][3].eq(0.).all())
        self.assertEqual(tap.finish(), {})

    def test_inline_decode_and_no_mask(self):
        model = nn.Sequential(nn.Identity())
        tap = self.install(model, ['0'])
        self.assertEqual(tap.paths, {'0': {'out': '0'}})
        x = torch.randn(3, 80, 4)
        tap.begin(None)
        model(x)
        torch.testing.assert_close(tap.finish()['0'], reference(x))
        mask = torch.ones(3, 80)
        mask[0, -1] = 0
        with tap.collect(mask) as batch:
            model(x[:, -1:])
        torch.testing.assert_close(batch['0'], reference(x[:, -1:], mask))
        self.assertEqual(tap.failures, 0)

    def test_does_not_retain_inputs_or_change_gradients(self):
        model = nn.Sequential(nn.Linear(5, 9), nn.SiLU(), nn.Linear(9, 4))
        x = torch.randn(2, 12, 5, requires_grad=True)
        original = model(x)
        expected = torch.autograd.grad(original.sum(), (x, *model.parameters()))
        tap = self.install(model, ['0', '1', '2'])
        with tap.collect() as batch:
            out = model(x)
        self.assertTrue(torch.equal(out, original))
        actual = torch.autograd.grad(out.sum(), (x, *model.parameters()))
        for a, b in zip(expected, actual):
            self.assertTrue(torch.equal(a, b))
        for row in batch.values():
            self.assertIsNone(row.grad_fn)
            self.assertFalse(row.requires_grad)
            self.assertEqual(row.untyped_storage().nbytes(), row.numel()*4)
        ref = weakref.ref(x)
        del out, original, x
        gc.collect()
        self.assertIsNone(ref())

    def test_incomplete_pass_and_close(self):
        model = nn.Sequential(nn.Linear(3, 3), nn.Identity())
        tap = self.install(model, ['0', '1'])
        with self.assertRaises(RuntimeError):
            with tap.collect():
                model(torch.ones(2, 4, 9))
        self.assertEqual(tap.finish(), {})
        tap.begin()
        model(torch.ones(2, 4, 3))
        tap.begin()
        model[1](torch.ones(2, 1, 3))
        self.assertEqual(list(tap.finish()), ['1'])
        tap.close()
        tap.close()
        self.assertFalse(any(m._forward_hooks for m in model.modules()))
        with self.assertRaises(ValueError):
            HiddenTap(model, ['0', 'bad'])
        self.assertFalse(any(m._forward_hooks for m in model.modules()))

    def test_shared_act_module_has_independent_sites(self):
        activation = nn.SiLU()

        class MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.act_fn = activation

            def forward(self, x):
                return self.act_fn(x)

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = MLP()

            def forward(self, x):
                return self.mlp(x)

        model = nn.Sequential(Block(), Block())
        tap = self.install(model, ['0', '1'])
        x = torch.ones(1, 1, 2)
        with tap.collect() as batch:
            model(x)
        self.assertEqual(len(batch), 6)
        torch.testing.assert_close(batch['0.mlp.act_fn'], activation(x)[:, 0])
        torch.testing.assert_close(batch['1.mlp.act_fn'], activation(activation(x))[:, 0])

    @torch.inference_mode()
    def check_hf(self, model, names, attn, act):
        model.eval()
        ids = torch.arange(84).view(2, 42) % 43
        mask = torch.ones_like(ids)
        mask[0, 28:] = 0
        args = dict(input_ids=ids, attention_mask=mask, use_cache=False)
        before = model(**args).logits
        tap = self.install(model, names)
        expected = {}
        handles = []
        for name in names:
            paths = {'out': name, 'attn': name+'.'+attn, 'mlp': name+'.mlp', 'act': name+'.mlp.'+act}
            self.assertEqual(tap.paths[name], paths)
            for path in paths.values():
                def observe(mod, argv, out, path=path):
                    tensor = out[0] if isinstance(out, tuple) else out
                    expected[path] = reference(tensor, mask)
                handles.append(model.get_submodule(path).register_forward_hook(observe))
        try:
            tap.begin(mask)
            model.base_model(**args)
            batch = tap.finish()
            self.assertEqual(set(batch), set(expected))
            self.assertEqual(len(batch), 8)
            for path, row in batch.items():
                self.assertEqual(row.device.type, 'cpu')
                self.assertEqual(row.shape, (2, 40 if path.endswith('.'+act) else 16))
                torch.testing.assert_close(row, expected[path])
        finally:
            for h in handles:
                h.remove()
        # The existing telemetry callback retrieves the same forward's features.
        live = []
        pre = model.register_forward_pre_hook(lambda m, x: tap.begin(None))
        try:
            with TorchProbe(model, lambda data: live.append((data, tap.finish())), layers=names):
                actual = model(**args).logits
        finally:
            pre.remove()
        self.assertTrue(torch.equal(actual, before))
        (record, fresh), = live
        self.assertEqual(len(record['layers']), 2)
        self.assertEqual(fresh.keys(), batch.keys())
        self.assertEqual(tap.failures, 0)

    def test_random_qwen3(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        config = Qwen3Config(vocab_size=48, hidden_size=16, intermediate_size=40,
                             num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                             head_dim=8, max_position_embeddings=64)
        self.check_hf(Qwen3ForCausalLM(config), ['model.layers.0', 'model.layers.1'],
                      'self_attn', 'act_fn')

    def test_random_gpt2(self):
        from transformers import GPT2Config, GPT2LMHeadModel
        config = GPT2Config(vocab_size=48, n_embd=16, n_inner=40, n_layer=2,
                            n_head=2, n_positions=64)
        self.check_hf(GPT2LMHeadModel(config), ['transformer.h.0', 'transformer.h.1'],
                      'attn', 'act')


if __name__ == '__main__':
    unittest.main()
