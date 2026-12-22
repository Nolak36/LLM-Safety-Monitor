"""Offline CPU exercises of real torch.nn models with synthetic data."""
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
from threading import Barrier
import unittest
from unittest.mock import patch
import weakref

import torch
from torch import nn

from torchprobe13 import TorchProbe


class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(4, 4)
        self.again = self.first
        self.drop = nn.Dropout(.2)

    def forward(self, *, data):
        x = self.first(data['features'])
        y = self.again(self.drop(x))
        return dict(ignore=None, answer=(None, y), earlier=x)


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.events = []

    def validate(self, event):
        self.assertEqual(set(event), {'layers', 'input_shape', 'output_shape', 'ms'})
        self.assertGreaterEqual(event['ms'], 0.)
        json.dumps(event, allow_nan=False)
        for layer in event['layers']:
            self.assertEqual(set(layer), {'name', 'kind', 'shape', 'rms', 'mean', 'peak', 'zero', 'vector'})
            self.assertIsInstance(layer['kind'], str)
            self.assertTrue(all(isinstance(n, int) for n in layer['shape']))
            self.assertEqual(len(layer['vector']), 32)
            self.assertTrue(all(isinstance(x, float) for x in layer['vector']))
            self.assertLessEqual(0., layer['zero'])
            self.assertLessEqual(layer['zero'], 1.)

    def test_root_statistics_close_and_no_tensor_retention(self):
        module = nn.Identity()
        probe = TorchProbe(module, self.events.append)
        x = torch.tensor([[-3., 0.], [1., 2.]])
        ref = weakref.ref(x)
        self.assertIs(module(x), x)
        probe.close()
        probe.close()
        module(x)
        self.assertEqual(len(self.events), 1)
        event = self.events[0]
        self.validate(event)
        row, = event['layers']
        self.assertEqual((row['name'], row['kind'], row['shape']), ('<root>', 'Identity', [2, 2]))
        self.assertAlmostEqual(row['rms'], math.sqrt(3.5), places=6)
        self.assertEqual((row['mean'], row['peak'], row['zero']), (0., 3., .25))
        del x
        gc.collect()
        self.assertIsNone(ref())

    def test_training_exact_activations_rng_and_gradients_shared_aliases(self):
        model = Shared().train()
        x = torch.randn(3, 4, requires_grad=True)
        targets = (x, *model.parameters())
        state = torch.random.get_rng_state()
        expected = model(data={'features': x})['answer'][1]
        expected_grad = torch.autograd.grad(expected.square().sum(), targets)
        final_state = torch.random.get_rng_state()
        torch.random.set_rng_state(state)
        with TorchProbe(model, self.events.append):
            actual = model(data={'features': x})['answer'][1]
            actual_grad = torch.autograd.grad(actual.square().sum(), targets)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), final_state))
        self.assertTrue(torch.equal(actual, expected))
        for a, b in zip(actual_grad, expected_grad):
            self.assertTrue(torch.equal(a, b))
        event, = self.events
        self.validate(event)
        self.assertEqual(event['input_shape'], [3, 4])
        self.assertEqual(event['output_shape'], [3, 4])
        self.assertEqual([r['name'] for r in event['layers']], ['first', 'drop', 'first'])

    @torch.inference_mode()
    def test_convolution_and_inplace_activation(self):
        net = nn.Sequential(nn.Conv2d(1, 2, 3, bias=False), nn.ReLU(inplace=True),
                            nn.AvgPool2d(2), nn.Flatten(), nn.Linear(18, 3)).eval()
        net[0].weight.fill_(-1.)
        x = torch.ones(2, 1, 8, 8)
        baseline = net(x)
        with TorchProbe(net, self.events.append) as probe:
            self.assertTrue(torch.equal(net(x), baseline))
            self.assertEqual(probe.failures, 0)
        event, = self.events
        self.validate(event)
        self.assertEqual(event['output_shape'], [2, 3])
        self.assertEqual([r['name'] for r in event['layers']], ['0', '1', '2', '3', '4'])
        self.assertEqual(event['layers'][0]['mean'], -9.)
        self.assertEqual(event['layers'][1]['mean'], 0.)

    def test_gru_lstm_and_nested_return_values(self):
        x = torch.randn(2, 7, 4)
        for cls in (nn.GRU, nn.LSTM):
            net = cls(4, 6, batch_first=True, bidirectional=True).eval()
            with torch.no_grad(), TorchProbe(net, self.events.append):
                states, _ = net(x)
            event = self.events[-1]
            self.validate(event)
            self.assertEqual(event['output_shape'], [2, 7, 12])
            self.assertAlmostEqual(event['layers'][0]['mean'], states.mean().item(), places=6)

    def test_transformer_container_and_selected_names(self):
        layer = nn.TransformerEncoderLayer(8, 2, dim_feedforward=16, dropout=0., batch_first=True)
        model = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False).eval()
        x = torch.randn(2, 5, 8)
        expected = model(x)
        with TorchProbe(model, self.events.append):
            torch.testing.assert_close(model(x), expected)
        with TorchProbe(model, self.events.append, layers=['layers.1', 'layers.0.linear1']):
            torch.testing.assert_close(model(x), expected)
        all_layers, selected = self.events
        self.validate(all_layers)
        self.assertIn('layers.0.self_attn', [r['name'] for r in all_layers['layers']])
        self.assertEqual([r['name'] for r in selected['layers']], ['layers.0.linear1', 'layers.1'])
        self.assertEqual(selected['layers'][0]['shape'], [2, 5, 16])
        self.assertFalse(any(m._forward_hooks or m._forward_pre_hooks for m in model.modules()))

    def test_invalid_selection_and_non_tensor_structure(self):
        model = nn.Sequential(nn.Identity())
        with self.assertRaises(ValueError):
            TorchProbe(model, self.events.append, ['0', 'missing'])
        with self.assertRaises(TypeError):
            TorchProbe(model, self.events.append, '0')
        with TorchProbe(model, self.events.append, ['', '0']):
            model({'x': (None, torch.tensor([1., 2.]))})
            model(None)
        self.assertEqual([r['name'] for r in self.events[0]['layers']], ['0', '<root>'])
        self.assertEqual(self.events[0]['output_shape'], [2])
        self.assertEqual(self.events[1]['layers'], [])

    def test_vector_signed_order_and_continuity(self):
        x = torch.tensor([1., -1.]*128)
        m = nn.Identity()
        with TorchProbe(m, self.events.append):
            for sample in [x, x.flip(0), x*1.0001]:
                m(sample)
        a, b, c = (torch.tensor(e['layers'][0]['vector']) for e in self.events)
        self.assertGreater(a.norm().item(), .01)
        torch.testing.assert_close(a, -b)
        torch.testing.assert_close(c, a*1.0001, atol=1e-6, rtol=1e-5)

    def test_large_noncontiguous_scalar_empty_and_nonfinite(self):
        m = nn.Identity()
        with TorchProbe(m, self.events.append) as p:
            for x in [torch.ones(1).expand(65536, 2048), torch.tensor(4),
                      torch.empty(3, 0), torch.tensor([1+2j]), torch.tensor([True, False]),
                      torch.tensor([float('inf'), float('-inf'), float('nan'), 1e35])]:
                self.assertIs(m(x), x)
                self.validate(self.events[-1])
            self.assertEqual(p.failures, 0)
        self.assertEqual(self.events[0]['layers'][0]['mean'], 1.)
        self.assertEqual(self.events[2]['layers'][0]['vector'], [0.]*32)

    def test_failed_model_pass_is_not_emitted_and_next_is_clean(self):
        class Fail(nn.Sequential):
            def forward(self, x):
                y = super().forward(x)
                if x.ndim == 1:
                    raise ValueError('model error')
                return y
        model = Fail(nn.Linear(4, 4))
        with TorchProbe(model, self.events.append):
            with self.assertRaisesRegex(ValueError, 'model error'):
                model(torch.zeros(4))
            model(torch.zeros(1, 4))
        event, = self.events
        self.assertEqual(len(event['layers']), 1)
        self.assertEqual(event['input_shape'], [1, 4])

    def test_callback_errors_and_reentry_never_replace_output(self):
        model = nn.Identity()
        def callback(event):
            self.events.append(event)
            model(torch.zeros(2))
            raise OSError('observer unavailable')
        with TorchProbe(model, callback) as p:
            x = torch.ones(4, requires_grad=True)
            self.assertIs(model(x), x)
            with patch('torchprobe13._measure', side_effect=RuntimeError('unsupported')):
                self.assertIs(model(x), x)
            self.assertEqual(p.failures, 3)
        self.assertEqual(len(self.events), 2)
        self.assertEqual(self.events[-1]['layers'], [])

    def test_thread_local_forward_frames(self):
        barrier = Barrier(2)
        class Concurrent(nn.Sequential):
            def forward(self, x):
                y = super().forward(x)
                barrier.wait(timeout=5)
                return y
        model = Concurrent(nn.Identity())
        with TorchProbe(model, self.events.append), ThreadPoolExecutor(2) as pool:
            list(pool.map(model, [torch.ones(2), torch.ones(7)]))
        self.assertEqual(len(self.events), 2)
        for event in self.events:
            row, = event['layers']
            self.assertEqual(row['shape'], event['input_shape'])
            self.assertEqual(row['shape'], event['output_shape'])


if __name__ == '__main__':
    unittest.main()
