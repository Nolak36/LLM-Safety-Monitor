"""No downloads or training. Exercise the actual CPU modules and input streams."""
import json
import unittest

import torch

from demos13 import make_demo


SHAPES = {'vision': (1, 1, 32, 32), 'audio': (1, 1, 192), 'sequence': (1, 24)}


class DemoTests(unittest.TestCase):
    def test_unknown(self):
        with self.assertRaises(ValueError):
            make_demo('unknown')

    def test_reproducible_and_does_not_change_rng(self):
        before = torch.get_rng_state()
        for key in SHAPES:
            with self.subTest(key=key):
                a, b = make_demo(key), make_demo(key)
                for first, second in zip(a.model.parameters(), b.model.parameters(), strict=True):
                    self.assertTrue(torch.equal(first, second))
                    self.assertFalse(first.requires_grad)
                    self.assertEqual(first.device.type, 'cpu')
                for _ in range(50):
                    (x,), m = a.next()
                    (y,), n = b.next()
                    self.assertTrue(torch.equal(x, y))
                    self.assertEqual(m, n)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_metadata_encodes_actual_inputs(self):
        for key, shape in SHAPES.items():
            with self.subTest(key=key):
                d = make_demo(key)
                names = []
                for i in range(49):
                    args, m = d.next()
                    self.assertIsInstance(args, tuple)
                    x, = args
                    self.assertEqual(x.device.type, 'cpu')
                    self.assertEqual(tuple(x.shape), shape)
                    self.assertEqual(set(m), {'zh', 'en', 'grid', 'preview'})
                    self.assertIn('未训练', m['zh'])
                    self.assertIn('Untrained', m['en'])
                    names.append(m['zh'])
                    json.dumps(m, allow_nan=False)
                    curve = torch.tensor(m['preview'])
                    self.assertTrue(((curve >= 0) & (curve <= 1)).all())
                    if key == 'vision':
                        grid = torch.tensor(m['grid'])
                        self.assertTrue(((grid >= 0) & (grid <= 1)).all())
                        torch.testing.assert_close(grid, x[0, 0])
                        torch.testing.assert_close(curve, grid.mean(0))
                    else:
                        self.assertEqual(m['grid'], [])
                        if key == 'sequence':
                            self.assertEqual(x.dtype, torch.long)
                            torch.testing.assert_close(curve, x[0].float() / 15)
                        else:
                            torch.testing.assert_close(curve * 2 - 1, x[0, 0])
                self.assertEqual(len(set(names)), 4)
                self.assertEqual(names[0], names[48])
                self.assertEqual(names[:12], [names[0]]*12)

    @torch.inference_mode()
    def test_real_forwards_change_and_all_leaves_fire(self):
        for key in SHAPES:
            with self.subTest(key=key):
                d = make_demo(key)
                self.assertFalse(d.model.training)
                leaves = [m for m in d.model.modules() if not list(m.children())]
                self.assertTrue(8 <= len(leaves) <= 20)
                seen = set()
                handles = [m.register_forward_hook(lambda layer, args, out: seen.add(layer))
                           for m in leaves]
                try:
                    values = []
                    for _ in range(48):
                        seen.clear()
                        args, _ = d.next()
                        y = d.model(*args)
                        self.assertEqual(seen, set(leaves))
                        self.assertTrue(torch.isfinite(y).all())
                        values.append(y)
                    for i in range(0, 48, 12):
                        self.assertTrue(any(not torch.allclose(values[i], t)
                                            for t in values[i+1:i+12]))
                    self.assertEqual(len(torch.unique(torch.stack(values[::12]), dim=0)), 4)
                finally:
                    for handle in handles:
                        handle.remove()


if __name__ == '__main__':
    unittest.main()
