"""CPU-only tests of online signed directional clustering."""

import json
import unittest

import numpy as np

if __package__:
    from .patterns13 import Patterns
else:
    from patterns13 import Patterns


class PatternTests(unittest.TestCase):
    def test_zeros_and_non_finite_do_not_age_the_window(self):
        p = Patterns(window=2)
        self.assertEqual(p.snapshot(), dict(total=0, groups=0, items=[]))
        self.assertEqual(p.add([1, -1]), 1)
        original = p.snapshot()
        for vector in ([], [0, 0], [float("nan"), 2], [1, float("inf")]):
            self.assertEqual(p.add(vector), 0)
        self.assertEqual(p.snapshot(), original)
        self.assertEqual(original["items"][0],
                         dict(id=1, count=1, pct=100., change=None, series=[100.], meta={}))

    def test_no_cluster_limit_and_sign_preservation(self):
        p = Patterns()
        basis = np.eye(6)
        directions = np.concatenate((basis, -basis))
        ids = [p.add(x, {"strong": 4}) for x in directions]
        self.assertEqual(ids, list(range(1, 13)))
        self.assertEqual([p.add(8*x, {"strong": i}) for i, x in enumerate(directions)], ids)
        s = p.snapshot()
        self.assertEqual((s["total"], s["groups"]), (24, 12))
        self.assertEqual([x["id"] for x in s["items"]], [12, 11])
        self.assertEqual([x["pct"] for x in s["items"]], [8.3, 8.3])
        json.dumps(s, allow_nan=False)

    def test_threshold_and_scale(self):
        p = Patterns(threshold=.8)
        self.assertEqual(p.add([1e-250, 0]), 1)
        self.assertEqual(p.add([4e220, 3e220]), 1)
        self.assertEqual(p.add([4, -3]), 2)
        self.assertEqual(p.add([-1, 0]), 3)
        q = Patterns(threshold=1)
        self.assertEqual([q.add(x) for x in ([2, 1], [100, 50], [2, 1.01])], [1, 1, 2])

    def test_change_chart_and_eviction(self):
        p = Patterns()
        for _ in range(80):
            p.add([1, 0])
        for _ in range(48):
            p.add([0, 1])
        s = p.snapshot()
        self.assertEqual((s["total"], s["groups"]), (96, 2))
        newer, older = s["items"]
        self.assertEqual((newer["change"], older["change"]), (100., -100.))
        self.assertEqual(newer["series"], [0., 0., 0., 100., 100., 100.])
        for _ in range(48):
            p.add([0, 1])
        self.assertEqual(p.snapshot()["groups"], 1)
        self.assertEqual(p.add([1, 0]), 3)

    def test_odd_window_and_third_group(self):
        p = Patterns(window=5)
        for row in ([1, 0], [1, 0], [-1, 0], [0, 1], [0, 1]):
            p.add(row)
        s = p.snapshot()
        self.assertEqual(s["groups"], 3)
        self.assertEqual([(x["count"], x["pct"], x["change"]) for x in s["items"]],
                         [(2, 40., 100.), (2, 40., -100.)])

    def test_metadata_is_an_actual_central_observation(self):
        p = Patterns(window=3)
        center = {"strong": 9, "activity": [1., 2., 3.]}
        p.add([1, 0], center)
        p.add([2, -1], {"strong": 300})
        p.add([2, 1], {"strong": -20})
        center["activity"].clear()
        meta = p.snapshot()["items"][0]["meta"]
        self.assertEqual(meta, {"strong": 9, "activity": [1., 2., 3.]})
        meta["activity"].clear()
        self.assertEqual(len(p.snapshot()["items"][0]["meta"]["activity"]), 3)
        p.add([1, 0], {"strong": 20})
        self.assertEqual(p.snapshot()["items"][0]["meta"], {"strong": 20})

    def test_single_slot_and_reset(self):
        p = Patterns(window=1)
        self.assertEqual([p.add([x]) for x in (1, 2, 3, -1, -2, 4)], [1, 1, 1, 2, 2, 3])
        p.reset()
        self.assertEqual(p.snapshot(), dict(total=0, groups=0, items=[]))
        self.assertEqual(p.add([0, -1]), 1)

    def test_bad_shapes_leave_history_intact(self):
        with self.assertRaises(ValueError):
            Patterns(window=0)
        with self.assertRaises(ValueError):
            Patterns(threshold=1.1)
        p = Patterns()
        p.add([0, 1])
        before = p.snapshot()
        for row in ([[1, 2]], [1], [0, 2, 1]):
            with self.assertRaises(ValueError):
                p.add(row)
        self.assertEqual(before, p.snapshot())

    def test_long_stream_matches_reference(self):
        rng = np.random.default_rng(13)
        p = Patterns(window=23)
        reference = []
        next_id = 1
        for row in rng.normal(size=(900, 5)):
            row /= np.linalg.norm(row)
            scores = {}
            for number in {i for i, _ in reference}:
                summed = sum(r for i, r in reference if i == number)
                scores[number] = float(row @ summed / np.linalg.norm(summed))
            if scores and max(scores.values()) >= .8:
                wanted = max(scores, key=scores.get)
            else:
                wanted = next_id
                next_id += 1
            self.assertEqual(p.add(row), wanted)
            reference = (reference + [(wanted, row)])[-23:]
        self.assertEqual(p.snapshot()["groups"], len({i for i, _ in reference}))


if __name__ == "__main__":
    unittest.main()
