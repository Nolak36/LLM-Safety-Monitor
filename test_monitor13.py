"""CPU SDK and loopback integration tests. No browser or hardware polling."""

from http.client import HTTPConnection
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

from monitor13 import Monitor, watch


def _call(app, path, payload=None, *, expected=200, headers=None):
    url = urlsplit(app.url)
    if url.hostname != "127.0.0.1" or not url.port:
        raise AssertionError("Expected an ephemeral loopback listener")
    conn = HTTPConnection(url.hostname, url.port, timeout=5)
    body = payload
    if payload is not None and not isinstance(payload, bytes):
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf8")
    request_headers = {"Content-Type": "application/json"} if body is not None else {}
    request_headers.update(headers or {})
    try:
        conn.request("POST" if body is not None else "GET",
                     path if path.startswith("/") else url.path + path, body, request_headers)
        res = conn.getresponse()
        data = res.read()
        if res.status != expected:
            raise AssertionError(f"{path} returned {res.status}, expected {expected}")
        return json.loads(data)
    finally:
        conn.close()


def _command(app, op, arg=None, expected=200):
    origin = "http://" + urlsplit(app.url).netloc
    return _call(app, "command", {"op": op, "arg": arg},
                 headers={"Origin": origin}, expected=expected)


def _sample(model="external-A", layer="signal", sign=1):
    return dict(model=model, ms=3.25, layers=[dict(name=layer, kind="External",
                values=[[sign, -2 * sign], [0, 0]])], input_shape=[1, 4], output_shape=[2, 2])


class ManualTests(unittest.TestCase):
    def test_fresh_import_and_push_without_torch(self):
        # A clean process catches accidental eager imports even if the main
        # test process has already run the PyTorch suite.
        code = """
import json, sys
sys.modules['torch'] = None
from monitor13 import Monitor
app = Monitor('plain arrays', browser=False)
app.describe({'zh':'外部数组'})
app.push({'layer-1':[[3, 4], [0, 0]]}, input_shape=[1, 4], output_shape=[2, 2])
app.output({'en':'readout'})
print(json.dumps(app.info(), allow_nan=False))
app.close()
"""
        completed = subprocess.run([sys.executable, "-B", "-c", code], check=True,
                                   cwd=Path(__file__).resolve().parent, capture_output=True,
                                   timeout=30, text=True)
        state = json.loads(completed.stdout)
        frame = state["frame"]
        self.assertEqual(state["captured"], 1)
        self.assertEqual((frame["pattern"], frame["rows"][0]["rms"]), (1, 2.5))
        self.assertEqual(frame["meta"]["zh"], "外部数组")
        self.assertEqual(frame["meta"]["output"], {"en": "readout"})
        self.assertEqual((frame["input_shape"], frame["output_shape"]), ([1, 4], [2, 2]))

    def test_annotations_and_output_do_not_affect_clusters(self):
        base, tagged = Monitor(browser=False), Monitor(browser=False)
        self.addCleanup(base.close)
        self.addCleanup(tagged.close)
        for i, sign in enumerate((1, 1, -1, -1, 1, 0)):
            layers = {"fixed": [1, 2, 3], "changes": [sign, -sign, 0]}
            tagged.describe({"zh": str(i), "goal": {"en": str(i % 2)}})
            self.assertEqual(base.push(layers), tagged.push(layers))
            tagged.output({"zh": "测量结果"})
            if i == 0:
                tagged.post("label", {"id": 1, "tone": {"zh": "显著"}})
        self.assertEqual(tagged.info()["labels"], 1)
        for app in (base, tagged):
            self.assertEqual(app.stream.frame(1)["pattern"], app.stream.frame(2)["pattern"])
            self.assertNotEqual(app.stream.frame(2)["pattern"], app.stream.frame(3)["pattern"])
        self.assertEqual(tagged.stream.frame(2)["match"]["seq"], 1)
        self.assertIsNone(tagged.stream.frame(3)["match"])
        self.assertEqual(tagged.info()["topics"]["contrast"]["name"], "changes")
        for x, y in zip(base.info()["topics"]["items"], tagged.info()["topics"]["items"], strict=True):
            for key in ("id", "count", "pct", "change", "series"):
                self.assertEqual(x[key], y[key])

    def test_invalid_push_is_not_captured(self):
        app = Monitor(browser=False)
        self.addCleanup(app.close)
        self.assertEqual(app.push({"data": [0, 0]}), 0)
        self.assertEqual(app.info()["topics"]["total"], 0)
        for invalid in ({}, {"data": [float("nan")]}, {"data": []}, {"data": ["text"]}):
            with self.assertRaises(ValueError):
                app.push(invalid)
        self.assertEqual(app.info()["captured"], 1)


class LoopbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Only disable unrelated system-resource sampling. Exercise real
        # server startup, request parsing, session locks and listener cleanup.
        stub = patch.object(Monitor, "_meter", lambda self: None)
        stub.start()
        cls.addClassCleanup(stub.stop)
        cls.app = Monitor(source="listen", adapter="HTTP", browser=False).start()
        cls.addClassCleanup(cls.app.close)

    def setUp(self):
        _command(self.app, "reset")

    def test_ingest_frames_and_label_lifecycle(self):
        m = self.app
        state = _call(m, "state")
        self.assertEqual(state["source"], "listen")
        self.assertIsNone(state["frame"])
        a = _call(m, "ingest", _sample())
        self.assertEqual(a["pattern"], 1)
        label = {"id": a["id"], "annotations": [
            {"key": {"zh": "来源"}, "value": {"zh": "测试设备", "en": "test unit"}}]}
        _command(m, "label", label)
        b = _call(m, "ingest", _sample())
        self.assertEqual((b["id"], b["pattern"]), (a["id"] + 1, a["pattern"]))
        frame = _call(m, f"frame/{b['id']}")
        self.assertEqual(frame["match"]["annotations"], label["annotations"])
        self.assertEqual(frame["rows"][0]["zero"], .5)
        self.assertEqual(frame["rows"][0]["shape"], [2, 2])
        self.assertEqual(len(frame["traces"][0]), 2)
        self.assertAlmostEqual(frame["similarity"], 1)
        _command(m, "clear_labels")
        self.assertIsNone(_call(m, "state")["frame"]["match"])
        self.assertEqual(_call(m, "state")["topics"]["total"], 2)

    def test_model_and_layout_transitions(self):
        m = self.app
        previous = _call(m, "ingest", _sample())
        for record in (_sample(model="external-B"), _sample(model="external-B", layer="new")):
            _command(m, "label", {"id": previous["id"], "goal": {"en": "old"}})
            before = _call(m, "state")
            current = _call(m, "ingest", record)
            after = _call(m, "state")
            self.assertGreater(after["generation"], before["generation"])
            self.assertEqual((after["labels"], after["captured"], current["pattern"]), (0, 1, 1))
            self.assertEqual(after["name"], record["model"])
            self.assertEqual(after["bounds"], [current["id"], current["id"]])
            self.assertIsNone(after["frame"]["similarity"])
            self.assertIsNone(after["frame"]["rows"][0]["cos"])
            _call(m, f"frame/{previous['id']}", expected=410)
            _command(m, "label", {"id": previous["id"], "goal": {"en": "stale"}}, 410)
            previous = current
        self.assertEqual(_call(m, "state")["changes"], 1)

    def test_invalid_payloads_do_not_reset_a_valid_stream(self):
        m = self.app
        a = _call(m, "ingest", _sample())
        _command(m, "label", {"id": a["id"], "goal": {"zh": "校准"}})
        before = _call(m, "state")
        for payload in (b"{", [], {}, dict(model="other", layers=[]),
                        dict(_sample(), input_shape=[-1]), dict(_sample(), ms=-1),
                        dict(_sample(), meta={"annotations": "bad"}),
                        dict(model="other", layers=[{"name": "empty", "values": []}])):
            with self.subTest(payload=payload):
                _call(m, "ingest", payload, expected=400)
        _command(m, "threshold", -1, 400)
        _command(m, "unsupported", expected=400)
        after = _call(m, "state")
        for key in ("name", "captured", "generation", "bounds", "frame", "labels", "threshold"):
            self.assertEqual(before[key], after[key])

    def test_request_boundaries(self):
        m = self.app
        _call(m, "/state", expected=404)
        _call(m, "missing", expected=404)
        _call(m, "ingest", _sample(), headers={"Content-Type": "text/plain"}, expected=403)
        _call(m, "ingest", _sample(), headers={"Origin": "http://example.invalid"}, expected=403)
        _call(m, "command", {"op": "reset"}, expected=403)
        self.assertEqual(_call(m, "state")["captured"], 0)

    def test_precomputed_vector_and_threshold_reset(self):
        m = self.app
        row = dict(name="readout", kind="vector", vector=[1, -1], shape=[2],
                   rms=1, mean=0, peak=1, zero=0)
        a = _call(m, "ingest", dict(model="upstream", layers=[row]))
        frame = _call(m, f"frame/{a['id']}")
        self.assertEqual(frame["rows"][0]["profile"], [.7071, -.7071])
        self.assertNotIn("vector", frame["rows"][0])
        original = _call(m, "state")["threshold"]
        self.addCleanup(_command, m, "threshold", original)
        _command(m, "threshold", .75)
        after = _call(m, "state")
        self.assertEqual((after["threshold"], after["captured"]), (.75, 1))
        self.assertEqual(_call(m, f"frame/{a['id']}")["rows"], frame["rows"])

    def test_watch_real_cpu_model_and_close(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is optional for external and manual mode")
        model = torch.nn.Sequential(torch.nn.Identity(), torch.nn.Tanh()).eval()
        x = torch.tensor([[1., -2., 3.]], device="cpu")
        expected = model(x)
        with watch(model, name="CPU probe", browser=False) as m:
            self.assertTrue(torch.equal(model(x), expected))
            s = _call(m, "state")
            self.assertEqual((s["source"], s["adapter"], s["captured"]), ("torch", "PyTorch", 1))
            self.assertEqual(s["failures"], 0)
            self.assertEqual([r["kind"] for r in s["frame"]["rows"]], ["Identity", "Tanh"])
            self.assertEqual(s["frame"]["input_shape"], [1, 3])
            _call(m, "ingest", _sample(), expected=409)
            self.assertEqual(m.info()["captured"], 1)
        self.assertTrue(torch.equal(model(x), expected))
        self.assertEqual(m.info()["captured"], 1)


if __name__ == "__main__":
    unittest.main()
