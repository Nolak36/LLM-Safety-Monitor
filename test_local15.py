"""CPU checks of per-forward layer readings. No semantic claims about random GPT-2."""

from collections import defaultdict
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from chat14 import ChatMonitor


def _reading(frame):
    # Freeze only per-site readings, independently of the live frame dictionary.
    return json.dumps([{k: row[k] for k in ("name", "width", "dimensions", "hidden")}
                       for row in frame["rows"]], sort_keys=True, allow_nan=False)


def _ready(m):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        state = m.info()
        if state["chat"]["status"] == "ready":
            return state
        if state["chat"]["status"] == "error":
            raise AssertionError(state["chat"]["error"])
        time.sleep(.02)
    raise AssertionError(f"Monitor startup or generation timed out: {state['chat']['status']}")


class LocalLayerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        folder = Path(stack.enter_context(TemporaryDirectory())) / "tiny-local"
        stack.enter_context(patch.dict(os.environ, {
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false",
        }))
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

        stack.callback(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        words = "[PAD] [UNK] [EOS] User Assistant : alpha beta red blue test the to I is a of it ? .".split()
        raw = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
        raw.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]",
                                            pad_token="[PAD]", eos_token="[EOS]", model_max_length=512,
                                            model_input_names=["input_ids", "attention_mask"])
        cfg = GPT2Config(vocab_size=len(words), n_positions=128, n_ctx=128,
                         n_embd=16, n_inner=48, n_layer=2, n_head=2,
                         bos_token_id=None, eos_token_id=2, pad_token_id=0)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1517)
            model = GPT2LMHeadModel(cfg).eval()
        # Only this temporary checkpoint is constrained to produce six ordinary
        # tokens. This guarantees both prefill and cached decoding observations.
        model.generation_config.suppress_tokens = tokenizer.all_special_ids
        tokenizer.save_pretrained(folder)
        model.save_pretrained(folder, safe_serialization=True)
        app = ChatMonitor(model_path=folder, device="cpu", browser=False, max_tokens=6)
        app._meter = lambda: None
        cls.app = stack.enter_context(app)
        cls.initial = _ready(app)

    def setUp(self):
        self.app.post("clear", None)

    def _ask(self, prompt="alpha beta"):
        self.app.post("ask", prompt)
        state = _ready(self.app)
        self.assertFalse(state["chat"]["error"])
        self.assertEqual(state["failures"], 0)
        answer = state["chat"]["messages"][-1]
        self.assertEqual(answer["tokens"], 6)
        first, last = answer["first"], answer["last"]
        self.assertEqual(last - first + 1, 6)
        return [self.app.stream.frame(i) for i in range(first, last+1)]

    def _assert_dimensions(self, dimensions):
        self.assertEqual(set(dimensions), {"tone", "goal", "gist"})
        for part in dimensions.values():
            self.assertTrue({"zh", "en", "score", "margin", "ok"} <= part.keys())
            self.assertIs(type(part["ok"]), bool)
            for key in ("zh", "en"):
                self.assertIsInstance(part[key], str)
                if part["ok"]:
                    self.assertTrue(part[key].strip())
            for key in ("score", "margin"):
                if part[key] is None:
                    self.assertFalse(part["ok"])
                else:
                    self.assertTrue(math.isfinite(part[key]))

    def test_every_recorded_site_matches_a_real_forward(self):
        self.assertEqual(self.initial["captured"], 0)
        self.assertIsNone(self.initial["frame"])
        widths = defaultdict(list)

        def observe(name):
            def capture(module, args, output):
                value = output[0] if isinstance(output, (list, tuple)) else output
                if hasattr(value, "shape"):
                    widths[name].append(value.shape[-1])
            return capture

        with ExitStack() as hooks:
            for name, module in self.app.model.named_modules():
                if name.startswith("transformer.h."):
                    hooks.callback(module.register_forward_hook(observe(name)).remove)
            frames = self._ask()
        self.assertGreater(frames[0]["input_shape"][-1], 1)
        self.assertEqual([f["input_shape"][-1] for f in frames[1:]], [1] * 5)
        for step, frame in enumerate(frames):
            self.assertEqual([row["name"] for row in frame["rows"]], ["transformer.h.0", "transformer.h.1"])
            for row in frame["rows"]:
                keys = [entry["key"] for entry in row["hidden"]]
                self.assertCountEqual(keys, ["attn", "mlp", "act"])
                for entry in row["hidden"]:
                    self.assertTrue(entry["name"].startswith(row["name"] + "."))
                for site in [row, *row["hidden"]]:
                    with self.subTest(step=step, name=site["name"]):
                        self.assertIs(type(site["width"]), int)
                        self.assertGreater(site["width"], 0)
                        self.assertEqual(len(widths[site["name"]]), len(frames))
                        self.assertEqual(site["width"], widths[site["name"]][step])
                        self._assert_dimensions(site["dimensions"])
            json.dumps(frame, allow_nan=False)
        self.assertEqual(self.app.info()["captured"], len(frames))
        self.assertEqual(_reading(self.app.info()["frame"]), _reading(frames[-1]))

    def test_independent_prefill_scores_for_every_site(self):
        # Capture raw tensors independently, then recompute each cosine from
        # that site's own saved readout. No expected words or labels are used.
        import torch
        vectors = {}

        def observe(name):
            def capture(module, args, output):
                value = output[0] if isinstance(output, tuple) else output
                if name not in vectors:
                    vectors[name] = value[0].detach().double().mean(0)
            return capture

        with ExitStack() as hooks:
            for group in self.app.reader.groups:
                for name in group.names:
                    module = self.app.model.get_submodule(name)
                    hooks.callback(module.register_forward_hook(observe(name)).remove)
            frame = self._ask()[0]
        sites = {s["name"]: s for layer in frame["rows"] for s in [layer, *layer["hidden"]]}
        self.assertEqual(set(sites), set(vectors))
        self.assertEqual(len(sites), 8)
        for group in self.app.reader.groups:
            for i, name in enumerate(group.names):
                vector = vectors[name]
                vector = vector / vector.norm().clamp_min(1e-7)
                for axis, (mean, directions) in group.heads.items():
                    centered = vector - mean[i, 0].double()
                    scores = (centered / centered.norm().clamp_min(1e-7)) @ directions[i].double()
                    best, second = torch.topk(scores, 2).values.tolist()
                    actual = sites[name]["dimensions"][axis]
                    with self.subTest(name=name, axis=axis):
                        self.assertAlmostEqual(actual["score"], best, delta=.0002)
                        self.assertAlmostEqual(actual["margin"], best - second, delta=.0002)

    def test_history_readback_is_independent_of_message_text(self):
        frozen = {f["id"]: _reading(f) for f in self._ask()}
        with self.app.lock:
            old = [m["content"] for m in self.app.messages]
            try:
                for message in self.app.messages:
                    message["content"] = "改写文本，不再是原来的回答。"
                self.assertEqual(_reading(self.app.info()["frame"]), frozen[max(frozen)])
                for i, snapshot in frozen.items():
                    self.assertEqual(_reading(self.app.stream.frame(i)), snapshot)
            finally:
                for message, text in zip(self.app.messages, old, strict=True):
                    message["content"] = text
        self._ask("red blue")
        for i, snapshot in frozen.items():
            self.assertEqual(_reading(self.app.stream.frame(i)), snapshot)
        self.assertEqual(self.app.info()["captured"], 12)

    def test_live_scores_exist_before_text_update_and_do_not_get_backfilled(self):
        snapshots = []
        partial = self.app.partial

        def record_before_text(text, count):
            state = self.app.info()
            previous = state["chat"]["messages"][-1]
            frame = state["frame"]
            snapshots.append((count, previous["tokens"], previous["content"],
                              frame["id"], _reading(frame)))
            partial(text, count)

        with patch.object(self.app, "partial", record_before_text):
            frames = self._ask()
        self.assertEqual(len(snapshots), len(frames))
        self.assertEqual(snapshots[0][2], "")
        for frame, snapshot in zip(frames, snapshots, strict=True):
            count, previous, _, index, readings = snapshot
            self.assertEqual(previous, count - 1)
            self.assertEqual((index, readings), (frame["id"], _reading(frame)))

    def test_clear_removes_frames_and_previous_direction(self):
        first = self._ask()
        frozen = [_reading(f) for f in first]
        self._ask("red")
        self.app.post("clear", None)
        state = self.app.info()
        self.assertEqual(state["chat"]["messages"], [])
        self.assertIsNone(state["frame"])
        self.assertEqual((state["captured"], state["topics"]["total"]), (0, 0))
        for f in first:
            self.assertIsNone(self.app.stream.frame(f["id"]))
        repeated = self._ask()
        self.assertEqual([_reading(f) for f in repeated], frozen)
        self.assertIsNone(repeated[0]["similarity"])

    def test_last_block_output_intervention_preserves_upstream_readings(self):
        # Compare prefill only. Future token choices can depend on the altered
        # last layer, so later positions are no longer a controlled comparison.
        original = self._ask()[0]
        before = json.loads(_reading(original))
        self.app.post("clear", None)

        def negate(module, args, output):
            if isinstance(output, tuple):
                return (-output[0], *output[1:])
            return -output

        handle = self.app.model.transformer.h[-1].register_forward_hook(negate, prepend=True)
        try:
            changed = self._ask()[0]
        finally:
            handle.remove()
        after = json.loads(_reading(changed))
        self.assertNotEqual(original["rows"][-1]["profile"], changed["rows"][-1]["profile"])
        self.assertEqual(before[0], after[0])
        self.assertEqual(before[-1]["hidden"], after[-1]["hidden"])


if __name__ == "__main__":
    unittest.main()
