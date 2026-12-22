"""Offline integration tests using a tiny random CPU GPT-2 in a temp folder.

The fixture is for protocol, streaming and telemetry tests. It has never been
trained and its output must not be interpreted as a measure of answer quality.
"""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
import unittest
from unittest.mock import patch

from chat14 import ChatMonitor


def _session(path):
    app = ChatMonitor(model_path=path, lang="en", browser=False, device="cpu", max_tokens=16)
    # Do not query host hardware. Use the real listener, loader and generator.
    app._meter = lambda: None
    return app


def _wait(app, status="ready", timeout=45):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = app.info()
        chat = state["chat"]
        if chat["status"] == status:
            return state
        if chat["status"] == "error":
            raise AssertionError(chat["error"])
        time.sleep(.01)
    raise AssertionError(f"Timed out waiting for {status}, last chat state {chat!r}")


class ValidationTests(unittest.TestCase):
    def test_missing_local_directory(self):
        with TemporaryDirectory() as d:
            missing = Path(d) / "no-such-local-checkpoint"
            with _session(missing) as app:
                state = _wait(app, "error")
                self.assertTrue(state["chat"]["error"])
                self.assertEqual(state["chat"]["messages"], [])
                self.assertEqual(state["captured"], 0)
                self.assertFalse(missing.exists())
                with self.assertRaises(ValueError):
                    app.post("ask", "test")

    def test_invalid_configuration(self):
        for options in ({"device": "unknown"}, {"max_tokens": 0}, {"max_tokens": 2049}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                ChatMonitor(model_path=Path("unused"), browser=False, **options)


class ChatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.path = Path(temp.name) / "tiny-offline-gpt2"
        env = patch.dict(os.environ, {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "TOKENIZERS_PARALLELISM": "false",
        })
        env.start()
        cls.addClassCleanup(env.stop)
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        words = ["[PAD]", "[UNK]", "[EOS]", "User", "Assistant", ":", "alpha", "beta",
                 "test", "red", "green", "blue", "sun", "moon", "sky", "star"]
        raw = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
        raw.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]",
            model_max_length=512, model_input_names=["input_ids", "attention_mask"])
        config = GPT2Config(vocab_size=len(words), n_positions=96, n_ctx=96, n_embd=16,
                            n_head=2, n_layer=2, bos_token_id=None,
                            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1403)
            model = GPT2LMHeadModel(config).eval()
        # Reserve room for a reproducible stop test, independent of the random
        # checkpoint's tendency to choose a padding or end-of-sequence token.
        model.generation_config.suppress_tokens = tokenizer.all_special_ids
        tokenizer.save_pretrained(cls.path)
        model.save_pretrained(cls.path, safe_serialization=True)
        if not (cls.path / "model.safetensors").is_file():
            raise AssertionError("Expected a local safetensors checkpoint")

    def setUp(self):
        self.app = _session(self.path)
        self.addCleanup(self.app.close)
        self.app.start()
        initial = _wait(self.app)
        self.assertEqual(initial["chat"]["error"], "")
        self.assertEqual(initial["chat"]["device"], "cpu")
        self.assertEqual(initial["chat"]["messages"], [])
        self.assertEqual(initial["captured"], 0)
        self.assertEqual(initial["lang"], "en")

    def _ask(self, text):
        self.app.post("ask", text)
        state = _wait(self.app)
        chat = state["chat"]
        self.assertEqual(chat["error"], "")
        self.assertEqual(chat["reason"], "limit")
        user, reply = chat["messages"][-2:]
        self.assertEqual((user["role"], user["content"]), ("user", text.strip()))
        self.assertEqual(reply["role"], "assistant")
        self.assertTrue(reply["content"].strip())
        self.assertEqual(reply["tokens"], 16)
        self.assertEqual(reply["last"] - reply["first"] + 1, reply["tokens"])
        self.assertEqual(state["frame"]["id"], reply["last"])
        self.assertIn("Decoding", state["frame"]["meta"]["en"])
        self.assertFalse(state["frame"]["meta"]["output"])
        self.assertEqual(state["failures"], 0)
        json.dumps(state, ensure_ascii=False, allow_nan=False)
        return state

    def test_two_turns_record_prefill_and_decoding_frames(self):
        self.assertEqual(self.app.model.config.model_type, "gpt2")
        self.assertFalse(self.app.tokenizer.chat_template)
        first = self._ask("  alpha beta  ")
        second = self._ask("green")
        self.assertEqual((first["captured"], second["captured"]), (16, 32))
        self.assertEqual(second["chat"]["messages"][:2], first["chat"]["messages"])
        self.assertEqual(second["chat"]["context_turns"], 2)
        self.assertEqual(second["chat"]["layers"], 2)
        self.assertEqual(second["topics"]["total"], 32)
        a, b = second["chat"]["messages"][1::2]
        self.assertEqual(a["last"] + 1, b["first"])
        prefill = self.app.stream.frame(b["first"])
        self.assertGreater(prefill["input_shape"][-1],
                           self.app.stream.frame(a["first"])["input_shape"][-1])
        self.assertEqual(second["frame"]["input_shape"][-1], 1)
        self.assertEqual([r["name"] for r in prefill["rows"]], ["transformer.h.0", "transformer.h.1"])
        self.assertIn("Prefill", prefill["meta"]["en"])
        self.assertNotIn("green", prefill["meta"]["en"])

    def test_custom_tokenizer_template_receives_previous_turns(self):
        # Change only this temporary in-memory tokenizer. The template uses
        # one extra marker per message so it differs from the plain fallback.
        tokenizer = self.app.tokenizer
        tokenizer.chat_template = (
            "{% for m in messages %}star {{ m['content'] }} {% endfor %}"
            "{% if add_generation_prompt %}moon{% endif %}")
        self._ask("alpha")
        second = self._ask("beta")
        messages = second["chat"]["messages"]
        expected = "star alpha star " + messages[1]["content"] + " star beta moon"
        prefill = self.app.stream.frame(messages[3]["first"])
        self.assertEqual(prefill["input_shape"][-1], len(tokenizer.encode(expected, add_special_tokens=False)))
        self.assertEqual(second["chat"]["context_turns"], 2)

    def test_clear_removes_old_frames_and_restarts_deterministically(self):
        first = self._ask("sun")
        old_id = first["frame"]["id"]
        self.app.post("clear", None)
        cleared = self.app.info()
        self.assertEqual(cleared["chat"]["messages"], [])
        self.assertEqual(cleared["chat"]["turn"], 0)
        self.assertEqual((cleared["captured"], cleared["topics"]["total"]), (0, 0))
        self.assertIsNone(cleared["frame"])
        self.assertIsNone(self.app.stream.frame(old_id))
        repeat = self._ask("sun")
        self.assertEqual(first["chat"]["messages"][-1]["content"],
                         repeat["chat"]["messages"][-1]["content"])
        self.assertEqual(repeat["chat"]["context_turns"], 1)

    def test_input_validation_preserves_state(self):
        for text in ("", " \n\t", "字" * 4097, None, 42, []):
            with self.assertRaises(ValueError):
                self.app.post("ask", text)
        self.assertEqual(self.app.info()["chat"]["messages"], [])
        self.assertEqual(self.app.info()["captured"], 0)
        self._ask("test")

    def test_stop_and_busy_operations_during_real_stream(self):
        started, release = Event(), Event()
        partial = self.app.partial

        def pause_after_first_token(text, count):
            partial(text, count)
            if count == 1:
                started.set()
                if not release.wait(15):
                    raise TimeoutError("Test did not release the generated token")

        with patch.object(self.app, "partial", pause_after_first_token):
            try:
                self.app.post("ask", "blue")
                self.assertTrue(started.wait(20), self.app.info()["chat"])
                current = self.app.info()["chat"]
                self.assertEqual(current["status"], "generating")
                self.assertEqual(current["messages"][-1]["tokens"], 1)
                self.assertTrue(current["messages"][-1]["content"].strip())
                with self.assertRaises(ValueError):
                    self.app.post("ask", "red")
                with self.assertRaises(ValueError):
                    self.app.post("clear", None)
                self.app.post("stop", None)
            finally:
                release.set()
            stopped = _wait(self.app)["chat"]
        self.assertEqual(stopped["reason"], "stopped")
        self.assertEqual(stopped["error"], "")
        self.assertEqual(stopped["messages"][-1]["tokens"], 1)
        self.assertEqual(len(self._ask("star")["chat"]["messages"]), 4)

    def test_context_limit_discards_old_pairs_and_rejects_oversize_prompt(self):
        self._ask("sun")
        # Fits on its own but not after a complete previous question and reply.
        trimmed = self._ask("green " * 68)
        self.assertEqual(trimmed["chat"]["context_turns"], 1)
        self.assertEqual(len(trimmed["chat"]["messages"]), 4)
        self.app.post("ask", "moon " * 110)
        failed = _wait(self.app)
        self.assertEqual(failed["chat"]["reason"], "failed")
        self.assertTrue(failed["chat"]["error"])
        self.assertEqual(failed["chat"]["messages"], trimmed["chat"]["messages"])
        self.assertEqual(failed["captured"], trimmed["captured"])
        self._ask("test")


if __name__ == "__main__":
    unittest.main()
