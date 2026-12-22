"""Offline tests. No model library, network, binary weights or GPU required."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import setup14 as s


def write_json(path, data):
    path.write_text(json.dumps(data), encoding='utf-8')


def model(root, split=True):
    root.mkdir(exist_ok=True, parents=True)
    write_json(root / 'config.json', {'model_type': 'qwen3' if split else 'qwen2'})
    write_json(root / 'tokenizer.json', {'model': {'type': 'BPE'}})
    files = ({f'w{i}': f'model-{i:05}-of-00003.safetensors' for i in range(1, 4)}
             if split else {'w1': 'model.safetensors'})
    for key, name in files.items():
        tensor = {'dtype': 'F32', 'shape': [1], 'data_offsets': [0, 4]}
        header = json.dumps({key: tensor}).encode()
        header += b' ' * (-len(header) % 8)
        (root / name).write_bytes(len(header).to_bytes(8, 'little') + header + bytes(4))
    if split:
        write_json(root / s.INDEX, {'weight_map': files})


class SetupChecks(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve() / 'package'
        self.root.mkdir()
        self.local = self.root / 'models' / s.FOLDER
        self.sibling = self.root.parent / s.FOLDER
        self.hub = Mock()
        for ctx in (patch.object(s, 'ROOT', self.root),
                    patch.dict(os.environ, MEMORYLAB_MODEL=''),
                    patch.dict(sys.modules, huggingface_hub=SimpleNamespace(snapshot_download=self.hub)),
                    redirect_stdout(StringIO()), redirect_stderr(StringIO())):
            ctx.__enter__()
            self.addCleanup(ctx.__exit__, None, None, None)

    def test_search_order_and_override(self):
        self.assertEqual(s.default_model(), self.local)
        model(self.sibling)
        self.assertEqual(s.default_model(), self.sibling)
        model(self.local, split=False)
        self.assertEqual(s.default_model(), self.local)
        self.assertEqual(s.check_model(s.default_model())['shards'], 1)
        os.environ['MEMORYLAB_MODEL'] = str(self.sibling)
        self.assertEqual(s.default_model(), self.sibling)
        self.assertEqual(s.check_model(s.default_model())['shards'], 3)

    @patch.object(s, 'check_environment', return_value=True)
    def test_no_implicit_download(self, env):
        self.assertEqual(s.main([]), 1)
        model(self.sibling, split=False)
        self.assertEqual(s.main([]), 0)
        self.assertEqual(s.main(['--check', '--model', str(self.sibling)]), 0)
        for bad in (['--down'], ['--download', '--model', '.'], ['--check', '--download']):
            with self.assertRaises(SystemExit):
                s.main(bad)
        self.hub.assert_not_called()

    def test_versions(self):
        with patch.object(s.metadata, 'version', side_effect={
                'numpy': '2.0.1', 'torch': '2.11.0+cu128', 'transformers': '4.57.6',
                'safetensors': '0.8.0'}.__getitem__):
            self.assertTrue(s.check_environment())
        with patch.object(s.metadata, 'version', side_effect=s.metadata.PackageNotFoundError):
            self.assertFalse(s.check_environment())
        self.assertFalse(s._version_ok('4.51', (4, 56), 5))
        self.assertFalse(s._version_ok('5.0.0', (4, 56), 5))

    def test_missing_and_truncated_shard(self):
        model(self.local)
        shard = self.local / 'model-00003-of-00003.safetensors'
        shard.write_bytes(shard.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, 'truncated'):
            s.check_model(self.local)
        shard.unlink()
        with self.assertRaisesRegex(ValueError, '00003-of-00003'):
            s.check_model(self.local)

    def test_bad_config_tokenizer_and_index(self):
        model(self.local)
        for name in ('config.json', 'tokenizer.json', s.INDEX):
            target = self.local / name
            original = target.read_bytes()
            target.write_bytes(b'not json')
            with self.assertRaises(ValueError):
                s.check_model(self.local)
            target.unlink()
            with self.assertRaises(ValueError):
                s.check_model(self.local)
            target.write_bytes(original)
        for value in ('../model.safetensors', r'..\x.safetensors', 'x.bin', 'C:x.safetensors'):
            write_json(self.local / s.INDEX, {'weight_map': {'w1': value}})
            with self.assertRaisesRegex(ValueError, 'filename'):
                s.check_model(self.local)

    def test_fixed_download_and_reuse(self):
        os.environ['MEMORYLAB_MODEL'] = str(self.sibling)

        def fake(**options):
            self.assertEqual(options['revision'], s.REVISION)
            self.assertEqual(options['repo_id'], 'Qwen/Qwen3-4B-Instruct-2507')
            self.assertFalse(options['token'])
            self.assertFalse(any(x.endswith(('.py', '.bin')) for x in options['allow_patterns']))
            stage = Path(options['local_dir'])
            self.assertEqual(stage.parent, self.local)
            model(stage)
            (stage / 'not-allowed.py').write_text('raise Exception()')

        self.hub.side_effect = fake
        self.assertEqual(s.download(), self.local)
        self.assertEqual(s.download(), self.local)
        self.hub.assert_called_once()
        self.assertFalse(self.sibling.exists())
        self.assertFalse((self.local / 'not-allowed.py').exists())
        self.assertEqual((self.local / 'revision.txt').read_text(), s.REVISION)

    def test_never_replace_other_model(self):
        model(self.local, split=False)
        with self.assertRaisesRegex(ValueError, 'not empty'):
            s.download()
        self.assertEqual(s.check_model(self.local)['model_type'], 'qwen2')
        self.hub.assert_not_called()

    def test_redirect_rejected_without_fetch(self):
        with patch.object(Path, 'resolve', return_value=self.sibling):
            with self.assertRaisesRegex(ValueError, 'redirected'):
                s.download()
        self.hub.assert_not_called()

    def test_incomplete_transfer_does_not_publish(self):
        def incomplete(**options):
            stage = Path(options['local_dir'])
            model(stage)
            (stage / 'model-00001-of-00003.safetensors').unlink()

        self.hub.side_effect = incomplete
        with self.assertRaises(ValueError):
            s.download()
        self.assertFalse((self.local / 'revision.txt').exists())
        self.assertFalse((self.local / 'config.json').exists())


if __name__ == '__main__':
    unittest.main()
