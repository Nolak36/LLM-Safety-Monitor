"""Offline setup check by default. Only --download contacts the Hugging Face Hub."""
import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
FOLDER = 'qwen3-4b-instruct-2507'
REPO = 'Qwen/Qwen3-4B-Instruct-2507'
REVISION = 'cdbee75f17c01a7cc42f958dc650907174af0554'
INDEX = 'model.safetensors.index.json'
FILES = ('LICENSE', 'config.json', 'generation_config.json', 'tokenizer_config.json',
         'tokenizer.json', 'vocab.json', 'merges.txt', INDEX,
         *(f'model-{i:05d}-of-00003.safetensors' for i in range(1, 4)))
REQUIRED = {'numpy': ((1, 24), None), 'torch': ((2, 1), None),
            'transformers': ((4, 56), 5), 'safetensors': ((0, 4, 3), None)}


def default_model() -> Path:
    override = os.environ.get('MEMORYLAB_MODEL', '').strip()
    if override:
        return Path(override).expanduser()
    local = ROOT / 'models' / FOLDER
    sibling = ROOT.parent / FOLDER
    return local if local.is_dir() or not sibling.is_dir() else sibling


def _version_ok(value, minimum, ceiling):
    # Compare the release prefix, including wheels such as 2.11.0+cu128.
    match = re.match(r'^(\d+(?:\.\d+)*)', value)
    if not match:
        return False
    release = tuple(map(int, match[1].split('.'))) + (0, 0)
    return release >= minimum and (ceiling is None or release[0] < ceiling)


def check_environment():
    ok = sys.version_info >= (3, 10)
    print('Python', sys.version.split()[0], 'OK' if ok else '需要 / need >=3.10')
    for name, (minimum, ceiling) in REQUIRED.items():
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:
            version = '缺失 / missing'
        valid = _version_ok(version, minimum, ceiling)
        spec = '>=' + '.'.join(map(str, minimum)) + (f',<{ceiling}' if ceiling else '')
        print(name, version, 'OK' if valid else '需要 / need ' + spec)
        ok = ok and valid
    if not ok:
        print('单独安装适用的 PyTorch，再运行 / Install PyTorch separately, then run')
        print('python -m pip install -r requirements.txt')
    return ok


def _file(path):
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f'缺少文件或文件为空 / missing or empty: {path.name}')
    with path.open('rb') as src:
        if src.read(44).startswith(b'version https://git-lfs.github.com/spec/'):
            raise ValueError(f'只有 LFS 指针 / LFS pointer only: {path.name}')
    return path


def _object(path):
    try:
        value = json.loads(_file(path).read_text(encoding='utf-8-sig'))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f'无效 JSON / invalid JSON: {path.name}') from exc
    if not isinstance(value, dict) or not value:
        raise ValueError(f'需要 JSON 对象 / expected JSON object: {path.name}')
    return value


def _weights(path, expected):
    # Only the safetensors header is read. Check indexed names and data extent.
    size = _file(path).stat().st_size
    problem = f'分片不完整 / invalid or truncated shard: {path.name}'
    with path.open('rb') as src:
        length = int.from_bytes(src.read(8), 'little')
        if not 2 <= length <= min(size - 8, 100_000_000):
            raise ValueError(problem)
        try:
            header = json.loads(src.read(length))
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(problem) from exc
    if not isinstance(header, dict):
        raise ValueError(problem)
    header.pop('__metadata__', None)
    if not header or not expected.issubset(header):
        raise ValueError(problem)
    spans = []
    for tensor in header.values():
        span = tensor.get('data_offsets') if isinstance(tensor, dict) else None
        if (not isinstance(span, list) or len(span) != 2 or
                any(type(i) is not int for i in span) or span[0] > span[1]):
            raise ValueError(problem)
        spans.append(span)
    end = 0
    for start, stop in sorted(spans):
        if start != end:
            raise ValueError(problem)
        end = stop
    if not end or 8 + length + end != size:
        raise ValueError(problem)
    return size


def check_model(root):
    root = Path(root).expanduser()
    if not root.is_dir():
        raise ValueError(f'模型目录不存在 / no model directory: {root}')
    config = _object(root / 'config.json')
    if not isinstance(config.get('model_type'), str) or not config['model_type'].strip():
        raise ValueError('缺少模型类型 / missing model_type in config.json')
    for name in ('generation_config.json', 'tokenizer_config.json'):
        if (root / name).exists():
            _object(root / name)
    if (root / 'tokenizer.json').is_file():
        if not _object(root / 'tokenizer.json').get('model'):
            raise ValueError('分词器无效 / invalid tokenizer.json')
    elif (root / 'vocab.json').is_file():
        _object(root / 'vocab.json')
        _file(root / 'merges.txt')
    else:
        alternatives = ('tokenizer.model', 'spiece.model', 'sentencepiece.bpe.model', 'vocab.txt')
        path = next((root / s for s in alternatives if (root / s).is_file()), None)
        if not path:
            raise ValueError('缺少分词器 / missing tokenizer files')
        _file(path)

    shards = {}
    if (root / INDEX).exists():
        mapping = _object(root / INDEX).get('weight_map')
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError('分片索引无效 / invalid weight_map')
        for key, filename in mapping.items():
            if not isinstance(filename, str) or not re.fullmatch(r'[\w.-]+\.safetensors', filename):
                raise ValueError('分片路径无效 / invalid shard filename')
            shards.setdefault(filename, set()).add(key)
    else:
        shards['model.safetensors'] = set()
    total = sum(_weights(root / name, keys) for name, keys in shards.items())
    return dict(model_type=config['model_type'], shards=len(shards), size=total)


def download():
    """Only the fixed public revision, with no Python or pickle files."""
    target = ROOT / 'models' / FOLDER
    if target.resolve() != target or target.parent.is_symlink() or target.is_symlink():
        raise ValueError('拒绝重定向目录 / redirected model directory')
    if target.exists() and any(target.iterdir()):
        pin = target / 'revision.txt'
        if pin.is_file() and pin.read_text(encoding='ascii').strip() == REVISION:
            if check_model(target)['model_type'] == 'qwen3':
                return target
        raise ValueError(f'已有文件，不覆盖 / destination is not empty: {target}')
    from huggingface_hub import snapshot_download
    target.mkdir(parents=True, exist_ok=True)
    print('下载到 / downloading to', target, REPO, REVISION)
    with TemporaryDirectory(dir=target, prefix='.incoming-') as tmp:
        snapshot_download(repo_id=REPO, revision=REVISION, allow_patterns=list(FILES),
                          local_dir=tmp, token=False, endpoint='https://huggingface.co')
        stage = Path(tmp)
        if check_model(stage)['model_type'] != 'qwen3':
            raise ValueError('下载模型不匹配 / unexpected model type')
        (stage / 'revision.txt').write_text(REVISION, encoding='ascii')
        for name in (*FILES, 'revision.txt'):
            source = stage / name
            if source.is_file():
                # On Windows rename refuses existing files. POSIX rename replaces
                # them, so publish via an exclusive link on the same filesystem.
                if os.name == 'nt':
                    source.rename(target / name)
                else:
                    os.link(source, target / name)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--check', action='store_true', help='离线预检（默认） / offline check (default)')
    group.add_argument('--download', action='store_true', help='下载官方模型 / download pinned Qwen3')
    parser.add_argument('--model', type=Path, help='预检本地模型目录 / local folder to check')
    args = parser.parse_args(argv)
    if args.download and args.model is not None:
        parser.error('--model 只用于预检 / --model is for offline checks only')
    ready = check_environment()
    try:
        root = download() if args.download else (args.model or default_model()).expanduser()
        print('模型目录 / model', root)
        info = check_model(root)
        print(f"OK {info['model_type']} · {info['shards']} 分片 / shards · {info['size']/2**30:.2f} GiB")
    except Exception as exc:
        print('失败 / failed:', exc, file=sys.stderr)
        if not args.download:
            print('python setup14.py --model PATH   |   python setup14.py --download', file=sys.stderr)
        return 1
    print('静态预检，未载入模型 / Static check only. No model loaded.')
    return 0 if ready else 1


if __name__ == '__main__':
    raise SystemExit(main())
