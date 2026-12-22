"""Read-only, scoped feature extraction from eager HF decoder blocks."""
from collections.abc import Mapping
from contextlib import contextmanager
from threading import local

import torch
from torch import nn


_WINDOW = 32


def _tensor(value, depth=0):
    if isinstance(value, torch.Tensor):
        if value.ndim == 3 and value.is_floating_point() and value.layout == torch.strided:
            return value
    elif depth < 10 and isinstance(value, (Mapping, tuple, list)):
        for item in value.values() if isinstance(value, Mapping) else value:
            result = _tensor(item, depth+1)
            if result is not None:
                return result
    return None


class _Pass:
    def __init__(self, mask):
        if mask is not None:
            if not isinstance(mask, torch.Tensor) or mask.ndim != 2:
                raise ValueError('Expected a [batch, sequence] attention mask')
            mask = mask.detach().to(dtype=torch.bool, copy=True)
        self.mask = mask
        self.plans = {}
        self.batch = {}
        self.block = None

    def plan(self, device, b, s):
        key = device, b, s
        if key not in self.plans:
            if self.mask.shape[0] != b or self.mask.shape[1] < s:
                raise ValueError('Attention mask does not cover hidden positions')
            # During cached decoding a mask may include earlier K/V positions.
            valid = self.mask[:, -s:].to(device=device)
            indices = None
            if s > _WINDOW:
                positions = torch.arange(s, device=device).expand(b, -1)
                last = positions.masked_fill(~valid, -1).topk(_WINDOW, dim=1).values.flip(1)
                valid = last >= 0
                indices = last.clamp_min(0).unsqueeze(-1)
            count = valid.sum(1, keepdim=True).clamp_min(1).float()
            self.plans[key] = indices, (~valid).unsqueeze(-1), count
        return self.plans[key]

    @torch.no_grad()
    def pool(self, value):
        x = value.detach()
        b, s, d = x.shape
        if not s:
            return x.new_zeros((b, d), dtype=torch.float32)
        if self.mask is None:
            return x[:, -_WINDOW:].mean(1, dtype=torch.float32)
        ids, exclude, count = self.plan(x.device, b, s)
        if ids is not None:
            x = x.gather(1, ids.expand(-1, -1, d))
        # Masked NaNs must not enter sums, even for completely padded rows.
        return x.masked_fill(exclude, 0).sum(1, dtype=torch.float32) / count


class HiddenTap:
    """Capture one FP32 [batch, width] mean per executed module path.

    Call begin/finish on the forward thread. A new begin discards unfinished
    data. Repeated visits to a path keep its last value. No model inputs,
    full activations, or autograd references are retained after finish.
    """
    def __init__(self, model, layers: list[str]):
        if not isinstance(model, nn.Module) or isinstance(layers, str):
            raise TypeError('Expected a model and a sequence of decoder paths')
        self.paths = {}
        self._handles = []
        self._local = local()
        self._closed = False
        self.failures = 0
        modules = {}
        blocks = {}
        for name in layers:
            if not isinstance(name, str) or name in blocks:
                raise ValueError('Decoder paths must be distinct strings')
            try:
                block = model.get_submodule(name)
            except AttributeError as exc:
                raise ValueError(f'Unknown decoder block {name!r}') from exc
            blocks[name] = block
            paths = self.paths[name] = {'out': name}
            modules.setdefault(block, {})[name] = name

            def child(parent, prefix, role, choices):
                for attr in choices:
                    module = getattr(parent, attr, None)
                    if isinstance(module, nn.Module):
                        path = prefix + '.' + attr if prefix else attr
                        paths[role] = path
                        modules.setdefault(module, {})[name] = path
                        return module
                return None

            child(block, name, 'attn', ('self_attn', 'attn', 'attention'))
            mlp = child(block, name, 'mlp', ('mlp', 'feed_forward', 'ffn'))
            if mlp is not None:
                child(mlp, paths['mlp'], 'act', ('act_fn', 'act', 'activation_fn', 'activation'))

        try:
            shared = {block for sites in modules.values() if len(sites)>1 for block in sites}
            for name in shared:
                self._handles.append(blocks[name].register_forward_pre_hook(self._enter(name)))
            for module, sites in modules.items():
                self._handles.append(module.register_forward_hook(self._capture(sites)))
        except Exception:
            self.close()
            raise

    def _enter(self, name):
        def mark(module, args):
            state = getattr(self._local, 'state', None)
            if state is not None:
                state.block = name
        return mark

    def _capture(self, sites):
        direct = next(iter(sites.values())) if len(sites) == 1 else None

        def observe(module, args, output):
            state = getattr(self._local, 'state', None)
            if state is None:
                return
            try:
                name = direct if direct is not None else sites.get(state.block)
                tensor = _tensor(output)
                if tensor is not None and name is not None:
                    state.batch[name] = state.pool(tensor)
            except Exception:
                self.failures += 1
        return observe

    def begin(self, mask=None):
        if self._closed:
            raise RuntimeError('HiddenTap is closed')
        self._local.state = None
        self._local.state = _Pass(mask)

    def finish(self):
        state = getattr(self._local, 'state', None)
        self._local.state = None
        return {} if state is None else state.batch

    @contextmanager
    def collect(self, mask=None):
        self.begin(mask)
        state = self._local.state
        try:
            yield state.batch
        finally:
            if getattr(self._local, 'state', None) is state:
                self.finish()

    def close(self):
        self._closed = True
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._local = local()
