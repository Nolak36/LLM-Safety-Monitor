"""Read-only observation of ordinary eager PyTorch module calls.

Passes are reported in execution order. A shared module can occur repeatedly.
Shapes describe the first tensor in a nested structure. Statistics are sampled
over at most 4096 logical elements of each dense output. Runtime includes hook
overhead and the device synchronization needed to report the measurements.
"""
from collections.abc import Mapping
from contextlib import contextmanager
from threading import local
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F


_LIMIT = 4096


def _first(value, depth=0):
    if isinstance(value, torch.Tensor):
        return value
    if depth < 12 and isinstance(value, (Mapping, tuple, list)):
        values = value.values() if isinstance(value, Mapping) else value
        for item in values:
            t = _first(item, depth+1)
            if t is not None:
                return t
    return None


def _shape(value):
    try:
        t = _first(value)
        return list(t.shape) if t is not None else []
    except Exception:
        return []


def _sample(x):
    x = x.detach()
    n = x.numel()
    if n <= _LIMIT:
        values = x.reshape(-1)
    else:
        # Gather from strided/transposed views without a full contiguous copy.
        offsets = torch.arange(_LIMIT, device=x.device) * (n-1) // (_LIMIT-1)
        if x.is_contiguous():
            values = x.view(-1).index_select(0, offsets)
        else:
            values = x[torch.unravel_index(offsets, x.shape)]
    if values.is_complex():
        values = torch.view_as_real(values.resolve_conj()).reshape(-1)
    # Out-of-place operations only. Finite bounds keep squares JSON-safe.
    return values.float().nan_to_num(nan=0., posinf=1e15, neginf=-1e15).clamp(-1e15, 1e15)


@torch.no_grad()
def _measure(x):
    if x.layout != torch.strided or x.is_meta or x.is_nested or x.is_quantized:
        return None
    v = _sample(x)
    if not v.numel():
        return v.new_zeros(36)
    metrics = torch.stack((v.square().mean().sqrt(), v.mean(), (v == 0).float().mean(), v.abs().amax()))
    # Signed local averages preserve large-scale order. A fixed oscillating
    # projection also distinguishes patterns that cancel within a local bin.
    # No random numbers are consumed during training or inference.
    phase = torch.arange(v.numel(), device=v.device, dtype=torch.float32) * 2.39996323
    bands = torch.stack((v, v * phase.cos()))
    vector = F.adaptive_avg_pool1d(bands.unsqueeze(0), 16).flatten()
    return torch.cat((metrics, vector))


def _export(rows):
    # Transfer only a small matrix per device. Avoid a GPU wait at every leaf.
    devices = {}
    for index, (_, _, _, data) in enumerate(rows):
        devices.setdefault(data.device, []).append(index)
    result = [None]*len(rows)
    for indices in devices.values():
        values = torch.stack([rows[i][3] for i in indices]).tolist()
        for i, v in zip(indices, values):
            name, kind, shape, _ = rows[i]
            result[i] = dict(name=name, kind=kind, shape=shape, rms=v[0], mean=v[1],
                             zero=v[2], peak=v[3], vector=v[4:])
    return result


class TorchProbe:
    """Install one observer. Explicit layer names follow model.named_modules().

    An empty name selects the root. The root is displayed as <root>. Default
    discovery also handles MultiheadAttention, whose out_proj is functional.
    Access errors, unsupported tensors and observer failures do not abort the
    model. Call close() when finished, or use this as a context manager.
    """
    def __init__(self, model, emit, layers=None):
        if not isinstance(model, nn.Module) or not callable(emit):
            raise TypeError('Expected a torch.nn.Module and a callable emitter')
        if layers is None:
            targets = [(name, m) for name, m in model.named_modules()
                       if isinstance(m, nn.MultiheadAttention) or not any(True for _ in m.children())]
        else:
            if isinstance(layers, str):
                raise TypeError('layers must be a collection of exact module names')
            targets = []
            for name in layers:
                if not isinstance(name, str):
                    raise TypeError('Module names must be strings')
                try:
                    targets.append((name, model.get_submodule(name)))
                except AttributeError as exc:
                    raise ValueError(f'Unknown module {name!r}') from exc
        self._emit = emit
        self._state = local()
        self._handles = []
        self.failures = 0
        try:
            self._handles.append(model.register_forward_pre_hook(self._start, with_kwargs=True, prepend=True))
            seen = set()
            for name, mod in targets:
                # Aliases share one hook, while repeated calls each produce a row.
                if id(mod) not in seen:
                    seen.add(id(mod))
                    self._handles.append(mod.register_forward_hook(self._tap(name or '<root>')))
            self._handles.append(model.register_forward_hook(self._finish))
            # A failed pass never reaches _finish. Its partial data still needs
            # to be discarded before the next (possibly nested) call.
            self._handles.append(model.register_forward_hook(self._cleanup, always_call=True))
        except Exception:
            self.close()
            raise

    @contextmanager
    def suspended(self):
        """Exclude observer-only calls in this thread, including nested calls."""
        previous=getattr(self._state,'suspended',False)
        self._state.suspended=True
        try:
            yield
        finally:
            self._state.suspended=previous

    def _start(self, module, args, kwargs):
        if not hasattr(self._state, 'stack'):
            self._state.stack = []
        blocked = getattr(self._state, 'emitting', False) or getattr(self._state,'suspended',False)
        source=kwargs.get('input_ids')
        if source is None:source=(args, kwargs)
        self._state.stack.append(None if blocked else (perf_counter(), _shape(source), []))

    def _tap(self, name):
        def capture(module, args, output):
            stack = getattr(self._state, 'stack', ())
            if not stack or stack[-1] is None:
                return
            try:
                t = _first(output)
                if t is not None:
                    stats = _measure(t)
                    if stats is not None:
                        stack[-1][2].append((name, type(module).__name__, list(t.shape), stats))
            except Exception:
                self.failures += 1
        return capture

    def _finish(self, module, args, output):
        stack = getattr(self._state, 'stack', ())
        if not stack or stack[-1] is None:
            return
        start, shape, rows = stack[-1]
        self._state.emitting = True
        try:
            data = _export(rows)
            self._emit(dict(layers=data, ms=(perf_counter()-start)*1000,
                            input_shape=shape, output_shape=_shape(output)))
        except Exception:
            self.failures += 1
        finally:
            self._state.emitting = False

    def _cleanup(self, module, args, output):
        stack = getattr(self._state, 'stack', ())
        if stack:
            stack.pop()

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._state = local()
        self._emit = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
