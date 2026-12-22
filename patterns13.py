"""Online directional clustering of signed activations, without a codebook.

An observation belongs to the closest live centroid if it passes the cosine
threshold. Otherwise it starts a new group. IDs are stable until the last
member leaves the window. Past assignments are never rewritten.
"""

from collections import deque
from copy import deepcopy
from threading import Lock

import numpy as np

__all__ = ["Patterns"]


def _direction(vector):
    values = np.asarray(vector, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("Expected one vector per observation")
    if not values.size or not np.isfinite(values).all():
        return None
    # Scale first so that very large and subnormal inputs have finite norms.
    scale = np.max(np.abs(values))
    if scale == 0:
        return None
    row = values / scale
    return row / np.sqrt(row @ row)


def _distribution(indices, total):
    def share(begin, end):
        return 100. * sum(begin <= i < end for i in indices) / (end - begin)

    # For an odd window the middle observation is in the chart and overall
    # percentage, but outside both equal-sized comparison periods.
    half, bins = total // 2, min(total, 6)
    change = round(share(total-half, total) - share(0, half), 1) if half else None
    series = [round(share(i*total//bins, (i+1)*total//bins), 1) for i in range(bins)]
    return dict(count=len(indices), pct=round(share(0, total), 1), change=change, series=series)


class Patterns:
    """Bounded streaming state. Metadata is copied and never used to assign IDs."""

    def __init__(self, window=96, threshold=0.8):
        if type(window) is not int or window < 1:
            raise ValueError("window must be a positive integer")
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be a cosine from 0 to 1")
        self.window = window
        self.threshold = float(threshold)
        self._lock = Lock()
        self.reset()

    def reset(self):
        with self._lock:
            self._rows = deque()
            self._sums = {}
            self._counts = {}
            self._slots = {}
            self._ids = np.zeros(self.window, dtype=np.int64)
            self._centers = None
            self._next = 1

    def _nearest(self, row):
        if self._centers is None:
            self._centers = np.zeros((self.window, row.size), dtype=np.float64)
        elif row.size != self._centers.shape[1]:
            raise ValueError("Activation size changed. Reset before changing dimensions.")
        if self._slots:
            # One small batched dot product. Empty rows are masked because
            # signed similarities of all active groups can be negative.
            scores = np.einsum("ij,j->i", self._centers, row)
            scores[self._ids == 0] = -np.inf
            best = int(scores.argmax())
            if scores[best] >= self.threshold - 1e-12:
                return int(self._ids[best])
        number = self._next
        self._next += 1
        return number

    def _update(self, number, row, delta):
        if number not in self._slots:
            slot = int((self._ids == 0).argmax())
            self._slots[number] = slot
            self._ids[slot] = number
            self._sums[number] = np.zeros_like(row)
            self._counts[number] = 0
        slot = self._slots[number]
        self._counts[number] += delta
        if self._counts[number] == 0:
            del self._slots[number], self._counts[number], self._sums[number]
            self._centers[slot].fill(0)
            self._ids[slot] = 0
            return
        summed = self._sums[number]
        if delta > 0:
            summed += row
        else:
            summed -= row
        length = np.sqrt(summed @ summed)
        if length > 1e-12:
            self._centers[slot] = summed / length
        else:
            self._centers[slot].fill(0)

    def add(self, vector, meta=None) -> int:
        """Return a live ID, or 0 for empty, zero or non-finite observations."""
        row = _direction(vector)
        if row is None:
            return 0
        if meta is not None and not isinstance(meta, dict):
            raise TypeError("meta must be a dictionary or None")
        saved = deepcopy(meta) if meta else {}
        with self._lock:
            # Match before eviction so a stable direction keeps its identity
            # even when the window contains only one observation.
            number = self._nearest(row)
            if len(self._rows) == self.window:
                old, prior, _ = self._rows.popleft()
                self._update(old, prior, -1)
            self._update(number, row, 1)
            self._rows.append((number, row, saved))
            return number

    def snapshot(self, widths=None):
        """Top two groups by size, most recent first on ties. Units are % and pp."""
        with self._lock:
            rows = tuple(self._rows)
            total = len(rows)
            members = {}
            for i, (number, _, _) in enumerate(rows):
                members.setdefault(number, []).append(i)
            order = sorted(members, key=lambda key: (len(members[key]), members[key][-1]),
                           reverse=True)
            items = []
            for number in order[:2]:
                indices = members[number]
                center = self._centers[self._slots[number]]
                representative = max(indices, key=lambda i: (rows[i][1] @ center, i))
                items.append(dict(id=number, meta=deepcopy(rows[representative][2]),
                                  **_distribution(indices, total)))
            result = dict(total=total, groups=len(members), items=items)
            if widths and len(items)==2:
                # Partition the squared difference between the two means
                # by layer. Never infer importance or causality from this.
                a,b = order[:2]
                delta = self._sums[a]/self._counts[a] - self._sums[b]/self._counts[b]
                starts = np.cumsum([0,*widths])
                if starts[-1]!=len(delta) or min(widths)<1:
                    raise ValueError("Invalid layer partition")
                score = np.add.reduceat(delta*delta, starts[:-1])
                if score.sum()>1.e-16:
                    layer = int(score.argmax())
                    result['contrast'] = dict(layer=layer+1, pct=round(float(100*score[layer]/score.sum()),1))
            return result
