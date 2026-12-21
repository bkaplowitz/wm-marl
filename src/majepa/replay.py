"""Synchronous sequence replay with interleaved worker histories."""

from collections import deque

import numpy as np

SAMPLING = ("window", "episode")

_FIELDS = (
    "obs",
    "avail_actions",
    "agent_mask",
    "rewards",
    "is_first",
    "terminated",
    "truncated",
    "action",
    "logp",
)


class _Episodes:
    """Inclusive logical bounds of resident episodes with at least one transition."""

    def __init__(self, workers):
        self.starts = list(range(workers))
        self.closed = deque()
        self.current = []

    def append(self, first, offset, oldest):
        # Reset rows arrive in worker order, so closed ends are sorted by age.
        stride = len(self.starts)
        self.current.clear()
        for worker, reset in enumerate(first.ravel().tolist()):
            end = offset + worker
            start = self.starts[worker]
            if reset:
                if end - start >= 2 * stride:
                    self.closed.append((start, end - stride))
                self.starts[worker] = end
            elif end - stride >= max(start, oldest):
                self.current.append((start, end))
        while self.closed and self.closed[0][1] - stride < oldest:
            self.closed.popleft()

    def draw(self, rng, batch_size, length, oldest):
        """Pack a random suffix, then whole episodes, clipping the last to fit."""
        stride = len(self.starts)
        ticks = np.arange(length) * stride
        rows = np.empty((length, batch_size), dtype=np.int64)
        joins = np.zeros(rows.shape, dtype=bool)
        filled = np.zeros(batch_size, dtype=int)
        columns = np.arange(batch_size)
        n = len(self.closed)
        while columns.size:
            ids = rng.integers(n + len(self.current), size=columns.size)
            bounds = [self.closed[i] if i < n else self.current[i - n] for i in ids]
            start, end = np.asarray(bounds).T
            # The ring may have evicted a prefix, even partway through a worker tick.
            start = np.maximum(start, oldest + (start - oldest) % stride)
            if not filled.any():
                start += stride * rng.integers((end - start) // stride)
            count = np.minimum(1 + (end - start) // stride, length - filled[columns])
            joins[filled[columns], columns] = True
            for col, lo, size in zip(columns, start, count):
                pos = filled[col]
                rows[pos : pos + size, col] = lo + ticks[:size]
            filled[columns] += count
            columns = columns[filled[columns] < length]
        return rows, joins


class Replay:
    """Store arrival rows, including the action and log probability that led there."""

    def __init__(self, capacity: int, workers: int, seed: int, *, sampling="window"):
        if not 1 <= workers <= capacity:
            raise ValueError("Replay needs at least one row per worker")
        if sampling not in SAMPLING:
            raise ValueError(f"Unknown replay sampling: {sampling}")
        self._episodes = _Episodes(workers) if sampling == "episode" else None
        self.capacity = capacity
        self.workers = workers
        self._rng = np.random.default_rng(seed)
        self._written = 0
        self._data = {}

    def add(self, rows: list[dict]) -> None:
        """Append one row per worker in fixed order, excluding logging fields."""
        if len(rows) != self.workers:
            raise ValueError(f"Expected {self.workers} worker rows")
        batch = {key: np.asarray([row[key] for row in rows]) for key in _FIELDS}
        if not self._data:
            self._data = {
                key: np.empty((self.capacity, *value.shape[1:]), dtype=value.dtype)
                for key, value in batch.items()
            }
        for key, value in batch.items():
            buf = self._data[key]
            if value.shape[1:] != buf.shape[1:] or value.dtype != buf.dtype:
                raise ValueError(f"Replay shape or dtype changed for {key}")
        slots = (self._written + np.arange(self.workers)) % self.capacity
        for key, value in batch.items():
            self._data[key][slots] = value
        self._written += self.workers
        if self._episodes is not None:
            self._episodes.append(
                batch["is_first"],
                self._written - self.workers,
                max(0, self._written - self.capacity),
            )

    def ready(self, length: int) -> bool:
        """Episode sampling can fill a batch by drawing multiple segments."""
        if self._episodes is not None:
            return length > 0 and bool(self._episodes.closed or self._episodes.current)
        available = min(self._written, self.capacity)
        return length > 0 and available > (length - 1) * self.workers

    def sample(self, batch_size: int, length: int) -> dict[str, np.ndarray]:
        """Sample [time, batch, ...] copies, uniformly over windows or episodes."""
        if batch_size < 1 or not self.ready(length):
            raise ValueError("Need a positive batch size and a complete replay window")
        # Draw logical row IDs before wrapping so worker strides survive eviction.
        oldest = max(0, self._written - self.capacity)
        if self._episodes is None:
            stop = self._written - (length - 1) * self.workers
            starts = self._rng.integers(oldest, stop, size=batch_size)
            rows = starts + np.arange(length)[:, None] * self.workers
            joins = None
        else:
            rows, joins = self._episodes.draw(self._rng, batch_size, length, oldest)
        self.last_starts = rows[0].copy()
        slots = rows % self.capacity
        batch = {key: buf[slots] for key, buf in self._data.items()}
        if joins is not None:
            # Cut incoming edges and recurrent history without inventing timeouts.
            batch["is_first"][joins] = True
            batch["action"][joins] = 0
            batch["logp"][joins] = 0
        return batch
