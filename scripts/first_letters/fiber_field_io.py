"""Bounded, atomic publication of immutable fibre inference chunks."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import time


def atomic_bytes(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_bytes(data)
    os.replace(temporary, path)


def write_chunk(out, key, data):
    """Presence is published last, after both directions; partial chunks are resumable."""
    cz, cy, cx = key
    for name, payload in zip(('nx', 'ny', 'presence'), data):
        directory = Path(out)/name/'0'/str(cz)/str(cy)
        directory.mkdir(parents=True, exist_ok=True)
        atomic_bytes(directory/str(cx), payload)


class ChunkWriter:
    """One ordered writer, at most four 6 MiB chunks waiting or writing.

    The caller transfers immutable bytes, never model tensors or views of a reused
    array. Backpressure bounds RAM even on a stalled disk. Exit drains the queue
    and propagates failures before the caller may publish successful metadata.
    max_pending=0 keeps synchronous writes for measured A/B replays.
    """
    def __init__(self, out, max_pending=4):
        if max_pending < 0:
            raise ValueError('max_pending must be nonnegative')
        self.out = Path(out)
        self.max_pending = max_pending
        self.pending = deque()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='fiber-output') if max_pending else None
        self.wait_seconds = 0.0

    def __enter__(self):
        return self

    def _wait_one(self):
        start = time.perf_counter()
        try:
            self.pending.popleft().result()
        finally:
            self.wait_seconds += time.perf_counter() - start

    def submit(self, key, data):
        data = tuple(data)
        if len(data) != 3 or any(not isinstance(payload, bytes) for payload in data):
            raise TypeError('A chunk needs immutable nx, ny and presence bytes')
        if self.pool is None:
            start = time.perf_counter()
            write_chunk(self.out, key, data)
            self.wait_seconds += time.perf_counter() - start
            return
        while self.pending and (len(self.pending) >= self.max_pending or self.pending[0].done()):
            self._wait_one()
        self.pending.append(self.pool.submit(write_chunk, self.out, tuple(key), data))

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                while self.pending:
                    self._wait_one()
        finally:
            if self.pool is not None:
                self.pool.shutdown(wait=True, cancel_futures=True)
