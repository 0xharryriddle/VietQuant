"""Persistent process pools and shared-memory arrays for parallel searches (stdlib + NumPy).

Starting a worker process costs hundreds of milliseconds (interpreter, NumPy and VietQuant
imports), more than most sweeps take.  Pools are therefore created once per worker count and
reused for the life of the process; large arrays travel once per sweep through
``multiprocessing.shared_memory`` instead of being pickled with every task.
"""

from __future__ import annotations

import atexit
import threading
from concurrent.futures import ProcessPoolExecutor
from typing import Any

_POOLS: dict[int, ProcessPoolExecutor] = {}
_LOCK = threading.Lock()

#: seconds a cold pool costs before its first task runs (spawn + imports), a conservative
#: estimate used only to decide whether parallelism can pay; measured 0.3-0.5 s on macOS
COLD_START_S = 0.5
WARM_START_S = 0.02


def pool_is_warm(workers: int) -> bool:
    return workers in _POOLS


def get_pool(workers: int) -> ProcessPoolExecutor:
    """The shared pool of ``workers`` processes (created on first use)."""
    with _LOCK:
        pool = _POOLS.get(workers)
        if pool is None:
            pool = _POOLS[workers] = ProcessPoolExecutor(workers)
        return pool


def drop_pool(workers: int) -> None:
    """Forget a broken pool so the next call starts a fresh one."""
    with _LOCK:
        pool = _POOLS.pop(workers, None)
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)


def shutdown_pools() -> None:
    with _LOCK:
        pools = list(_POOLS.values())
        _POOLS.clear()
    for pool in pools:
        pool.shutdown(wait=True, cancel_futures=True)


atexit.register(shutdown_pools)


def worth_parallel(remaining_serial_s: float, workers: int) -> bool:
    """Whether farming out ``remaining_serial_s`` seconds of work to ``workers`` processes
    beats finishing serially (start-up plus the parallel share must be shorter)."""
    start = WARM_START_S if pool_is_warm(workers) else COLD_START_S
    return remaining_serial_s * (1.0 - 1.0 / workers) > start * 1.5


def n_tasks(remaining_serial_s: float, workers: int, min_task_s: float = 0.1) -> int:
    """Number of tasks: enough to balance load (up to 4 per worker) while each stays at least
    ``min_task_s`` of work."""
    return max(1, min(workers * 4, int(remaining_serial_s / min_task_s)))


# ----------------------------------------------------------------- shared arrays


class SharedArrays:
    """Copies NumPy arrays (keeping their memory layout) into shared memory.

    ``descriptor`` is a small picklable mapping workers pass to :func:`attach_arrays`.
    Use as a context manager: the segments are closed and unlinked on exit."""

    def __init__(self, arrays: dict[str, Any]) -> None:
        from multiprocessing import shared_memory

        import numpy as np

        self._blocks: list[Any] = []
        self.descriptor: dict[str, tuple[str, tuple[int, ...], str, tuple[int, ...]]] = {}
        try:
            for key, array in arrays.items():
                compact = np.array(array, order="K", copy=True)
                block = shared_memory.SharedMemory(create=True, size=max(1, compact.nbytes))
                self._blocks.append(block)
                view = np.ndarray(
                    compact.shape, compact.dtype, buffer=block.buf, strides=compact.strides
                )
                view[...] = compact
                self.descriptor[key] = (
                    block.name,
                    compact.shape,
                    compact.dtype.str,
                    compact.strides,
                )
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        for block in self._blocks:
            try:
                block.close()
                block.unlink()
            except (BufferError, FileNotFoundError):
                pass
        self._blocks = []

    def __enter__(self) -> SharedArrays:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


_ATTACHED: dict[str, tuple[list[Any], dict[str, Any]]] = {}


def attach_arrays(token: str, descriptor: dict[str, Any]) -> dict[str, Any]:
    """Worker side: arrays of one sweep (cached per ``token``; older sweeps are released)."""
    from multiprocessing import shared_memory

    import numpy as np

    hit = _ATTACHED.get(token)
    if hit is not None:
        return hit[1]
    for old in list(_ATTACHED):
        blocks, _arrays = _ATTACHED.pop(old)
        del _arrays
        for block in blocks:
            try:
                block.close()
            except BufferError:
                pass
    blocks, arrays = [], {}
    for key, (name, shape, dtype, strides) in descriptor.items():
        block = shared_memory.SharedMemory(name=name)
        blocks.append(block)
        arrays[key] = np.ndarray(shape, np.dtype(dtype), buffer=block.buf, strides=strides)
    _ATTACHED[token] = (blocks, arrays)
    return arrays
