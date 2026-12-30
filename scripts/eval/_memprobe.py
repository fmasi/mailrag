"""Peak-memory probe for the eval scripts (macOS only).

Reads ``phys_footprint``, the figure macOS memory pressure counts. Unlike RSS it
includes Metal (MPS) allocations, which is where an embedding model lives.
"""

import ctypes
import os
import threading
import time


class _RusageInfoV2(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(40)]


def footprint() -> int:
    """This process's physical footprint in bytes."""
    lib = ctypes.CDLL("/usr/lib/libproc.dylib")
    info = _RusageInfoV2()
    if lib.proc_pid_rusage(os.getpid(), 2, ctypes.byref(info)) != 0:
        raise OSError("proc_pid_rusage failed")
    return info.f7  # ri_phys_footprint


class Peak:
    """``with Peak() as p: ...`` samples the footprint; ``p.bytes`` is the highest seen."""

    def __init__(self, interval: float = 0.02):
        self.bytes = 0
        self._interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.bytes = max(self.bytes, footprint())
            time.sleep(self._interval)

    def __enter__(self) -> "Peak":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self.bytes = max(self.bytes, footprint())
