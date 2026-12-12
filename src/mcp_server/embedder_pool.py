"""One lazily loaded, idle-releasing bge-m3 embedder per MCP server process.

Why this exists: ``get_searcher`` caches a searcher per ``(collection, url,
mode)``, and each searcher used to build its *own* ``BgeM3Embedder``. Every
extra collection or mode a session touched therefore loaded another ~1.1 GB
copy of the same weights (one process reached four copies, 6.2 GB). Worse, a
key lookup such as ``get_thread`` loaded the model although it never encodes
anything.

``SharedEmbedder`` fixes both: every searcher in the process shares the one
instance, the model loads on the first ``encode`` (not at construction), and it
is dropped again after ``MAILRAG_MCP_EMBEDDER_IDLE_S`` seconds without use
(default 600; ``0`` keeps it loaded for good). The next search pays a reload.
In-process, the Python/torch runtime stays resident after a release; only the
weights and the accelerator cache go. With ``MAILRAG_MCP_EMBED_WORKER=1`` the
model lives in a child process that is ended instead, which returns everything.
"""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

DEFAULT_IDLE_SECONDS = 600.0
MEMO_SIZE = 16
IDLE_ENV = "MAILRAG_MCP_EMBEDDER_IDLE_S"


def resolve_idle_seconds(raw: Optional[str] = None) -> float:
    """Idle timeout from ``$MAILRAG_MCP_EMBEDDER_IDLE_S``; bad or negative -> default."""
    raw = os.environ.get(IDLE_ENV) if raw is None else raw
    if raw is None or not str(raw).strip():
        return DEFAULT_IDLE_SECONDS
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_IDLE_SECONDS
    return value if value >= 0 else DEFAULT_IDLE_SECONDS


def _release_accelerator_cache() -> None:
    """Hand freed accelerator memory back to the OS (best effort, never raises)."""
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # pragma: no cover - torch absent or backend quirk
        pass


class SharedEmbedder:
    """Drop-in for ``BgeM3Embedder`` that loads on demand and unloads when idle."""

    # Fixed for bge-m3 and readable without loading the model (mirrors BgeM3Embedder).
    name: str = "BAAI/bge-m3"
    dim: int = 1024
    produces_sparse: bool = True

    def __init__(
        self,
        loader: Optional[Callable[[], Any]] = None,
        idle_seconds: Optional[float] = None,
        clock: Callable[[], float] = time.monotonic,
        start_watcher: bool = True,
        poll_seconds: Optional[float] = None,
    ):
        self._loader = loader or _default_loader
        self._idle = resolve_idle_seconds() if idle_seconds is None else idle_seconds
        self._clock = clock
        self._start_watcher = start_watcher
        self._poll = poll_seconds
        self._lock = threading.RLock()
        self._model: Any = None
        self._last_used = 0.0
        self._watcher: Optional[threading.Thread] = None
        self.loads = 0
        # Hybrid search encodes the same query text once for the dense leg and once
        # for the sparse leg, each a full forward pass that keeps half the result.
        # Remember the last few single-text encodes so the second is free. Held in
        # memory only, and dropped when the model is released.
        self._memo: "OrderedDict[tuple, Tuple[Any, List[Dict[str, float]]]]" = OrderedDict()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def encode(
        self, texts: List[str], batch_size: int = 32, max_length: int = 512
    ) -> Tuple[Any, List[Dict[str, float]]]:
        key = (tuple(texts), batch_size, max_length) if len(texts) == 1 else None
        with self._lock:
            if key is not None and key in self._memo:
                self._memo.move_to_end(key)
                self._last_used = self._clock()
                dense, sparse = self._memo[key]
                return dense.copy(), [dict(row) for row in sparse]
            if self._model is None:
                self._model = self._loader()
                self.loads += 1
                log.info("embedder loaded (load #%d)", self.loads)
                self._ensure_watcher()
            try:
                dense, sparse = self._model.encode(
                    texts, batch_size=batch_size, max_length=max_length
                )
                if key is not None:
                    self._memo[key] = (dense.copy(), [dict(row) for row in sparse])
                    while len(self._memo) > MEMO_SIZE:
                        self._memo.popitem(last=False)
                return dense, sparse
            except Exception:
                # A worker that died or timed out must not stay installed: drop it
                # so the next call starts a fresh one instead of failing forever.
                if getattr(self._model, "alive", True) is False:
                    dead, self._model = self._model, None
                    self._memo.clear()
                    dead.close()
                raise
            finally:
                self._last_used = self._clock()

    def release_if_idle(self) -> bool:
        """Drop the model if it has been unused for the idle window. True if dropped."""
        with self._lock:
            if self._model is None or self._idle <= 0:
                return False
            if self._clock() - self._last_used < self._idle:
                return False
            self.release()
            return True

    def release(self) -> None:
        with self._lock:
            model, self._model = self._model, None
            self._memo.clear()
        if model is None:
            return
        if getattr(model, "is_worker", False):
            model.close()  # a worker process: ending it returns all of its memory
        else:
            del model
            gc.collect()
            _release_accelerator_cache()  # imports torch, so never for a worker
        log.info("embedder released")

    def _ensure_watcher(self) -> None:
        if not self._start_watcher or self._idle <= 0:
            return
        if self._watcher is not None and self._watcher.is_alive():
            return
        self._watcher = threading.Thread(
            target=self._watch, name="mailrag-embedder-idle", daemon=True
        )
        self._watcher.start()

    def _watch(self) -> None:
        # Poll at a fraction of the window; exits once the model is gone, and the
        # next load starts a fresh watcher, so an idle process runs no thread.
        interval = self._poll or max(1.0, min(30.0, self._idle / 4))
        while True:
            time.sleep(interval)
            with self._lock:
                if self._model is None:
                    # Forget this thread under the lock, so a load that lands
                    # before it finishes dying starts a fresh watcher instead of
                    # trusting a thread that is about to exit.
                    self._watcher = None
                    return
            self.release_if_idle()


def _default_loader() -> Any:
    from src.mcp_shared.embed_worker import WorkerEmbedder, worker_enabled

    if worker_enabled():
        return WorkerEmbedder()
    from src.ingest.embedder import BgeM3Embedder

    return BgeM3Embedder()


_SHARED: Optional[SharedEmbedder] = None
_SHARED_LOCK = threading.Lock()


def get_shared_embedder() -> SharedEmbedder:
    """The process-wide embedder every MCP searcher shares."""
    global _SHARED
    with _SHARED_LOCK:
        if _SHARED is None:
            _SHARED = SharedEmbedder()
        return _SHARED
