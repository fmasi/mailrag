"""The bge-m3 model in a child process, so idle release returns *all* its memory.

Dropping the model inside the server frees the weights (~1.1 GB) but not the
imported torch, transformers and Metal state (~0.6 GB), because Python cannot
unload them. Holding the model in a child process and ending that process when
the embedder goes idle returns everything, and keeps torch out of the server
process altogether.

Protocol: one JSON object per line over the child's stdin/stdout. The child
prints ``{"ready": true}`` once the model is loaded, then answers each
``{"texts": [...], "batch_size": n, "max_length": n}`` with
``{"dense": [[...]], "sparse": [{...}]}`` or ``{"error": "<type>"}``. Only query
text goes in and only vectors come out. Errors carry the exception type, never
its message, since a message can quote the input.

Opt-in with ``MAILRAG_MCP_EMBED_WORKER=1``.
"""

from __future__ import annotations

import json
import os
import selectors
import subprocess
import sys
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

READY_TIMEOUT_SECONDS = 600.0  # a cold model load
REQUEST_TIMEOUT_SECONDS = 180.0


class WorkerError(RuntimeError):
    """The embedding worker failed or went away. The next call starts a new one."""


def serve(model_factory: Callable[[], Any], stdin: Any = None, stdout: Any = None) -> int:
    """Worker side: load the model, then answer requests until stdin closes."""
    stdin = stdin or sys.stdin
    # Keep the real stdout for the protocol and point fd 1 at stderr, so a library
    # that prints while loading or encoding cannot corrupt a reply.
    if stdout is None:
        proto = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
        os.dup2(2, 1)
    else:
        proto = stdout

    def reply(obj: Dict[str, Any]) -> None:
        proto.write(json.dumps(obj) + "\n")
        proto.flush()

    model = model_factory()
    reply({"ready": True})
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            dense, sparse = model.encode(
                list(req["texts"]),
                batch_size=int(req.get("batch_size", 32)),
                max_length=int(req.get("max_length", 512)),
            )
            reply(
                {
                    "dense": np.asarray(dense, dtype="float32").tolist(),
                    "sparse": [{str(k): float(v) for k, v in row.items()} for row in sparse],
                }
            )
        except Exception as exc:
            reply({"error": type(exc).__name__})
    return 0


def _default_model() -> Any:
    from src.ingest.embedder import BgeM3Embedder

    return BgeM3Embedder()


def main() -> int:  # pragma: no cover - exercised through the proxy in tests
    return serve(_default_model)


class WorkerEmbedder:
    """Same ``encode`` as ``BgeM3Embedder``, answered by a child process."""

    name: str = "BAAI/bge-m3"
    dim: int = 1024
    produces_sparse: bool = True
    is_worker = True  # the pool ends it with close() and skips the in-process torch cleanup

    def __init__(
        self,
        command: Optional[List[str]] = None,
        ready_timeout: float = READY_TIMEOUT_SECONDS,
        request_timeout: float = REQUEST_TIMEOUT_SECONDS,
        cwd: Optional[str] = None,
    ):
        self._request_timeout = request_timeout
        self._lock = threading.Lock()
        cmd = command or [sys.executable, "-m", "src.mcp_shared.embed_worker"]
        self._proc: Optional[subprocess.Popen] = subprocess.Popen(  # noqa: S603 - fixed argv
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,  # the server's stderr, where load progress belongs
            cwd=cwd or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            text=True,
            encoding="utf-8",
            bufsize=1,
            start_new_session=True,
        )
        try:
            first = self._read_line(ready_timeout)
            if not json.loads(first).get("ready"):
                raise WorkerError("embedding worker did not report ready")
        except BaseException:
            self.close()
            raise

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _read_line(self, timeout: float) -> str:
        # The timeout covers the wait for the first byte of a reply, which is where a
        # stuck worker shows up. It relies on one reply line per request and nothing
        # unsolicited after "ready", so no second line sits buffered where select()
        # cannot see it.
        proc = self._proc
        if proc is None or proc.stdout is None:
            raise WorkerError("embedding worker is not running")
        sel = selectors.DefaultSelector()
        sel.register(proc.stdout, selectors.EVENT_READ)
        try:
            if not sel.select(timeout):
                raise WorkerError("embedding worker timed out")
        finally:
            sel.close()
        line = proc.stdout.readline()
        if not line:
            raise WorkerError(f"embedding worker exited (status {proc.poll()})")
        return line

    def encode(
        self, texts: List[str], batch_size: int = 32, max_length: int = 512
    ) -> Tuple[np.ndarray, List[Dict[str, float]]]:
        with self._lock:
            proc = self._proc
            if proc is None or proc.stdin is None or proc.poll() is not None:
                raise WorkerError("embedding worker is not running")
            try:
                proc.stdin.write(
                    json.dumps(
                        {"texts": list(texts), "batch_size": batch_size, "max_length": max_length}
                    )
                    + "\n"
                )
                proc.stdin.flush()
                reply = json.loads(self._read_line(self._request_timeout))
            except WorkerError:
                self.close()  # a timed-out worker may still be computing: do not reuse it
                raise
            except BaseException as exc:
                # Anything else after the request went out (an interrupt included)
                # leaves a reply unread, so the next call would get this one's
                # vectors. Never reuse the worker.
                self.close()
                if isinstance(exc, (OSError, ValueError)):
                    raise WorkerError(f"embedding worker failed ({type(exc).__name__})") from exc
                raise
        if "error" in reply:
            raise WorkerError(f"embedding worker raised {reply['error']}")
        return np.asarray(reply["dense"], dtype="float32"), reply["sparse"]

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)
        try:
            if proc.stdout:
                proc.stdout.close()
        except OSError:
            pass


def worker_enabled() -> bool:
    return os.environ.get("MAILRAG_MCP_EMBED_WORKER", "").strip() == "1"


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
