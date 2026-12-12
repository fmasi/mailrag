"""The shared MCP server: one process, one Unix socket, one session per connection.

Started on demand by :mod:`src.mcp_shared.forwarder` (``python -m
src.mcp_shared.daemon <fingerprint>``). It holds ``daemon.lock`` for its whole
life, so a crash frees the lock by itself and no pid file can go stale. It exits
after ``MAILRAG_MCP_DAEMON_IDLE_S`` seconds (default 300) with no connection.

Each connection is one MCP session, framed exactly as stdio is (one JSON-RPC
message per line), after a one-line handshake that carries the session's default
collection. A fresh ``build_server`` per connection keeps that default private to
the session. Nothing mail-related is logged: names and counts only.
"""

from __future__ import annotations

import fcntl
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

import anyio

from src.mcp_shared.common import ACK, HANDSHAKE_MAX_BYTES, Paths, decode_handshake, nack

log = logging.getLogger("mailrag.mcp_daemon")

DEFAULT_IDLE_SECONDS = 300.0
HANDSHAKE_TIMEOUT_SECONDS = 10.0
LOCK_RETRY_SECONDS = 5.0
IDLE_ENV = "MAILRAG_MCP_DAEMON_IDLE_S"


def resolve_idle_seconds(raw: Optional[str] = None) -> float:
    raw = os.environ.get(IDLE_ENV) if raw is None else raw
    try:
        value = float(raw) if raw else DEFAULT_IDLE_SECONDS
    except ValueError:
        return DEFAULT_IDLE_SECONDS
    return value if value > 0 else DEFAULT_IDLE_SECONDS


def acquire_daemon_lock(path: Path) -> Optional[int]:
    """Take the daemon lock, or ``None`` when another daemon already holds it."""
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    os.ftruncate(fd, 0)
    os.write(fd, f"{os.getpid()}\n".encode())
    return fd


class _LineReader:
    """Async iterator of text lines over a byte stream, plus a handshake read."""

    def __init__(self, stream: Any):
        self._stream = stream
        self._buf = b""

    async def read_line(self, limit: int) -> Optional[bytes]:
        while b"\n" not in self._buf:
            if len(self._buf) > limit:
                raise ValueError("line too long")
            try:
                chunk = await self._stream.receive(65536)
            except (anyio.EndOfStream, anyio.ClosedResourceError, anyio.BrokenResourceError):
                chunk = b""
            if not chunk:
                rest, self._buf = self._buf, b""
                return rest or None
            self._buf += chunk
        line, _, self._buf = self._buf.partition(b"\n")
        return line + b"\n"

    def __aiter__(self) -> "_LineReader":
        return self

    async def __anext__(self) -> str:
        # MCP messages can be large (full threads), so no tight limit here; the
        # SDK validates the JSON. The handshake is the only bounded read.
        line = await self.read_line(limit=64 * 1024 * 1024)
        if line is None:
            raise StopAsyncIteration
        return line.decode("utf-8", errors="replace")


class _LineWriter:
    def __init__(self, stream: Any):
        self._stream = stream

    async def write(self, text: str) -> None:
        try:
            await self._stream.send(text.encode("utf-8"))
        except (anyio.ClosedResourceError, anyio.BrokenResourceError):
            pass  # the session went away mid-reply; its results are dropped

    async def flush(self) -> None:
        return None


async def serve_connection(
    stream: Any,
    build_server: Callable[[Optional[str]], Any],
    closing: Optional[Callable[[], bool]] = None,
) -> None:
    """Run one MCP session over ``stream`` after reading its handshake."""
    from mcp.server.stdio import stdio_server

    reader = _LineReader(stream)
    try:
        # A peer that connects and never speaks must not keep the daemon alive.
        with anyio.fail_after(HANDSHAKE_TIMEOUT_SECONDS):
            line = await reader.read_line(HANDSHAKE_MAX_BYTES)
        if line is None:
            return
        if closing is not None and closing():
            raise ValueError("daemon is shutting down")
        default_collection = decode_handshake(line)
    except TimeoutError:
        return
    except ValueError as exc:
        try:
            await stream.send(nack(str(exc)))
        except Exception:  # pragma: no cover - peer already gone
            pass
        return

    srv = build_server(default_collection)
    lowlevel = srv._lowlevel_server
    await stream.send(ACK)
    async with stdio_server(stdin=reader, stdout=_LineWriter(stream)) as (
        read_stream,
        write_stream,
    ):
        await lowlevel.run(read_stream, write_stream, lowlevel.create_initialization_options())


def _default_build_server(default_collection: Optional[str]) -> Any:
    from src.mcp_server.server import build_server

    return build_server(default_collection)


async def run_daemon(
    paths: Paths,
    idle_seconds: float,
    build_server: Callable[[Optional[str]], Any] = _default_build_server,
    ready: Optional[Callable[[], None]] = None,
) -> None:
    """Listen on the socket until idle for ``idle_seconds`` with no connection."""
    paths.check_socket_length()
    with _owner_only_umask():
        # Bind under a temp name, then move into place, so a client never sees a
        # socket that is not yet owner-only.
        tmp = paths.socket.with_suffix(".tmp")
        tmp.unlink(missing_ok=True)
        listener = await anyio.create_unix_listener(tmp)
    os.chmod(tmp, 0o600)
    os.replace(tmp, paths.socket)

    active = 0
    last_idle = anyio.current_time()
    stop = anyio.Event()

    async def handle(stream: Any) -> None:
        nonlocal active, last_idle
        active += 1
        try:
            async with stream:
                await serve_connection(stream, build_server, closing=stop.is_set)
        except Exception as exc:
            # Names and types only: an exception message can carry mail text.
            log.warning("session ended with an error: %s", type(exc).__name__)
        finally:
            active -= 1
            last_idle = anyio.current_time()

    async def watchdog() -> None:
        while True:
            await anyio.sleep(min(5.0, max(0.05, idle_seconds / 4)))
            if active == 0 and anyio.current_time() - last_idle >= idle_seconds:
                stop.set()  # from here new handshakes are refused, so none is acked then killed
                return

    try:
        async with anyio.create_task_group() as tg:
            tg.start_soon(watchdog)

            async def serve_listener() -> None:
                await listener.serve(handle)

            tg.start_soon(serve_listener)
            if ready:
                ready()
            await stop.wait()
            # Take the socket away first, so a forwarder arriving now spawns a
            # fresh daemon instead of connecting to one that is closing.
            paths.socket.unlink(missing_ok=True)
            tg.cancel_scope.cancel()
    finally:
        with anyio.CancelScope(shield=True):
            await listener.aclose()
        paths.socket.unlink(missing_ok=True)


class _owner_only_umask:
    def __enter__(self) -> None:
        self._old = os.umask(0o177)

    def __exit__(self, *exc: Any) -> None:
        os.umask(self._old)


def _prepare_environment(base: Path) -> None:
    """Give the daemon a stable environment of its own, whichever session spawned it.

    ``PATH`` and ``TMPDIR`` come from the spawning session and differ between
    sessions (a GUI-minimal PATH hides tesseract, a sandbox TMPDIR is cleaned up
    under the daemon), so neither can be part of the fingerprint without
    splitting the pool. Fix them here instead.
    """
    standard = ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"]
    have = os.environ.get("PATH", "").split(os.pathsep)
    os.environ["PATH"] = os.pathsep.join([p for p in standard if p not in have] + have)
    tmp = base / "tmp"
    tmp.mkdir(mode=0o700, exist_ok=True)
    os.environ["TMPDIR"] = str(tmp)


def acquire_with_retry(path: Path, seconds: float = LOCK_RETRY_SECONDS) -> Optional[int]:
    """The lock, waiting briefly: an older daemon may be closing and still holding it."""
    deadline = time.monotonic() + seconds
    while True:
        fd = acquire_daemon_lock(path)
        if fd is not None or time.monotonic() >= deadline:
            return fd
        time.sleep(0.1)


def main(argv: Optional[list] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print("usage: python -m src.mcp_shared.daemon <fingerprint> <run-dir>", file=sys.stderr)
        return 2
    from dotenv import load_dotenv

    from src.mcp_shared.common import dotenv_path, ensure_run_dir

    # The forwarder does not go through src.cli, which is what loads .env. Load the
    # same one file the fingerprint hashes, never a parent directory's.
    load_dotenv(dotenv_path())
    base = ensure_run_dir(Path(argv[1]))
    paths = Paths(argv[0], base)
    _prepare_environment(base)
    # Only this module's logger is configured. The root logger stays as it was, so
    # no other module's INFO output lands in the persistent daemon log.
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False
    lock = acquire_with_retry(paths.daemon_lock)
    if lock is None:
        return 0  # another daemon owns this fingerprint
    try:
        anyio.run(run_daemon, paths, resolve_idle_seconds())
    finally:
        os.close(lock)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
