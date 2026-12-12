"""``mailrag mcp`` as a thin forwarder to the shared daemon.

Stdlib only, so a session start costs milliseconds and ~10 MB instead of loading
the server. It computes the daemon's fingerprint, connects to its socket (spawning
the daemon first if there is none), sends a one-line handshake with the session's
default collection, and then copies bytes between stdio and the socket without
parsing them.

Any trouble before the daemon acknowledges the handshake falls back to today's
in-process server (``python -m src.cli mcp ...``), because until the ack nothing
has been read from stdin. ``MAILRAG_MCP_SHARED=0`` (or unset) never gets here.
"""

from __future__ import annotations

import errno
import fcntl
import os
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Callable, List, Optional

from src.mcp_shared.common import (
    Paths,
    encode_handshake,
    ensure_run_dir,
    fingerprint,
    is_ack,
    repo_root,
)

SPAWN_WAIT_SECONDS = 15.0
ACK_WAIT_SECONDS = 10.0


class Unavailable(Exception):
    """The shared daemon cannot be reached; the caller should fall back."""


def parse_args(argv: List[str]) -> tuple:
    """``--collection`` and ``--qdrant-url`` from the arguments after ``mcp``."""
    collection = qdrant_url = None
    it = iter(argv)
    for arg in it:
        if arg == "--collection":
            collection = next(it, None)
        elif arg.startswith("--collection="):
            collection = arg.split("=", 1)[1]
        elif arg == "--qdrant-url":
            qdrant_url = next(it, None)
        elif arg.startswith("--qdrant-url="):
            qdrant_url = arg.split("=", 1)[1]
    return collection, qdrant_url


def _try_connect(path: str) -> Optional[socket.socket]:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.connect(path)
        return sock
    except OSError as exc:
        sock.close()
        if exc.errno in (errno.ENOENT, errno.ECONNREFUSED, errno.ENOTSOCK):
            return None
        raise


def spawn_daemon(fp: str, paths: Paths) -> "subprocess.Popen[bytes]":
    """Start the daemon detached from this process and its terminal."""
    log = open(paths.log, "ab")
    os.chmod(paths.log, 0o600)
    proc = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
        [sys.executable, "-m", "src.mcp_shared.daemon", fp, str(paths.base)],
        cwd=str(repo_root()),
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=log,
        start_new_session=True,
        close_fds=True,
    )
    log.close()
    # Reap it when it exits, so a daemon that idles out is not a zombie of this
    # session for the session's whole life.
    threading.Thread(target=proc.wait, name="mcp-daemon-reaper", daemon=True).start()
    return proc


def _daemon_lock_free(paths: Paths) -> bool:
    fd = os.open(paths.daemon_lock, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False
    finally:
        os.close(fd)  # closing releases the probe lock


def connect_or_spawn(
    fp: str,
    paths: Paths,
    spawn: Callable[[str, Paths], Any] = spawn_daemon,
    wait_seconds: float = SPAWN_WAIT_SECONDS,
) -> socket.socket:
    """Connect to the daemon for ``fp``, starting it first when nobody holds it.

    Two sessions starting together serialise on ``spawn.lock`` so exactly one
    daemon is started. A socket file with no daemon lock holder is stale (a
    crash) and is removed before spawning.
    """
    paths.check_socket_length()
    sock = _try_connect(str(paths.socket))
    if sock:
        return sock
    lock_fd = os.open(paths.spawn_lock, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        sock = _try_connect(str(paths.socket))  # another forwarder may have won
        if sock:
            return sock
        if paths.socket.exists() and _daemon_lock_free(paths):
            paths.socket.unlink(missing_ok=True)
        proc = spawn(fp, paths)
        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            sock = _try_connect(str(paths.socket))
            if sock:
                return sock
            if proc is not None and proc.poll() is not None:
                # It exited without ever binding: do not make the session wait out
                # the clock for a socket that will not appear.
                sock = _try_connect(str(paths.socket))
                if sock:
                    return sock
                raise Unavailable(f"daemon exited with status {proc.returncode} before binding")
            time.sleep(0.1)
        raise Unavailable("daemon did not come up in time")
    finally:
        os.close(lock_fd)  # releases the flock


def handshake(
    sock: socket.socket, collection: Optional[str], wait: float = ACK_WAIT_SECONDS
) -> None:
    sock.settimeout(wait)
    buf = b""
    try:
        sock.sendall(encode_handshake(collection))
        while b"\n" not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                raise Unavailable("daemon closed the connection before acknowledging")
            buf += chunk
    except OSError as exc:
        raise Unavailable(f"handshake failed ({type(exc).__name__})") from exc
    line, _, rest = buf.partition(b"\n")
    if not is_ack(line + b"\n"):
        raise Unavailable("daemon refused the handshake")
    sock.settimeout(None)
    if rest:  # cannot happen before the client speaks, but never drop bytes
        os.write(1, rest)


def pump(sock: socket.socket, in_fd: int = 0, out_fd: int = 1) -> int:
    """Copy stdin to the socket and the socket to stdout. Returns the exit status."""
    client_done = threading.Event()

    def upstream() -> None:
        try:
            while True:
                data = os.read(in_fd, 65536)
                if not data:
                    break
                sock.sendall(data)
        except OSError:
            pass
        finally:
            client_done.set()
            try:
                sock.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    threading.Thread(target=upstream, name="mcp-upstream", daemon=True).start()
    try:
        while True:
            data = sock.recv(65536)
            if not data:
                break
            view = memoryview(data)
            while view:
                view = view[os.write(out_fd, view) :]
    except OSError:
        pass
    if client_done.is_set():
        return 0  # the client ended the session first
    print("mailrag: the shared MCP daemon closed the connection", file=sys.stderr)
    return 1


def fallback(argv: List[str]) -> None:
    """Run today's in-process stdio server instead. Does not return."""
    # Same interpreter, fixed module, and the arguments this process was started with.
    os.execv(sys.executable, [sys.executable, "-m", "src.cli", "mcp", *argv])  # noqa: S606


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    collection, qdrant_url = parse_args(argv)
    if qdrant_url:
        os.environ["MAILRAG_QDRANT_URL"] = qdrant_url  # part of the fingerprint
    try:
        fp = fingerprint()
        paths = Paths(fp, ensure_run_dir())
        sock = connect_or_spawn(fp, paths)
        handshake(sock, collection)
    except Exception as exc:  # fall back on anything: a working server beats a clever one
        print(
            f"mailrag: shared MCP unavailable ({type(exc).__name__}), serving in-process",
            file=sys.stderr,
        )
        fallback(argv)
        return 1  # pragma: no cover - execv does not return
    return pump(sock)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
