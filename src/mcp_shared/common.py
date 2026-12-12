"""Pieces the forwarder and the daemon agree on: identity, paths, handshake.

Stdlib only. The forwarder imports this on every session start, so it must stay
cheap and must never pull in the MCP SDK, torch or the rest of ``src``.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

# Environment that changes what a server computes or where it sends mail. All of
# it goes into the daemon's identity, so sessions whose settings differ get
# different daemons and can never share one another's LLM endpoint, Qdrant,
# attachment store or corpus root.
ENV_PREFIXES = (
    "MAILRAG_",
    "RAG_",
    "QDRANT_",
    "HF_",
    "TRANSFORMERS_",
    "PYTORCH_",
    "TOKENIZERS_",
    "NVIDIA_",
    "OPENAI_",
)
ENV_EXACT = ("HOME",)
# Control switches that decide *whether* to share, not what the server does.
ENV_IGNORED = frozenset({"MAILRAG_MCP_SHARED", "MAILRAG_PYTHON"})

PROTOCOL_VERSION = 1
HANDSHAKE_MAX_BYTES = 4096
# macOS ``sun_path`` is 104 bytes including the NUL; stay clear of it.
SOCKET_PATH_LIMIT = 100


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def run_dir() -> Path:
    """Directory holding the socket, locks and log (``~/.mailrag/run`` by default)."""
    override = os.environ.get("MAILRAG_RUN_DIR")
    return Path(override).expanduser() if override else Path.home() / ".mailrag" / "run"


def ensure_run_dir(path: Optional[Path] = None) -> Path:
    """Create the run directory owner-only (0700) and refuse one that is not ours."""
    path = path or run_dir()
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.stat()
    if info.st_uid != os.getuid():
        raise PermissionError("run directory is owned by another user")
    if stat.S_IMODE(info.st_mode) & 0o077:
        path.chmod(0o700)
    return path


def _stamp_files(root: Path) -> Iterable[Path]:
    yield from sorted((root / "src").rglob("*.py"))
    lock = root / "poetry.lock"
    if lock.exists():
        yield lock


def code_stamp(root: Optional[Path] = None) -> str:
    """Hash of path, size and mtime of every source file: a new build is a new daemon."""
    root = root or repo_root()
    digest = hashlib.sha256()
    for path in _stamp_files(root):
        try:
            info = path.stat()
        except OSError:
            continue
        digest.update(f"{path.relative_to(root)}:{info.st_size}:{info.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def relevant_env(env: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    source: Mapping[str, str] = os.environ if env is None else env
    picked = {
        k: v
        for k, v in sorted(source.items())
        if k not in ENV_IGNORED and (k.startswith(ENV_PREFIXES) or k in ENV_EXACT)
    }
    # A setting can point at another variable (``RAG_LLM_API_KEY=env:NAME``), and
    # the target decides where mail goes just as much, so it counts too.
    for value in list(picked.values()):
        if value.startswith("env:") and value[4:] in source:
            picked[f"->{value[4:]}"] = source[value[4:]]
    return picked


def dotenv_path(root: Optional[Path] = None) -> Path:
    """The one ``.env`` the daemon loads and the fingerprint hashes (never a parent's)."""
    return (root or repo_root()) / ".env"


def dotenv_hash(root: Optional[Path] = None) -> str:
    """Hash of the project ``.env`` bytes. The daemon loads that file itself."""
    path = dotenv_path(root)
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""


def fingerprint(
    root: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
    python: Optional[str] = None,
) -> str:
    """Twelve hex chars naming the daemon this process may share.

    Covers the checkout, the interpreter, the code, ``.env`` and the settings in
    :data:`ENV_PREFIXES`. Whatever is in here is, by construction, identical for
    every session attached to one daemon, so the server needs no per-request
    plumbing for it.
    """
    root = root or repo_root()
    payload = json.dumps(
        {
            "root": str(root),
            "python": python or sys.executable,
            "code": code_stamp(root),
            "dotenv": dotenv_hash(root),
            "env": relevant_env(env),
            "protocol": PROTOCOL_VERSION,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


class Paths:
    """Socket, lock and log locations for one fingerprint."""

    def __init__(self, fp: str, base: Optional[Path] = None):
        base = base or run_dir()
        self.base = base
        self.socket = base / f"mcp-{fp}.sock"
        self.spawn_lock = base / f"mcp-{fp}.spawn.lock"
        self.daemon_lock = base / f"mcp-{fp}.daemon.lock"
        self.log = base / f"mcp-{fp}.log"

    def check_socket_length(self) -> None:
        if len(str(self.socket)) > SOCKET_PATH_LIMIT:
            raise OSError(f"socket path too long for a Unix socket ({len(str(self.socket))} bytes)")


def encode_handshake(collection: Optional[str]) -> bytes:
    return (json.dumps({"v": PROTOCOL_VERSION, "collection": collection or None}) + "\n").encode()


def decode_handshake(line: bytes) -> Optional[str]:
    """The session's default collection. Raises ``ValueError`` on anything malformed."""
    try:
        data: Any = json.loads(line.decode())
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("handshake is not JSON") from exc
    if not isinstance(data, dict) or data.get("v") != PROTOCOL_VERSION:
        raise ValueError("unsupported handshake version")
    collection = data.get("collection")
    if collection is not None and (not isinstance(collection, str) or len(collection) > 256):
        raise ValueError("handshake collection must be a short string")
    return collection or None


ACK = b'{"ok": true}\n'


def nack(reason: str) -> bytes:
    return (json.dumps({"ok": False, "error": reason}) + "\n").encode()


def is_ack(line: bytes) -> bool:
    try:
        return json.loads(line.decode()).get("ok") is True
    except Exception:
        return False
