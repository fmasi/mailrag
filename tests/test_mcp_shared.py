"""The shared MCP daemon and its forwarder (no models, no network, temp sockets)."""

import json
import os
import shutil
import socket
import stat
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import anyio

from src.mcp_server import server as mcp_server
from src.mcp_shared import common, daemon, forwarder


def _short_dir() -> Path:
    # AF_UNIX paths are capped near 104 bytes; the default tmp dir is longer.
    return Path(tempfile.mkdtemp(prefix="mrag", dir="/tmp"))


class TestFingerprint(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)
        (self.root / "src").mkdir()
        (self.root / "src" / "a.py").write_text("x = 1\n")

    def fp(self, env=None):
        return common.fingerprint(self.root, env=env or {}, python="/py")

    def test_stable_for_identical_inputs(self):
        self.assertEqual(self.fp(), self.fp())

    def test_changes_with_code(self):
        before = self.fp()
        (self.root / "src" / "a.py").write_text("x = 22\n")
        self.assertNotEqual(before, self.fp())

    def test_changes_with_dotenv(self):
        before = self.fp()
        (self.root / ".env").write_text("RAG_LLM_API_BASE=http://elsewhere\n")
        self.assertNotEqual(before, self.fp())

    def test_changes_with_settings_that_decide_where_mail_goes(self):
        base = self.fp({"RAG_LLM_API_BASE": "http://a"})
        self.assertNotEqual(base, self.fp({"RAG_LLM_API_BASE": "http://b"}))
        self.assertNotEqual(base, self.fp({"MAILRAG_QDRANT_URL": "http://q"}))

    def test_ignores_unrelated_env_and_the_sharing_switch(self):
        base = self.fp()
        self.assertEqual(base, self.fp({"PS1": "x", "MAILRAG_MCP_SHARED": "1"}))

    def test_a_different_interpreter_is_a_different_daemon(self):
        other = common.fingerprint(self.root, env={}, python="/other-py")
        self.assertNotEqual(self.fp(), other)


class TestRunDir(unittest.TestCase):
    def test_created_owner_only_and_tightened_when_loose(self):
        base = _short_dir()
        self.addCleanup(shutil.rmtree, base, True)
        target = base / "run"
        common.ensure_run_dir(target)
        self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o700)
        target.chmod(0o755)
        common.ensure_run_dir(target)
        self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o700)

    def test_overlong_socket_path_is_refused(self):
        paths = common.Paths("abc", Path("/tmp") / ("x" * 120))
        with self.assertRaises(OSError):
            paths.check_socket_length()


class TestHandshake(unittest.TestCase):
    def test_roundtrip(self):
        self.assertEqual(common.decode_handshake(common.encode_handshake("work")), "work")
        self.assertIsNone(common.decode_handshake(common.encode_handshake(None)))

    def test_rejects_garbage_wrong_version_and_bad_collection(self):
        for line in (b"nope\n", b'{"v": 99}\n', b'{"v": 1, "collection": 5}\n', b"[]\n"):
            with self.assertRaises(ValueError):
                common.decode_handshake(line)
        with self.assertRaises(ValueError):
            common.decode_handshake(json.dumps({"v": 1, "collection": "x" * 300}).encode())


class _DaemonHarness:
    """Run the real daemon loop in a thread, on a temp socket."""

    def __init__(self, idle=30.0, build=None):
        self.dir = _short_dir()
        self.paths = common.Paths("t", self.dir)
        self.idle = idle
        self.build = build or mcp_server.build_server
        self.done = threading.Event()
        self.error = None

    def start(self):
        def run():
            try:
                anyio.run(daemon.run_daemon, self.paths, self.idle, self.build)
            except BaseException as exc:  # pragma: no cover - surfaced by the test
                self.error = exc
            finally:
                self.done.set()

        threading.Thread(target=run, daemon=True).start()
        deadline = time.monotonic() + 5
        while not self.paths.socket.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert self.paths.socket.exists(), "test daemon did not bind"
        return self

    def stop(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def connect(self, collection=None):
        sock = socket.socket(socket.AF_UNIX)
        sock.settimeout(5)
        sock.connect(str(self.paths.socket))
        forwarder.handshake(sock, collection)
        sock.settimeout(5)  # handshake() clears it; a stalled daemon must fail, not hang
        return _Session(sock)


class _Session:
    def __init__(self, sock):
        self.sock = sock
        self.buf = b""
        self.next_id = 0

    def send(self, obj):
        self.sock.sendall((json.dumps(obj) + "\n").encode())

    def read(self):
        while b"\n" not in self.buf:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise EOFError
            self.buf += chunk
        line, _, self.buf = self.buf.partition(b"\n")
        return json.loads(line)

    def call(self, method, params=None):
        self.next_id += 1
        self.send({"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params or {}})
        while True:
            msg = self.read()
            if msg.get("id") == self.next_id:
                return msg

    def initialize(self):
        out = self.call(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"},
            },
        )
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return out


class _FakeSearcher:
    def search_threads(self, query):
        return []


class TestDaemon(unittest.TestCase):
    def setUp(self):
        self.h = _DaemonHarness().start()
        self.addCleanup(self.h.stop)
        env = mock.patch.dict("os.environ", {})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("MAILRAG_COLLECTION", None)
        for target, new in (("src.mcp_server.usage.record", mock.Mock()),):
            p = mock.patch(target, new)
            p.start()
            self.addCleanup(p.stop)

    def test_socket_is_owner_only(self):
        self.assertEqual(stat.S_IMODE(self.h.paths.socket.stat().st_mode), 0o600)

    def test_serves_mcp_over_the_socket(self):
        s = self.h.connect()
        init = s.initialize()
        self.assertIn("result", init)
        tools = s.call("tools/list")["result"]["tools"]
        self.assertIn("search_email", {t["name"] for t in tools})

    def test_sessions_keep_their_own_default_collection(self):
        seen = []

        def fake_get_searcher(collection=None, **_kw):
            seen.append(mcp_server.resolve_collection(collection))
            return _FakeSearcher()

        a, b = self.h.connect("work-col"), self.h.connect("personal-col")
        a.initialize()
        b.initialize()
        with (
            mock.patch("src.mcp_server.server.get_searcher", side_effect=fake_get_searcher),
            mock.patch("src.mcp_server.server._attachment_store") as store,
        ):
            store.return_value.__enter__.return_value = None
            for sess in (a, b, a):
                sess.call("tools/call", {"name": "search_email", "arguments": {"query": "q"}})
        self.assertEqual(seen, ["work-col", "personal-col", "work-col"])

    def test_defaults_stay_separate_while_calls_overlap(self):
        """The safety claim of the shared server: two sessions mid-call at the same time."""
        a_inside, release_a = threading.Event(), threading.Event()
        seen = {}

        def fake_get_searcher(collection=None, **_kw):
            who = mcp_server.resolve_collection(collection)
            if who == "work-col":
                a_inside.set()
                self.assertTrue(release_a.wait(5))
                seen["a_after_wait"] = mcp_server.resolve_collection(None)
            else:
                seen["b"] = who
            return _FakeSearcher()

        a, b = self.h.connect("work-col"), self.h.connect("personal-col")
        a.initialize()
        b.initialize()
        with (
            mock.patch("src.mcp_server.server.get_searcher", side_effect=fake_get_searcher),
            mock.patch("src.mcp_server.server._attachment_store") as store,
        ):
            store.return_value.__enter__.return_value = None
            call_a = threading.Thread(
                target=lambda: a.call(
                    "tools/call", {"name": "search_email", "arguments": {"query": "q"}}
                )
            )
            call_a.start()
            self.assertTrue(a_inside.wait(5))
            b.call("tools/call", {"name": "search_email", "arguments": {"query": "q"}})  # during A
            release_a.set()
            call_a.join(5)
        self.assertEqual(seen, {"b": "personal-col", "a_after_wait": "work-col"})

    def test_a_peer_that_never_sends_a_handshake_does_not_keep_the_daemon_alive(self):
        with mock.patch.object(daemon, "HANDSHAKE_TIMEOUT_SECONDS", 0.3):
            h = _DaemonHarness(idle=0.4).start()
            self.addCleanup(h.stop)
            silent = socket.socket(socket.AF_UNIX)
            silent.connect(str(h.paths.socket))
            self.addCleanup(silent.close)
            self.assertTrue(h.done.wait(5), "a silent connection kept the daemon alive")

    def test_a_bad_handshake_is_refused_and_does_not_kill_the_daemon(self):
        sock = socket.socket(socket.AF_UNIX)
        sock.settimeout(5)
        sock.connect(str(self.h.paths.socket))
        sock.sendall(b"not json\n")
        self.assertIn(b'"ok": false', sock.recv(4096))
        sock.close()
        self.assertIn("result", self.h.connect().initialize())

    def test_one_session_dropping_does_not_end_the_others(self):
        a, b = self.h.connect(), self.h.connect()
        a.initialize()
        b.initialize()
        a.sock.close()
        time.sleep(0.1)
        self.assertIn("result", b.call("tools/list"))


class TestDaemonLifecycle(unittest.TestCase):
    def test_exits_after_idle_and_removes_its_socket(self):
        h = _DaemonHarness(idle=0.3).start()
        self.addCleanup(h.stop)
        self.assertTrue(h.done.wait(5), "daemon did not exit when idle")
        self.assertIsNone(h.error)
        self.assertFalse(h.paths.socket.exists())

    def test_a_connection_keeps_it_alive(self):
        h = _DaemonHarness(idle=0.4).start()
        self.addCleanup(h.stop)
        s = h.connect()
        time.sleep(1.0)
        self.assertFalse(h.done.is_set())
        s.initialize()
        s.sock.close()
        self.assertTrue(h.done.wait(5))

    def test_second_daemon_cannot_take_the_lock(self):
        base = _short_dir()
        self.addCleanup(shutil.rmtree, base, True)
        lock = base / "d.lock"
        first = daemon.acquire_daemon_lock(lock)
        self.assertIsNotNone(first)
        self.assertIsNone(daemon.acquire_daemon_lock(lock))
        os.close(first)
        again = daemon.acquire_daemon_lock(lock)
        self.assertIsNotNone(again)
        os.close(again)

    def test_idle_setting(self):
        self.assertEqual(daemon.resolve_idle_seconds(""), daemon.DEFAULT_IDLE_SECONDS)
        self.assertEqual(daemon.resolve_idle_seconds("12"), 12.0)
        self.assertEqual(daemon.resolve_idle_seconds("0"), daemon.DEFAULT_IDLE_SECONDS)
        self.assertEqual(daemon.resolve_idle_seconds("x"), daemon.DEFAULT_IDLE_SECONDS)


class TestConnectOrSpawn(unittest.TestCase):
    def setUp(self):
        self.dir = _short_dir()
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.paths = common.Paths("t", self.dir)
        self.harnesses = []

    def spawner(self, calls):
        def spawn(_fp, paths):
            calls.append(1)
            h = _DaemonHarness()
            h.dir, h.paths = paths.base, paths
            self.harnesses.append(h)
            h.start()

        return spawn

    def test_spawns_once_when_there_is_no_daemon_and_then_reuses_it(self):
        calls = []
        spawn = self.spawner(calls)
        forwarder.connect_or_spawn("t", self.paths, spawn).close()
        forwarder.connect_or_spawn("t", self.paths, spawn).close()
        self.assertEqual(len(calls), 1)

    def test_racing_forwarders_start_exactly_one_daemon(self):
        calls, socks = [], []
        spawn = self.spawner(calls)

        def go():
            socks.append(forwarder.connect_or_spawn("t", self.paths, spawn))

        threads = [threading.Thread(target=go) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(socks), 6)
        for s in socks:
            s.close()

    def test_a_stale_socket_with_no_daemon_is_replaced(self):
        stale = socket.socket(socket.AF_UNIX)
        stale.bind(str(self.paths.socket))
        stale.close()  # file stays, nobody listens, nobody holds the daemon lock
        calls = []
        forwarder.connect_or_spawn("t", self.paths, self.spawner(calls)).close()
        self.assertEqual(len(calls), 1)

    def test_a_live_lock_holder_keeps_its_socket(self):
        held = daemon.acquire_daemon_lock(self.paths.daemon_lock)
        self.addCleanup(os.close, held)
        stale_looking = socket.socket(socket.AF_UNIX)
        stale_looking.bind(str(self.paths.socket))
        stale_looking.close()
        with self.assertRaises(forwarder.Unavailable):
            forwarder.connect_or_spawn("t", self.paths, lambda *_: None, wait_seconds=0.3)
        self.assertTrue(
            self.paths.socket.exists(), "a socket whose daemon holds the lock was removed"
        )

    def test_a_daemon_that_exits_before_binding_fails_fast(self):
        proc = mock.Mock()
        proc.poll.return_value = 3
        proc.returncode = 3
        started = time.monotonic()
        with self.assertRaises(forwarder.Unavailable):
            forwarder.connect_or_spawn("t", self.paths, lambda *_: proc, wait_seconds=30)
        self.assertLess(time.monotonic() - started, 3)

    def test_gives_up_when_the_daemon_never_appears(self):
        with self.assertRaises(forwarder.Unavailable):
            forwarder.connect_or_spawn("t", self.paths, lambda *_: None, wait_seconds=0.3)

    def test_refusing_handshake_raises_unavailable(self):
        a, b = socket.socketpair()
        b.sendall(b'{"ok": false, "error": "no"}\n')
        with self.assertRaises(forwarder.Unavailable):
            forwarder.handshake(a, None, wait=2)

    def test_closing_before_ack_raises_unavailable(self):
        a, b = socket.socketpair()
        b.close()
        with self.assertRaises(forwarder.Unavailable):
            forwarder.handshake(a, None, wait=2)


class TestPump(unittest.TestCase):
    def _run(self, server_side):
        a, b = socket.socketpair()
        in_r, in_w = os.pipe()
        out_r, out_w = os.pipe()
        t = threading.Thread(target=server_side, args=(b,), daemon=True)
        t.start()
        return a, in_r, in_w, out_r, out_w

    def test_copies_both_ways_and_exits_zero_when_the_client_closes(self):
        def echo(sock):
            while data := sock.recv(4096):
                sock.sendall(data.upper())
            sock.close()

        a, in_r, in_w, out_r, out_w = self._run(echo)
        os.write(in_w, b"hello\n")
        os.close(in_w)
        status = forwarder.pump(a, in_r, out_w)
        os.close(out_w)
        self.assertEqual(status, 0)
        self.assertEqual(os.read(out_r, 100), b"HELLO\n")

    def test_exits_nonzero_when_the_daemon_dies_first(self):
        def die(sock):
            sock.close()

        a, in_r, in_w, out_r, out_w = self._run(die)
        status = forwarder.pump(a, in_r, out_w)
        self.assertEqual(status, 1)
        os.close(in_w)


class TestArgsAndFallback(unittest.TestCase):
    def test_parse_args(self):
        self.assertEqual(
            forwarder.parse_args(["--collection", "w", "--qdrant-url", "http://q"]),
            ("w", "http://q"),
        )
        self.assertEqual(forwarder.parse_args(["--collection=w"]), ("w", None))
        self.assertEqual(forwarder.parse_args([]), (None, None))

    def test_main_falls_back_when_the_daemon_is_unavailable(self):
        with (
            mock.patch.object(
                forwarder, "connect_or_spawn", side_effect=forwarder.Unavailable("x")
            ),
            mock.patch.object(forwarder, "ensure_run_dir", return_value=Path("/tmp")),
            mock.patch.object(forwarder, "fallback") as fb,
        ):
            forwarder.main(["--collection", "w"])
        fb.assert_called_once_with(["--collection", "w"])

    def test_the_forwarder_imports_nothing_heavy(self):
        import subprocess
        import sys

        code = (
            "import sys; import src.mcp_shared.forwarder; "
            "bad = [m for m in ('mcp', 'torch', 'llama_index', 'FlagEmbedding', 'anyio') if m in sys.modules]; "
            "print(bad)"
        )
        out = subprocess.run(  # noqa: S603 - fixed argv
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        self.assertEqual(out.stdout.strip(), "[]")


class TestFingerprintFollowsEnvReferences(unittest.TestCase):
    def test_the_target_of_an_env_reference_counts(self):
        a = common.relevant_env({"RAG_LLM_API_KEY": "env:MY_KEY", "MY_KEY": "one"})
        b = common.relevant_env({"RAG_LLM_API_KEY": "env:MY_KEY", "MY_KEY": "two"})
        self.assertNotEqual(a, b)


class TestDaemonLogging(unittest.TestCase):
    def test_main_does_not_configure_the_root_logger(self):
        import logging

        base = _short_dir()
        self.addCleanup(shutil.rmtree, base, True)
        root_handlers = list(logging.getLogger().handlers)
        with (
            mock.patch.object(daemon, "acquire_with_retry", return_value=None),
            mock.patch.dict("os.environ", {}),
        ):
            daemon.main(["fp", str(base)])
        self.assertEqual(logging.getLogger().handlers, root_handlers)
        self.assertFalse(daemon.log.propagate)
        self.addCleanup(setattr, daemon.log, "propagate", True)
        self.addCleanup(daemon.log.handlers.clear)


class TestDaemonEnvironment(unittest.TestCase):
    def test_path_and_tmpdir_are_fixed_by_the_daemon_not_the_spawning_session(self):
        base = _short_dir()
        self.addCleanup(shutil.rmtree, base, True)
        with mock.patch.dict("os.environ", {"PATH": "/odd/bin", "TMPDIR": "/gone"}):
            daemon._prepare_environment(base)
            self.assertIn("/opt/homebrew/bin", os.environ["PATH"].split(os.pathsep))
            self.assertIn("/odd/bin", os.environ["PATH"].split(os.pathsep))
            self.assertEqual(os.environ["TMPDIR"], str(base / "tmp"))
            self.assertEqual(stat.S_IMODE((base / "tmp").stat().st_mode), 0o700)


class TestEnvironmentIsInTheFingerprint(unittest.TestCase):
    """Every setting the server reads from the environment must decide which daemon a
    session shares, or two sessions with different settings would silently share one.
    Catches a new ``os.environ`` / ``os.getenv`` read with a literal name."""

    # PERPLEXITY_API_KEY: src/config, prospecting tooling. PATH and TMPDIR: the daemon
    # sets both itself (daemon._prepare_environment), so the spawning session's never count.
    NOT_ON_THE_MCP_PATH = {"PERPLEXITY_API_KEY", "PATH", "TMPDIR"}

    def test_every_literal_env_read_in_src_is_covered(self):
        import re

        pattern = re.compile(
            r"""(?:os\.environ\.get|os\.getenv|environ\.get|os\.environ\[)\(?\s*["']([A-Za-z0-9_]+)["']"""
        )
        # src/config/settings.py reads through helpers that take the name as an argument,
        # so match their call sites too.
        helper = re.compile(r"""\b_env_(?:str|int|float|bool|bound)\(\s*["']([A-Za-z0-9_]+)["']""")
        uncovered = {}
        seen = 0
        for path in sorted((common.repo_root() / "src").rglob("*.py")):
            text = path.read_text()
            for name in pattern.findall(text) + helper.findall(text):
                seen += 1
                covered = name.startswith(common.ENV_PREFIXES) or name in common.ENV_EXACT
                if not covered and name not in self.NOT_ON_THE_MCP_PATH:
                    uncovered.setdefault(name, set()).add(str(path.relative_to(common.repo_root())))
        self.assertGreater(seen, 20, "the scan found almost nothing: the patterns are stale")
        self.assertEqual(
            uncovered,
            {},
            "add the prefix to src/mcp_shared/common.py ENV_PREFIXES, or list the name here with why",
        )


if __name__ == "__main__":
    unittest.main()
