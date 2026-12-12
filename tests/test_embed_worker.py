"""The bge-m3 worker process: protocol, failure handling, and release through the pool."""

import io
import json
import sys
import unittest
from unittest import mock

from src.mcp_server import embedder_pool
from src.mcp_server.embedder_pool import SharedEmbedder
from src.mcp_shared import embed_worker
from src.mcp_shared.embed_worker import WorkerEmbedder, WorkerError, serve

FAKE_WORKER = r"""
import os, sys
import numpy as np
from src.mcp_shared import embed_worker as w

class Model:
    def encode(self, texts, batch_size=32, max_length=512):
        print("library noise on stdout")  # must not corrupt the protocol
        if texts == ["boom"]:
            raise ValueError("SECRET MAIL TEXT")
        if texts == ["die"]:
            os._exit(3)
        if texts == ["hang"]:
            import time; time.sleep(60)
        return np.ones((len(texts), 1024), dtype="float32"), [{"7": 0.5} for _ in texts]

w.serve(Model)
"""
CMD = [sys.executable, "-c", FAKE_WORKER]


def _worker(**kw):
    w = WorkerEmbedder(command=CMD, ready_timeout=30, **kw)
    return w


class TestServeLoop(unittest.TestCase):
    def test_answers_requests_and_reports_errors_by_type_only(self):
        class Model:
            def encode(self, texts, batch_size=32, max_length=512):
                if texts == ["bad"]:
                    raise ValueError("MAIL BODY")
                return [[0.5] * 3], [{"1": 2.0}]

        stdin = io.StringIO(
            json.dumps({"texts": ["a"]}) + "\n\n" + json.dumps({"texts": ["bad"]}) + "\nnot json\n"
        )
        out = io.StringIO()
        self.assertEqual(serve(Model, stdin=stdin, stdout=out), 0)
        lines = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(lines[0], {"ready": True})
        self.assertEqual(lines[1], {"dense": [[0.5, 0.5, 0.5]], "sparse": [{"1": 2.0}]})
        self.assertEqual(lines[2], {"error": "ValueError"})
        self.assertEqual(lines[3], {"error": "JSONDecodeError"})
        self.assertNotIn("MAIL BODY", out.getvalue())


class TestWorkerEmbedder(unittest.TestCase):
    def test_roundtrip_through_a_real_child_process(self):
        w = _worker()
        self.addCleanup(w.close)
        dense, sparse = w.encode(["a", "b"])
        self.assertEqual(dense.shape, (2, 1024))
        self.assertEqual(str(dense.dtype), "float32")
        self.assertEqual(sparse, [{"7": 0.5}, {"7": 0.5}])
        self.assertTrue(w.alive)

    def test_a_model_error_surfaces_without_the_message_and_keeps_the_worker(self):
        w = _worker()
        self.addCleanup(w.close)
        with self.assertRaises(WorkerError) as ctx:
            w.encode(["boom"])
        self.assertNotIn("SECRET", str(ctx.exception))
        self.assertIn("ValueError", str(ctx.exception))
        self.assertTrue(w.alive)
        w.encode(["ok"])  # still usable

    def test_a_worker_that_dies_is_reported_and_marked_dead(self):
        w = _worker()
        self.addCleanup(w.close)
        with self.assertRaises(WorkerError):
            w.encode(["die"])
        self.assertFalse(w.alive)
        with self.assertRaises(WorkerError):
            w.encode(["again"])

    def test_an_interrupt_mid_request_never_leaves_a_reusable_worker(self):
        w = _worker()
        self.addCleanup(w.close)
        with mock.patch.object(w, "_read_line", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                w.encode(["a"])
        self.assertFalse(w.alive)

    def test_a_hung_worker_times_out_and_is_killed(self):
        w = _worker(request_timeout=0.5)
        with self.assertRaises(WorkerError):
            w.encode(["hang"])
        self.assertFalse(w.alive)

    def test_a_worker_that_never_becomes_ready_is_cleaned_up(self):
        procs = []
        real_popen = embed_worker.subprocess.Popen

        def spy(*a, **kw):
            procs.append(real_popen(*a, **kw))
            return procs[-1]

        with mock.patch.object(embed_worker.subprocess, "Popen", side_effect=spy):
            with self.assertRaises(WorkerError):
                WorkerEmbedder(
                    command=[sys.executable, "-c", "import time; time.sleep(60)"], ready_timeout=0.5
                )
        self.assertIsNotNone(procs[0].poll(), "the stuck child was left running")

    def test_close_ends_the_process(self):
        w = _worker()
        proc = w._proc
        w.close()
        self.assertEqual(proc.returncode, 0, "the worker must exit cleanly on EOF, not be killed")
        w.close()  # idempotent


class TestPoolWithAWorker(unittest.TestCase):
    def test_release_closes_the_worker_and_never_imports_torch(self):
        w = _worker()
        pool = SharedEmbedder(loader=lambda: w, idle_seconds=60, start_watcher=False)
        pool.encode(["a"])
        with mock.patch.object(embedder_pool, "_release_accelerator_cache") as accel:
            pool.release()
        accel.assert_not_called()
        self.assertFalse(w.alive)
        self.assertFalse(pool.loaded)

    def test_a_dead_worker_is_replaced_on_the_next_call(self):
        workers = []

        def loader():
            workers.append(_worker())
            return workers[-1]

        pool = SharedEmbedder(loader=loader, idle_seconds=60, start_watcher=False)
        self.addCleanup(pool.release)
        with self.assertRaises(WorkerError):
            pool.encode(["die"])
        self.assertFalse(pool.loaded)
        pool.encode(["fresh"])
        self.assertEqual(len(workers), 2)

    def test_a_model_error_does_not_discard_a_healthy_worker(self):
        pool = SharedEmbedder(loader=_worker, idle_seconds=60, start_watcher=False)
        self.addCleanup(pool.release)
        with self.assertRaises(WorkerError):
            pool.encode(["boom"])
        self.assertTrue(pool.loaded)
        self.assertEqual(pool.loads, 1)


class TestEnableSwitch(unittest.TestCase):
    def test_off_by_default_and_on_with_one(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertFalse(embed_worker.worker_enabled())
        with mock.patch.dict("os.environ", {"MAILRAG_MCP_EMBED_WORKER": "1"}):
            self.assertTrue(embed_worker.worker_enabled())

    def test_default_loader_uses_the_worker_only_when_enabled(self):
        with (
            mock.patch.dict("os.environ", {"MAILRAG_MCP_EMBED_WORKER": "1"}),
            mock.patch.object(embed_worker, "WorkerEmbedder") as cls,
        ):
            embedder_pool._default_loader()
        cls.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
