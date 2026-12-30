"""Ctrl-C during an LLM sweep: no new model calls, finished results kept, rerun resumes."""

import contextlib
import io
import itertools
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from unittest import mock

from src.llm import pass2
from src.llm.cache import Pass2Cache
from src.llm.pool import SweepPool
from src.pipeline import calibrate

WAIT_S = 10  # only a failing test waits this long
RECORD = {"is_noise": False, "confidence": 1.0, "summary": "s", "reason": "r"}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(path):
    return {"sender": "a@example.com", "subject": path, "date": "d", "body": "b"}


def _ctrl_c():
    os.kill(os.getpid(), signal.SIGINT)


class _SweepTest(unittest.TestCase):
    N = 30

    def setUp(self):
        # A runner started in the background may ignore SIGINT; the CLI does not.
        self.addCleanup(signal.signal, signal.SIGINT, signal.getsignal(signal.SIGINT))
        signal.signal(signal.SIGINT, signal.default_int_handler)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Pass2Cache(os.path.join(tmp.name, "c.db"))
        self.addCleanup(self.cache.close)
        self.paths = []
        for i in range(self.N):
            path = os.path.join(tmp.name, f"{i}.eml")
            with open(path, "w") as fh:
                fh.write(f"mail {i}")
            self.paths.append(path)
        self.calls = 0
        self.lock = threading.Lock()
        # Set once a sweep has reacted to the stop: what "after Ctrl-C" waits for,
        # so no test depends on how fast the signal is handled.
        self.stopped = threading.Event()
        real_stop = SweepPool.stop

        def stop(pool):
            real_stop(pool)
            self.stopped.set()

        patcher = mock.patch.object(SweepPool, "stop", stop)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _count(self):
        with self.lock:
            self.calls += 1
            return self.calls

    def _saved(self):
        return sum(self.cache.judges().values())

    def _interrupting_model(self, at):
        """For 3 workers: call *at* presses Ctrl-C while the two calls before it are
        still open; all three finish after the stop. Earlier calls return at once."""

        def summarize(email):
            n = self._count()
            if n == at:
                _ctrl_c()
            if at - 3 < n <= at:
                self.stopped.wait(WAIT_S)
            return RECORD

        return summarize

    def _finish(self, workers):
        """Rerun to the end; returns (counts, number of model calls it made)."""
        self.calls = 0

        def summarize(email):
            self._count()
            return RECORD

        counts = pass2.run_pass(self.paths, self.cache, _load, summarize, "m", workers=workers)
        return counts, self.calls


class TestWorkersInterrupt(_SweepTest):
    def test_queue_is_dropped_and_every_finished_call_is_saved(self):
        with self.assertRaises(KeyboardInterrupt):
            pass2.run_pass(
                self.paths, self.cache, _load, self._interrupting_model(at=6), "m", workers=3
            )
        self.assertEqual(self.calls, 6, "queued files reached the model after Ctrl-C")
        self.assertEqual(self._saved(), 6, "a finished call was thrown away")

        counts, calls = self._finish(workers=3)
        self.assertEqual((counts["cached"], counts["done"]), (6, self.N - 6))
        self.assertEqual(calls, self.N - 6)

    def test_interrupt_while_loading_starts_no_model_call(self):
        loads = itertools.count(1)

        def load(path):
            with self.lock:
                n = next(loads)
            if n == 4:
                _ctrl_c()
            if n > 2:  # mails 3 and 4 are both loading when it lands
                self.stopped.wait(WAIT_S)
            return _load(path)

        def summarize(email):
            self._count()
            return RECORD

        with self.assertRaises(KeyboardInterrupt):
            pass2.run_pass(self.paths, self.cache, load, summarize, "m", workers=2)
        self.assertEqual((self.calls, self._saved()), (2, 2))

    def test_interrupt_in_the_middle_of_a_save_keeps_that_result(self):
        real_put, interrupted = self.cache.put, []

        def put(sha, *args, **kwargs):
            if not interrupted:
                interrupted.append(sha)
                raise KeyboardInterrupt
            real_put(sha, *args, **kwargs)

        with mock.patch.object(self.cache, "put", put), self.assertRaises(KeyboardInterrupt):
            pass2.run_pass(self.paths, self.cache, _load, lambda e: RECORD, "m", workers=2)
        self.assertTrue(self.cache.has(interrupted[0]))

    def test_a_failing_save_during_the_stop_does_not_lose_the_others(self):
        real_put, seen = self.cache.put, []

        def put(sha, *args, **kwargs):
            seen.append(sha)
            if len(seen) == 1:
                raise KeyboardInterrupt
            if len(seen) == 2:
                raise ValueError("bad record")
            real_put(sha, *args, **kwargs)

        all_open = threading.Barrier(4)  # else a stop could leave some unstarted

        def summarize(email):
            all_open.wait(WAIT_S)
            return RECORD

        with mock.patch.object(self.cache, "put", put), self.assertRaises(KeyboardInterrupt):
            pass2.run_pass(self.paths[:4], self.cache, _load, summarize, "m", workers=4)
        self.assertEqual(self._saved(), 3)

    def _raising_callback_sweep(self, on_drain=None):
        """Two workers. The first outcome makes on_outcome raise; the call that is
        open at that moment finishes after the stop. Returns what was printed."""

        def summarize(email):
            if self._count() > 1:
                self.stopped.wait(WAIT_S)
                if on_drain is not None:
                    on_drain()
            return RECORD

        def on_outcome(path, outcome):
            raise RuntimeError("state db gone")

        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                pass2.run_pass(
                    self.paths, self.cache, _load, summarize, "m", workers=2, on_outcome=on_outcome
                )
        finally:
            self.printed = out.getvalue()

    def test_a_raising_callback_stops_the_queue_and_is_not_called_an_interrupt(self):
        with self.assertRaisesRegex(RuntimeError, "state db gone"):
            self._raising_callback_sweep()
        self.assertLessEqual(self.calls, 3)
        self.assertEqual(self._saved(), self.calls)
        self.assertIn("stopped by an error (RuntimeError)", self.printed)
        self.assertNotIn("interrupted", self.printed)
        self.assertNotIn("state db gone", self.printed)

    def test_ctrl_c_while_saving_after_an_error_is_not_swallowed(self):
        """A caller that handles the error (sync defers the stage) must still stop."""
        release = threading.Event()
        self.addCleanup(release.set)
        pressed = []

        def press_once():
            with self.lock:
                first = not pressed
                pressed.append(1)
            if first:
                _ctrl_c()
            release.wait(WAIT_S)  # still open: only the Ctrl-C can end the wait

        start = time.monotonic()
        with self.assertRaises(KeyboardInterrupt):
            self._raising_callback_sweep(on_drain=press_once)
        self.assertLess(time.monotonic() - start, WAIT_S)
        self.assertEqual(self._saved(), 1)

    def test_a_broken_pipe_does_not_cost_the_calls_in_flight(self):
        """`mailrag summarize | tee log`: Ctrl-C kills tee first, then every print
        and the progress bar raise."""

        class Broken(io.StringIO):
            def write(self, text):
                raise BrokenPipeError(32, "Broken pipe")

        bar = mock.Mock()
        bar.close.side_effect = BrokenPipeError(32, "Broken pipe")
        with (
            mock.patch("tqdm.tqdm", return_value=bar),
            contextlib.redirect_stdout(Broken()),
            self.assertRaises(KeyboardInterrupt),
        ):
            pass2.run_pass(
                self.paths,
                self.cache,
                _load,
                self._interrupting_model(at=6),
                "m",
                workers=3,
                progress=True,
            )
        bar.close.assert_called_once()
        self.assertEqual((self.calls, self._saved()), (6, 6))

    def test_second_ctrl_c_exits_without_waiting_for_a_stuck_call(self):
        """In a real process: its exit must not join the stuck worker threads."""
        script = """
            import os, signal, sys, threading, time
            from src.llm import pass2
            from src.llm.cache import Pass2Cache
            from src.llm.pool import SweepPool
            signal.signal(signal.SIGINT, signal.default_int_handler)
            db, paths = sys.argv[1], sys.argv[2:]
            lock, n, saving = threading.Lock(), [0], threading.Event()
            real = SweepPool.results
            def results(pool, wait=True):
                if pool._stop.is_set():
                    saving.set()  # the first Ctrl-C is handled; it now waits
                return real(pool, wait)
            SweepPool.results = results
            def press():
                os.kill(os.getpid(), signal.SIGINT)
                saving.wait()
                os.kill(os.getpid(), signal.SIGINT)
            def summarize(email):
                with lock:
                    n[0] += 1
                    mine = n[0]
                if mine > 2:
                    if mine == 4:
                        threading.Thread(target=press, daemon=True).start()
                    time.sleep(120)
                return {"is_noise": False, "confidence": 1.0, "summary": "s", "reason": ""}
            load = lambda p: {"subject": p, "body": "b"}
            pass2.run_pass(paths, Pass2Cache(db), load, summarize, "m", workers=2)
        """
        db = self.paths[0] + ".db"
        proc = subprocess.run(  # noqa: S603 - this interpreter, fixed script
            [sys.executable, "-c", textwrap.dedent(script), db, *self.paths],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("KeyboardInterrupt", proc.stderr)
        cache = Pass2Cache(db)
        self.addCleanup(cache.close)
        self.assertEqual(sum(cache.judges().values()), 2)


class TestSerialInterrupt(_SweepTest):
    def test_one_worker_stops_at_once_and_resumes(self):
        def summarize(email):
            if self._count() == 3:
                _ctrl_c()
                time.sleep(5)  # interrupted here
            return RECORD

        start = time.monotonic()
        with self.assertRaises(KeyboardInterrupt):
            pass2.run_pass(self.paths, self.cache, _load, summarize, "m", workers=1)
        self.assertLess(time.monotonic() - start, 4)
        self.assertEqual((self.calls, self._saved()), (3, 2))

        counts, calls = self._finish(workers=1)
        self.assertEqual((counts["cached"], counts["done"], calls), (2, self.N - 2, self.N - 2))


class TestCalibrateInterrupt(_SweepTest):
    def test_stops_at_once_and_judges_nothing_more(self):
        release = threading.Event()
        self.addCleanup(release.set)

        def judge(email):
            if self._count() == 2:
                _ctrl_c()
            release.wait(5)
            return RECORD

        start = time.monotonic()
        with self.assertRaises(KeyboardInterrupt):
            calibrate.judge_sample(self.paths, _load, judge, workers=2)
        self.assertLess(time.monotonic() - start, 4, "waited for the calls in flight")
        release.set()
        time.sleep(0.2)  # the abandoned threads wind down without taking more work
        self.assertEqual(self.calls, 2)


class TestSweepPool(unittest.TestCase):
    def _drain(self, pool):
        out = []
        for landed in pool.results():
            out.append(landed)
            pool.settle()
        return out

    def test_yields_values_and_errors(self):
        def work(n):
            if n == 2:
                raise ValueError("two")
            return n * 10

        pool = SweepPool(work, [1, 2, 3], workers=2)
        pool.start()
        out = {landed.item: landed for landed in self._drain(pool)}
        self.assertEqual((out[1].value, out[3].value), (10, 30))
        self.assertIsInstance(out[2].error, ValueError)
        self.assertEqual(list(pool.results()), [])

    def test_no_items(self):
        pool = SweepPool(lambda n: n, [], workers=4)
        pool.start()
        self.assertEqual(self._drain(pool), [])

    def test_an_unsettled_result_is_yielded_again(self):
        pool = SweepPool(lambda n: n, ["a"], workers=1)
        pool.start()
        self.assertEqual(next(pool.results()).item, "a")
        self.assertEqual([landed.item for landed in self._drain(pool)], ["a"])

    def test_stopped_before_start_runs_nothing(self):
        ran = []
        pool = SweepPool(ran.append, [1, 2], workers=2)
        pool.stop()
        pool.start()
        self.assertEqual(self._drain(pool), [])
        self.assertEqual(ran, [])


if __name__ == "__main__":
    unittest.main()
