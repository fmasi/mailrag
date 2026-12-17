"""A model that cannot be loaded stops the judge sweep instead of failing once per email."""

import os
import tempfile
import time
import unittest

from src.llm import pass2
from src.llm.cache import Pass2Cache

LOAD_ERROR = "Error code: 400 - Failed to load model gemma-4-26b-a4b-it-mlx"


class _BadRequest(Exception):
    """Stands in for openai.BadRequestError, which carries the HTTP status."""

    status_code = 400


def _load(path):
    return {"sender": "x", "subject": "y", "date": "z", "body": "b"}


class TestLoadFailureStopsSweep(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.cache = Pass2Cache(os.path.join(self.dir.name, "c.db"))
        self.paths = []
        for i in range(10):
            p = os.path.join(self.dir.name, f"{i}.eml")
            with open(p, "wb") as fh:
                fh.write(f"mail {i}".encode())
            self.paths.append(p)
        self.calls = 0

    def tearDown(self):
        self.cache.close()
        self.dir.cleanup()

    def _fail(self, message, delay=0):
        def summarize(email):
            self.calls += 1
            time.sleep(delay)  # a real request takes time; queued work must not outrun the stop
            raise _BadRequest(message)

        return summarize

    def test_classified_as_unavailable_and_stop(self):
        out = pass2.classify_failure(_BadRequest(LOAD_ERROR))
        self.assertEqual(out, "unavailable")
        self.assertTrue(out.stop)
        wrapped = RuntimeError("outer")
        wrapped.__cause__ = _BadRequest(LOAD_ERROR)
        self.assertTrue(pass2.classify_failure(wrapped).stop)

    def test_other_failures_do_not_stop_on_their_own(self):
        self.assertFalse(getattr(pass2.classify_failure(ConnectionError()), "stop", False))
        self.assertEqual(pass2.classify_failure(ValueError("bad mail")), "error")

    def test_a_mail_quoting_the_phrase_does_not_stop_the_sweep(self):
        # no 400 status: text alone (e.g. echoed from a message) must not trip the stop
        for exc in (ValueError(LOAD_ERROR), RuntimeError(LOAD_ERROR)):
            self.assertEqual(pass2.classify_failure(exc), "error")

    def test_serial_sweep_makes_one_attempt(self):
        seen = []
        counts = pass2.run_pass(
            self.paths,
            self.cache,
            _load,
            self._fail(LOAD_ERROR),
            model="m",
            on_outcome=lambda p, o: seen.append(o),
        )
        self.assertEqual(self.calls, 1)
        self.assertEqual(counts["unavailable"], 1)
        self.assertEqual(counts["unattempted"], len(self.paths) - 1)
        self.assertEqual(seen, ["unavailable"])

    def test_worker_sweep_stops_queued_work(self):
        counts = pass2.run_pass(
            self.paths, self.cache, _load, self._fail(LOAD_ERROR, 0.05), model="m", workers=2
        )
        self.assertLess(
            self.calls, len(self.paths)
        )  # running calls finish, queued ones never start
        self.assertEqual(counts["error"], 0)
        self.assertGreater(counts["unattempted"], 0)

    def test_plain_outage_stops_after_a_short_streak(self):
        def summarize(email):
            self.calls += 1
            raise ConnectionRefusedError(61, "refused")

        pass2.run_pass(self.paths, self.cache, _load, summarize, model="m")
        self.assertEqual(self.calls, pass2._MAX_CONSECUTIVE_UNAVAILABLE)

    def test_workers_tolerate_a_burst_of_in_flight_failures(self):
        def summarize(email):
            self.calls += 1
            time.sleep(0.02)
            raise ConnectionRefusedError(61, "refused")

        # 4 workers fail together: fewer than workers + 1 in a row must not stop the sweep
        pass2.run_pass(self.paths[:4], self.cache, _load, summarize, model="m", workers=4)
        self.assertEqual(self.calls, 4)

    def test_message_errors_keep_the_sweep_going(self):
        def summarize(email):
            self.calls += 1
            raise ValueError("this mail is bad")

        counts = pass2.run_pass(self.paths, self.cache, _load, summarize, model="m")
        self.assertEqual(self.calls, len(self.paths))
        self.assertEqual(counts["error"], len(self.paths))


if __name__ == "__main__":
    unittest.main()
