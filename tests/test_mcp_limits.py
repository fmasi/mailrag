"""Concurrency slots for the heavy MCP tools, and the remembered LLM healthcheck."""

import threading
import time
import unittest
from unittest import mock

from src.mcp_server import limits, server


class TestSlotsFromEnv(unittest.TestCase):
    def test_default_override_and_garbage(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertEqual(limits.slots_from_env("X", 2), 2)
        with mock.patch.dict("os.environ", {"X": "5"}):
            self.assertEqual(limits.slots_from_env("X", 2), 5)
        for bad in ("0", "-1", "many", " "):
            with mock.patch.dict("os.environ", {"X": bad}):
                self.assertEqual(limits.slots_from_env("X", 2), 2)


class TestLimited(unittest.TestCase):
    def _overlap(self, slots, n=4):
        running, peak, lock = [0], [0], threading.Lock()

        @limits.limited(slots)
        def work():
            with lock:
                running[0] += 1
                peak[0] = max(peak[0], running[0])
            time.sleep(0.05)
            with lock:
                running[0] -= 1

        threads = [threading.Thread(target=work) for _ in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(5)
        return peak[0]

    def test_at_most_the_slot_count_run_at_once(self):
        self.assertEqual(self._overlap(threading.BoundedSemaphore(1)), 1)
        self.assertEqual(self._overlap(threading.BoundedSemaphore(2)), 2)

    def test_the_slot_is_released_when_the_call_raises(self):
        slots = threading.BoundedSemaphore(1)

        @limits.limited(slots)
        def boom():
            raise RuntimeError("x")

        for _ in range(3):
            with self.assertRaises(RuntimeError):
                boom()
        self.assertTrue(slots.acquire(blocking=False))

    def test_signature_and_name_survive_for_the_tool_schema(self):
        @limits.limited(threading.BoundedSemaphore(1))
        def tool(a: int, b: str = "x") -> str:
            """doc"""
            return b

        import inspect

        self.assertEqual(list(inspect.signature(tool).parameters), ["a", "b"])
        self.assertEqual(tool.__doc__, "doc")


class TestToolsUseTheirSlots(unittest.TestCase):
    def test_answer_question_never_exceeds_its_slots(self):
        running, peak, lock = [0], [0], threading.Lock()

        def slow_answer(query, contexts, k=3):
            with lock:
                running[0] += 1
                peak[0] = max(peak[0], running[0])
            time.sleep(0.05)
            with lock:
                running[0] -= 1
            return "a"

        class S:
            def search_threads(self, q):
                return []

        with mock.patch.object(server, "answer_from_threads", slow_answer):
            threads = [
                threading.Thread(
                    target=lambda: server.answer_question("q", searcher=S(), healthcheck=False)
                )
                for _ in range(3)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(5)
        self.assertLessEqual(peak[0], limits.slots_from_env("MAILRAG_MCP_MAX_LLM", 1))

    def test_grep_and_attachments_are_wrapped(self):
        for fn in (server.grep_email, server.get_attachment, server.answer_question):
            self.assertTrue(hasattr(fn, "__wrapped__"), f"{fn.__name__} is not limited")


class TestHealthcheckMemory(unittest.TestCase):
    def setUp(self):
        server._HEALTH_OK_UNTIL.clear()
        self.addCleanup(server._HEALTH_OK_UNTIL.clear)

    def test_a_success_is_remembered_for_the_ttl(self):
        with mock.patch("src.llm.client.healthcheck") as check:
            server._ensure_llm_healthy()
            server._ensure_llm_healthy()
        check.assert_called_once()

    def test_a_failure_is_never_remembered(self):
        with mock.patch("src.llm.client.healthcheck", side_effect=RuntimeError("down")) as check:
            for _ in range(2):
                with self.assertRaises(RuntimeError):
                    server._ensure_llm_healthy()
        self.assertEqual(check.call_count, 2)

    def test_it_is_checked_again_after_the_ttl(self):
        with mock.patch("src.llm.client.healthcheck") as check:
            server._ensure_llm_healthy()
            for key in list(server._HEALTH_OK_UNTIL):
                server._HEALTH_OK_UNTIL[key] = time.monotonic() - 1
            server._ensure_llm_healthy()
        self.assertEqual(check.call_count, 2)

    def test_a_different_endpoint_is_checked_separately(self):
        with mock.patch("src.llm.client.healthcheck") as check:
            with mock.patch.dict("os.environ", {"RAG_LLM_API_BASE": "http://a"}):
                server._ensure_llm_healthy()
            with mock.patch.dict("os.environ", {"RAG_LLM_API_BASE": "http://b"}):
                server._ensure_llm_healthy()
        self.assertEqual(check.call_count, 2)

    def test_answer_question_with_healthcheck_off_skips_it(self):
        class S:
            def search_threads(self, q):
                return []

        with (
            mock.patch("src.llm.client.healthcheck") as check,
            mock.patch.object(server, "answer_from_threads", return_value="a"),
        ):
            server.answer_question("q", searcher=S(), healthcheck=False)
        check.assert_not_called()


if __name__ == "__main__":
    unittest.main()
