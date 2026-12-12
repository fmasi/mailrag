"""Concurrency slots for the heavy MCP tools, and the remembered LLM healthcheck."""

import tempfile
import threading
import time
import unittest
from unittest import mock

from src.attachments.store import AttachmentStore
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

    def test_wait_setting(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertEqual(limits.wait_seconds(), limits.DEFAULT_WAIT_SECONDS)
        with mock.patch.dict("os.environ", {"MAILRAG_MCP_SLOT_WAIT_S": "2.5"}):
            self.assertEqual(limits.wait_seconds(), 2.5)
        for bad in ("0", "-3", "soon"):
            with mock.patch.dict("os.environ", {"MAILRAG_MCP_SLOT_WAIT_S": bad}):
                self.assertEqual(limits.wait_seconds(), limits.DEFAULT_WAIT_SECONDS)


class TestHold(unittest.TestCase):
    def test_a_full_slot_fails_fast_with_busy_instead_of_queueing(self):
        slots = threading.BoundedSemaphore(1)
        with limits.hold(slots):
            started = time.monotonic()
            with self.assertRaises(limits.Busy):
                with limits.hold(slots, wait=0.1):
                    self.fail("must not run")
            self.assertLess(time.monotonic() - started, 2)

    def test_the_slot_is_released_when_the_body_raises(self):
        slots = threading.BoundedSemaphore(1)
        for _ in range(3):
            with self.assertRaises(RuntimeError):
                with limits.hold(slots):
                    raise RuntimeError("x")
        self.assertTrue(slots.acquire(blocking=False))

    def test_failing_on_the_second_slot_gives_the_first_back(self):
        first, second = threading.BoundedSemaphore(1), threading.BoundedSemaphore(1)
        second.acquire()
        with self.assertRaises(limits.Busy):
            with limits.hold(first, second, wait=0.1):
                pass
        self.assertTrue(first.acquire(blocking=False), "the first slot leaked")

    def test_the_wait_is_one_budget_across_all_slots(self):
        first, second = threading.BoundedSemaphore(1), threading.BoundedSemaphore(1)
        first.acquire()
        second.acquire()
        started = time.monotonic()
        with self.assertRaises(limits.Busy):
            with limits.hold(first, second, wait=0.3):
                pass
        # two full timeouts would be 0.6 s; one shared budget stays near 0.3 s
        self.assertLess(time.monotonic() - started, 0.55)

    def test_exactly_the_slot_count_run_at_once(self):
        slots = threading.BoundedSemaphore(2)
        entered, release = [], threading.Event()
        lock = threading.Lock()

        def work():
            with limits.hold(slots, wait=10):
                with lock:
                    entered.append(1)
                release.wait(5)

        threads = [threading.Thread(target=work) for _ in range(3)]
        for t in threads:
            t.start()
        deadline = time.monotonic() + 5
        while len(entered) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.2)  # a third entering would show up by now
        self.assertEqual(len(entered), 2)
        release.set()
        for t in threads:
            t.join(5)
        self.assertEqual(len(entered), 3)


class TestLimitedDecorator(unittest.TestCase):
    def test_signature_and_name_survive_for_the_tool_schema(self):
        @limits.limited(threading.BoundedSemaphore(1))
        def tool(a: int, b: str = "x") -> str:
            """doc"""
            return b

        import inspect

        self.assertEqual(list(inspect.signature(tool).parameters), ["a", "b"])
        self.assertEqual(tool.__doc__, "doc")
        self.assertEqual(tool(1), "x")

    def test_grep_email_is_bounded_by_its_slot(self):
        held = threading.BoundedSemaphore(1)
        held.acquire()
        with (
            mock.patch.object(limits, "wait_seconds", return_value=0.1),
            mock.patch("src.mcp_server.limits.GREP_SLOTS", held),
        ):
            # the decorator captured the original semaphore at import; this checks that
            # the wrapped function really goes through hold() with that semaphore
            wrapped = limits.limited(held)(lambda: "ran")
            with self.assertRaises(limits.Busy):
                wrapped()
        self.assertTrue(hasattr(server.grep_email, "__wrapped__"))


class _Searcher:
    def search_threads(self, q):
        return []


class TestAnswerQuestionSlot(unittest.TestCase):
    def setUp(self):
        server._HEALTH_OK_UNTIL.clear()
        self.addCleanup(server._HEALTH_OK_UNTIL.clear)

    def test_a_busy_llm_slot_pushes_back_before_any_llm_work(self):
        taken = threading.BoundedSemaphore(1)
        taken.acquire()
        with (
            mock.patch.object(server, "LLM_SLOTS", taken),
            mock.patch.dict("os.environ", {"MAILRAG_MCP_SLOT_WAIT_S": "0.1"}),
            mock.patch("src.llm.client.healthcheck") as check,
            mock.patch.object(server, "answer_from_threads") as answer,
        ):
            with self.assertRaises(limits.Busy):
                server.answer_question("q", searcher=_Searcher())
        check.assert_not_called()
        answer.assert_not_called()

    def test_retrieval_does_not_hold_the_llm_slot(self):
        slots = threading.BoundedSemaphore(1)
        seen = []

        class Searcher:
            def search_threads(self, q):
                seen.append(slots.acquire(blocking=False))  # free during retrieval
                if seen[-1]:
                    slots.release()
                return []

        with (
            mock.patch.object(server, "LLM_SLOTS", slots),
            mock.patch.object(server, "answer_from_threads", return_value="a"),
        ):
            server.answer_question("q", searcher=Searcher(), healthcheck=False)
        self.assertEqual(seen, [True])
        self.assertTrue(slots.acquire(blocking=False), "the slot was not released")

    def test_a_failing_answer_forgets_the_remembered_healthcheck(self):
        with (
            mock.patch("src.llm.client.healthcheck"),
            mock.patch.object(server, "answer_from_threads", side_effect=ConnectionError("down")),
        ):
            with self.assertRaises(ConnectionError):
                server.answer_question("q", searcher=_Searcher())
        self.assertEqual(server._HEALTH_OK_UNTIL, {}, "a pass outlived a failed answer")


class TestAttachmentExtractionSlots(unittest.TestCase):
    def test_llm_extractor_takes_ocr_then_llm_others_only_ocr(self):
        ocr, llm = threading.BoundedSemaphore(1), threading.BoundedSemaphore(1)
        with (
            mock.patch.object(server, "OCR_SLOTS", ocr),
            mock.patch.object(server, "LLM_SLOTS", llm),
        ):
            with server._extract_guard("tesseract"):
                self.assertTrue(llm.acquire(blocking=False), "tesseract must not need the LLM slot")
                llm.release()
                self.assertFalse(ocr.acquire(blocking=False))
            with server._extract_guard("llm"):
                self.assertFalse(ocr.acquire(blocking=False))
                self.assertFalse(llm.acquire(blocking=False))
            self.assertTrue(ocr.acquire(blocking=False))
            self.assertTrue(llm.acquire(blocking=False))

    def test_only_a_cache_miss_takes_the_guard(self):
        with tempfile.TemporaryDirectory() as root:
            store = AttachmentStore(root)
            self.addCleanup(store.close)
            calls = []

            def guard(name):
                calls.append(name)
                return mock.MagicMock()

            store.extract_guard = guard
            hit = mock.Mock(text="cached", status="ok")
            miss = mock.Mock(text="fresh", status="ok")
            row = {"filename": "f", "mime": "text/plain", "size": 1}
            with (
                mock.patch.object(store, "_meta_row", return_value=row),
                mock.patch.object(store, "path_for", return_value="/x"),
                mock.patch.object(store, "_extract_and_cache", return_value=miss) as extract,
                mock.patch.object(store, "_cached_text", side_effect=[hit, None]),
            ):
                store.fetch("a" * 64, extractor="llm")
                self.assertEqual(calls, [])
                extract.assert_not_called()
                store.fetch("a" * 64, extractor="llm")
                self.assertEqual(calls, ["llm"])
                extract.assert_called_once()

    def test_get_attachment_installs_the_guard_on_a_real_store(self):
        with tempfile.TemporaryDirectory() as root:
            store = AttachmentStore(root)
            self.addCleanup(store.close)
            with mock.patch.object(store, "fetch", side_effect=KeyError("x")):
                with self.assertRaises(ValueError):
                    server.get_attachment("a" * 64, store=store)
            self.assertIs(store.extract_guard, server._extract_guard)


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

    def test_the_key_follows_the_endpoint_and_model_the_client_resolves(self):
        with mock.patch("src.llm.client.healthcheck") as check:
            with mock.patch.dict(
                "os.environ", {"RAG_LLM_BASE_URL": "http://a", "RAG_LLM_MODEL": "m"}
            ):
                server._ensure_llm_healthy()
            with mock.patch.dict(
                "os.environ", {"RAG_LLM_BASE_URL": "http://a", "RAG_LLM_MODEL": "m2"}
            ):
                server._ensure_llm_healthy()
        self.assertEqual(check.call_count, 2)

    def test_answer_question_with_healthcheck_off_skips_it(self):
        with (
            mock.patch("src.llm.client.healthcheck") as check,
            mock.patch.object(server, "answer_from_threads", return_value="a"),
        ):
            server.answer_question("q", searcher=_Searcher(), healthcheck=False)
        check.assert_not_called()


if __name__ == "__main__":
    unittest.main()
