"""SharedEmbedder: lazy load, one model for many searchers, release when idle."""

import time
import unittest
from unittest import mock

from src.mcp_server import embedder_pool
from src.mcp_server.embedder_pool import SharedEmbedder, resolve_idle_seconds


class _Model:
    def encode(self, texts, batch_size=32, max_length=512):
        return [[0.0]] * len(texts), [{} for _ in texts]


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _make(idle=60.0):
    clock = _Clock()
    loader = mock.Mock(side_effect=lambda: _Model())
    emb = SharedEmbedder(loader=loader, idle_seconds=idle, clock=clock, start_watcher=False)
    return emb, loader, clock


class TestSharedEmbedder(unittest.TestCase):
    def test_construction_loads_nothing(self):
        emb, loader, _ = _make()
        loader.assert_not_called()
        self.assertFalse(emb.loaded)
        # Class metadata is readable without a model (get_thread never encodes).
        self.assertEqual((emb.dim, emb.produces_sparse), (1024, True))

    def test_first_encode_loads_once_and_reuses(self):
        emb, loader, _ = _make()
        dense, sparse = emb.encode(["a", "b"])
        emb.encode(["c"])
        self.assertEqual(len(dense), 2)
        self.assertEqual(len(sparse), 2)
        self.assertEqual(loader.call_count, 1)

    def test_not_released_before_idle_window(self):
        emb, _, clock = _make(idle=60)
        emb.encode(["a"])
        clock.t = 59
        self.assertFalse(emb.release_if_idle())
        self.assertTrue(emb.loaded)

    def test_released_after_idle_window_and_reloaded_on_demand(self):
        emb, loader, clock = _make(idle=60)
        emb.encode(["a"])
        clock.t = 61
        with mock.patch.object(embedder_pool, "_release_accelerator_cache") as freed:
            self.assertTrue(emb.release_if_idle())
        freed.assert_called_once()
        self.assertFalse(emb.loaded)
        emb.encode(["b"])
        self.assertEqual(loader.call_count, 2)

    def test_use_resets_the_idle_clock(self):
        emb, _, clock = _make(idle=60)
        emb.encode(["a"])
        clock.t = 50
        emb.encode(["b"])
        clock.t = 100  # 50s since last use, under the window
        self.assertFalse(emb.release_if_idle())

    def test_zero_idle_never_releases(self):
        emb, _, clock = _make(idle=0)
        emb.encode(["a"])
        clock.t = 10**6
        self.assertFalse(emb.release_if_idle())
        self.assertTrue(emb.loaded)

    def test_release_when_not_loaded_is_a_noop(self):
        emb, _, _ = _make()
        emb.release()
        self.assertFalse(emb.release_if_idle())

    def test_failed_load_does_not_leave_a_half_loaded_model(self):
        clock = _Clock()
        loader = mock.Mock(side_effect=[RuntimeError("boom"), _Model()])
        emb = SharedEmbedder(loader=loader, idle_seconds=60, clock=clock, start_watcher=False)
        with self.assertRaises(RuntimeError):
            emb.encode(["a"])
        self.assertFalse(emb.loaded)
        emb.encode(["a"])  # a later call retries the load
        self.assertTrue(emb.loaded)


class TestWatcherThread(unittest.TestCase):
    def test_background_watcher_releases_then_a_new_load_restarts_it(self):
        loader = mock.Mock(side_effect=lambda: _Model())
        emb = SharedEmbedder(loader=loader, idle_seconds=0.05, poll_seconds=0.02)
        self.addCleanup(emb.release)
        for round_ in range(2):
            emb.encode(["a"])
            self.assertTrue(emb.loaded)
            deadline = time.monotonic() + 3
            while emb.loaded and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertFalse(emb.loaded, f"not released in round {round_}")
        self.assertEqual(loader.call_count, 2)


class TestQueryMemo(unittest.TestCase):
    def _counting(self):
        calls = []

        class Model:
            def encode(self, texts, batch_size=32, max_length=512):
                calls.append(list(texts))
                import numpy as np

                return np.ones((len(texts), 4), dtype="float32"), [{"1": 0.5} for _ in texts]

        emb = SharedEmbedder(loader=Model, idle_seconds=60, start_watcher=False)
        return emb, calls

    def test_the_second_identical_single_text_encode_is_free(self):
        emb, calls = self._counting()
        emb.encode(["same query"])
        emb.encode(["same query"])  # the sparse leg of the same search
        self.assertEqual(len(calls), 1)

    def test_a_different_text_or_setting_is_a_miss(self):
        emb, calls = self._counting()
        emb.encode(["a"])
        emb.encode(["b"])
        emb.encode(["a"], max_length=64)
        self.assertEqual(len(calls), 3)

    def test_batches_are_never_memoised(self):
        emb, calls = self._counting()
        emb.encode(["a", "b"])
        emb.encode(["a", "b"])
        self.assertEqual(len(calls), 2)

    def test_callers_get_copies_so_mutation_cannot_poison_the_memo(self):
        emb, _ = self._counting()
        dense, sparse = emb.encode(["q"])
        dense[:] = 99
        sparse[0]["1"] = 99
        dense2, sparse2 = emb.encode(["q"])
        self.assertEqual(float(dense2[0][0]), 1.0)
        self.assertEqual(sparse2, [{"1": 0.5}])

    def test_the_memo_is_bounded_and_drops_the_oldest(self):
        emb, calls = self._counting()
        for i in range(embedder_pool.MEMO_SIZE + 1):
            emb.encode([f"q{i}"])
        before = len(calls)
        emb.encode(["q0"])  # evicted
        self.assertEqual(len(calls), before + 1)

    def test_release_forgets_queries(self):
        emb, calls = self._counting()
        emb.encode(["private question"])
        emb.release()
        self.assertEqual(len(emb._memo), 0)
        emb.encode(["private question"])
        self.assertEqual(len(calls), 2)

    def test_a_dead_worker_being_dropped_also_forgets_queries(self):
        class Dead:
            alive = False

            def encode(self, texts, batch_size=32, max_length=512):
                raise RuntimeError("worker gone")

            def close(self):
                pass

        emb = SharedEmbedder(loader=Dead, idle_seconds=60, start_watcher=False)
        emb._memo[(("secret",), 32, 512)] = ([[0.0]], [{}])
        with self.assertRaises(RuntimeError):
            emb.encode(["other"])
        self.assertFalse(emb.loaded)
        self.assertEqual(len(emb._memo), 0)

    def test_a_memo_hit_still_counts_as_use(self):
        clock = _Clock()
        emb = SharedEmbedder(
            loader=lambda: _Model(), idle_seconds=60, clock=clock, start_watcher=False
        )
        emb.encode(["q"])
        clock.t = 50
        emb.encode(["q"])  # a hit
        clock.t = 100
        self.assertFalse(emb.release_if_idle())


class TestIdleSetting(unittest.TestCase):
    def test_default_and_override(self):
        self.assertEqual(resolve_idle_seconds(""), embedder_pool.DEFAULT_IDLE_SECONDS)
        self.assertEqual(resolve_idle_seconds("30"), 30.0)
        self.assertEqual(resolve_idle_seconds("0"), 0.0)

    def test_garbage_and_negative_fall_back_to_default(self):
        self.assertEqual(resolve_idle_seconds("soon"), embedder_pool.DEFAULT_IDLE_SECONDS)
        self.assertEqual(resolve_idle_seconds("-5"), embedder_pool.DEFAULT_IDLE_SECONDS)


class TestProcessWideInstance(unittest.TestCase):
    def test_same_instance_every_time(self):
        self.assertIs(embedder_pool.get_shared_embedder(), embedder_pool.get_shared_embedder())


if __name__ == "__main__":
    unittest.main()
