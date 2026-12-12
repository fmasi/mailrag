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
