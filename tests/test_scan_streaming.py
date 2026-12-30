"""A fresh scan embeds the mailbox in windows (src.pipeline.explore).

The windows must give the vectors one ``encode`` call over every body would give.
"""

import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from src.ingest.embedder import BgeM3Embedder
from src.pipeline import explore


class _PaddingEmbedder:
    """Batches like FlagEmbedding (longest first, ties shuffled by argsort) and
    makes every vector depend on the padded length of its batch, so a text that
    lands in another batch gets another vector."""

    def __init__(self):
        self.call_sizes = []
        self.max_lengths = set()

    def token_lengths(self, texts, max_length=None):
        self.max_lengths.add(max_length)
        return np.array([min(len(t.split()), max_length) for t in texts])

    def encode(self, texts, batch_size=32, max_length=None):
        self.call_sizes.append(len(texts))
        lengths = self.token_lengths(texts, max_length)
        order = np.argsort(-lengths)
        dense = np.zeros((len(texts), 2), dtype=np.float16)
        for start in range(0, len(texts), batch_size):
            rows = order[start : start + batch_size]
            padded = lengths[rows].max()
            for i in rows:
                dense[i] = (int(texts[i].split()[0]) / 1000, padded / 1000)
        return dense, [{} for _ in texts]


class TestStreamedEmbedding(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        # Few distinct lengths, so many ties sit across batch and window edges.
        self.bodies = [f"{i} " + "w " * int(rng.integers(0, 40)) for i in range(1000)]
        patcher = mock.patch.object(explore, "_BATCHES_PER_WINDOW", 4)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_windows_give_exactly_the_single_call_vectors(self):
        single, _ = _PaddingEmbedder().encode(self.bodies, batch_size=32, max_length=512)
        embedder = _PaddingEmbedder()
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            streamed = explore._embed_bodies(embedder, self.bodies, 32)
        np.testing.assert_array_equal(streamed, single)
        self.assertEqual(streamed.dtype, np.float16)  # not widened mailbox-wide
        self.assertEqual(embedder.call_sizes, [128] * 7 + [104])
        self.assertEqual(embedder.max_lengths, {512})  # lengths and texts cut alike
        self.assertEqual(
            printed.getvalue().splitlines(),
            [f"scan: embedding window {i} of 8" for i in range(1, 9)],
        )

    def test_a_mailbox_of_one_window_is_one_call(self):
        embedder = mock.Mock()
        embedder.encode.return_value = (np.zeros((128, 2)), [{}] * 128)
        explore._embed_bodies(embedder, self.bodies[:128], 32)
        embedder.encode.assert_called_once_with(self.bodies[:128], batch_size=32, max_length=512)
        embedder.token_lengths.assert_not_called()

    def test_thread_vectors_are_the_float64_mean_of_their_emails(self):
        emails = [SimpleNamespace(body=b) for b in self.bodies]
        emails[3].body = None  # a message without a body still gets a vector
        self.bodies[3] = ""
        threads = {"a": [0, 999, 500], "b": [7]}

        class Embedder(_PaddingEmbedder):
            def encode(self, texts, **kwargs):
                return super().encode([t or "0" for t in texts], **kwargs)

        with mock.patch("src.pipeline.explore.BgeM3Embedder", return_value=Embedder()):
            got = explore._fresh_thread_vectors(emails, threads)
        dense = np.asarray(Embedder().encode(self.bodies, max_length=512)[0], dtype=float)
        for tid, idxs in threads.items():
            np.testing.assert_array_equal(got[tid], dense[idxs].mean(axis=0))
            self.assertEqual(got[tid].dtype, np.float64)


class TestTokenLengths(unittest.TestCase):
    def test_counts_tokens_after_truncation_across_tokenizer_calls(self):
        def tokenizer(texts, truncation, max_length):
            return {"input_ids": [t.split()[:max_length] for t in texts]}

        emb = BgeM3Embedder.__new__(BgeM3Embedder)  # no weights
        emb.model = SimpleNamespace(tokenizer=tokenizer)
        texts = ["w " * (i % 7) for i in range(600)]
        lengths = emb.token_lengths(texts, max_length=5)
        self.assertEqual(lengths.tolist(), [min(i % 7, 5) for i in range(600)])
        self.assertEqual(emb.token_lengths([]).tolist(), [])


if __name__ == "__main__":
    unittest.main()
