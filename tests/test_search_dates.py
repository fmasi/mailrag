"""``since`` / ``before`` / ``offset`` on search (hermetic: in-memory Qdrant, fake embedder)."""

import unittest
from unittest import mock

import numpy as np
from qdrant_client import QdrantClient, models

from src.mcp_server import server
from src.query.hybrid import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    build_hybrid_searcher,
    date_range_filter,
)

# Keyword-indexed strings in every shape the payload holds: naive, offset, unknown.
DATES = [
    "2026-12-01T10:00:00",
    "2026-12-07T01:00:00+03:00",
    "2026-12-07T00:00:00+00:00",
    "2026-12-14T23:30:00-05:00",
    "unknown",
]


class _Embedder:
    def encode(self, texts, **_kw):
        return np.ones((len(texts), 4)), [{"1": 1.0} for _ in texts]


def _client():
    client = QdrantClient(":memory:")
    client.create_collection(
        "c",
        vectors_config={
            DENSE_VECTOR_NAME: models.VectorParams(size=4, distance=models.Distance.COSINE)
        },
        sparse_vectors_config={SPARSE_VECTOR_NAME: models.SparseVectorParams()},
    )
    client.upsert(
        "c",
        [
            models.PointStruct(
                id=i,
                vector={
                    DENSE_VECTOR_NAME: [1.0, 1.0, 1.0, 1.0],
                    SPARSE_VECTOR_NAME: models.SparseVector(indices=[1], values=[1.0]),
                },
                payload={"date": d, "text": "body", "thread_id": f"t{i}", "message_key": f"k{i}"},
            )
            for i, d in enumerate(DATES)
        ],
    )
    return client


class TestDateFilteredRetrieval(unittest.TestCase):
    def _dates(self, mode="hybrid", **options):
        searcher = build_hybrid_searcher("c", client=_client(), embedder=_Embedder(), mode=mode)
        return sorted(n.node.metadata["date"] for n in searcher.search("body", **options))

    def test_since_is_inclusive_and_before_exclusive_in_utc(self):
        for mode in ("hybrid", "dense", "sparse"):
            self.assertEqual(self._dates(mode, since="2026-12-07"), [DATES[2], DATES[3]], mode)
            # 01:00+03:00 is still the 6th in UTC; "unknown" never matches
            self.assertEqual(self._dates(mode, before="2026-12-07"), [DATES[0], DATES[1]], mode)

    def test_a_filter_does_not_stick_to_the_next_search(self):
        searcher = build_hybrid_searcher("c", client=_client(), embedder=_Embedder())
        self.assertEqual(searcher.search("body", since="2027-01-01"), [])
        self.assertEqual(len(searcher.search("body")), len(DATES))

    def test_attachment_chunks_are_judged_by_their_parent_email(self):
        client = _client()  # they have no date of their own
        client.upsert(
            "c",
            [
                models.PointStruct(
                    id=100 + i,
                    vector={
                        DENSE_VECTOR_NAME: [1.0, 1.0, 1.0, 1.0],
                        SPARSE_VECTOR_NAME: models.SparseVector(indices=[1], values=[1.0]),
                    },
                    payload={"text": "file", "thread_id": f"t{i}", "message_key": key},
                )
                for i, key in enumerate(["k0", "k3", "nobody"])
            ],
        )
        searcher = build_hybrid_searcher("c", client=client, embedder=_Embedder())
        hits = searcher.search("body", since="2026-12-07")
        files = [n.node.metadata for n in hits if not n.node.metadata.get("date")]
        self.assertEqual([m["message_key"] for m in files], ["k3"])
        self.assertEqual(len(hits), 3)

    def test_pool_bounds_one_call(self):
        self.assertEqual(len(self._dates(pool=2)), 2)

    def test_no_bounds_means_no_filter(self):
        self.assertIsNone(date_range_filter(None, None))


def _thread(tid):
    return mock.Mock(thread_id=tid, subject="s", text="body", emails=[])


class _Tiered:
    """Three threads in the first sample; the wide pool ranks them differently."""

    def __init__(self):
        self.calls = []
        self.assembled = []

    def search_thread_ids(self, query, **options):
        self.calls.append(options)
        return ["e", "c", "a", "d", "b"] if "pool" in options else ["a", "b", "c"]

    def threads_by_ids(self, ids):
        self.assembled.append(list(ids))
        return [_thread(t) for t in ids]

    def search_threads(self, query, **options):
        return self.threads_by_ids(self.search_thread_ids(query, **options))


class TestPaging(unittest.TestCase):
    def _page(self, **kw):
        searcher = _Tiered()
        out = server.search_envelope("q", searcher=searcher, **kw)
        return [r["thread_id"] for r in out["results"]], out, searcher

    def test_pages_keep_the_first_sample_in_front_and_never_overlap(self):
        first, out, searcher = self._page(top_k=2)
        self.assertEqual((first, out["next_offset"], out["candidate_chunks"]), (["a", "b"], 2, 20))
        self.assertEqual(searcher.calls, [{}])  # the default search is untouched
        second, out, _ = self._page(top_k=2, offset=2)
        self.assertEqual(
            (second, out["next_offset"], out["candidate_chunks"]), (["c", "e"], 4, 200)
        )
        third, out, _ = self._page(top_k=2, offset=4)
        self.assertEqual((third, out["next_offset"]), (["d"], None))

    def test_the_default_search_never_widens(self):
        _, out, searcher = self._page()  # 3 threads, default top_k of 5
        self.assertEqual(searcher.calls, [{}])
        self.assertEqual(out["next_offset"], 3)

    def test_only_the_page_is_assembled(self):
        _, _, searcher = self._page(top_k=2, offset=2)
        self.assertEqual(searcher.assembled, [["c", "e"]])

    def test_top_k_is_capped(self):
        searcher = _Tiered()
        searcher.search_thread_ids = lambda query, **_: [f"t{i}" for i in range(300)]
        out = server.search_envelope("q", top_k=10_000, searcher=searcher)
        self.assertEqual(out["returned"], server.HARD_SEARCH_TOP_K)

    def test_dates_reach_every_search(self):
        _, _, searcher = self._page(top_k=9, since="2026-01-01", before="2026-02-01")
        window = {"since": "2026-01-01", "before": "2026-02-01"}
        self.assertEqual(searcher.calls, [window, {**window, "pool": 200}])

    def test_bad_arguments_are_refused(self):
        for kw in (
            {"offset": -1},
            {"since": "yesterday"},
            {"since": "2026-13-01"},
            {"before": "20261201"},
            {"since": "2026-12-02", "before": "2026-12-02"},
        ):
            with self.assertRaises(ValueError, msg=kw):
                server.search_envelope("q", searcher=_Tiered(), **kw)


if __name__ == "__main__":
    unittest.main()
