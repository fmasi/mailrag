"""Unit tests for the Embedder protocol + factory (src.ingest.embedder).

The protocol is the seam that the NVIDIA-native (dense-only) embedder will plug
into later. bge-m3 metadata is class-level so it can be asserted WITHOUT loading
the heavy FlagEmbedding model (the embedder itself stays an integration component).
"""

import sys
import unittest
from unittest.mock import Mock, patch

from src.ingest.embedder import BgeM3Embedder, Embedder, make_embedder


class TestBgeM3Metadata(unittest.TestCase):
    def test_dim_is_1024(self):
        self.assertEqual(BgeM3Embedder.dim, 1024)

    def test_name_defaults_to_bge_m3(self):
        self.assertEqual(BgeM3Embedder.name, "BAAI/bge-m3")

    def test_produces_sparse_is_true(self):
        self.assertTrue(BgeM3Embedder.produces_sparse)


class TestBgeM3LazyLoading(unittest.TestCase):
    def setUp(self):
        self.flag = Mock()
        self.flag.BGEM3FlagModel.return_value.encode.return_value = {
            "dense_vecs": [[0.0]],
            "lexical_weights": [{}],
        }
        patcher = patch.dict(sys.modules, {"FlagEmbedding": self.flag})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_default_loads_the_model_at_construction(self):
        BgeM3Embedder(device="cpu", use_fp16=False)
        self.flag.BGEM3FlagModel.assert_called_once_with(
            "BAAI/bge-m3", use_fp16=False, devices="cpu"
        )

    def test_lazy_loads_once_on_the_first_encode(self):
        emb = BgeM3Embedder(device="mps", lazy=True)
        self.assertEqual((emb.name, emb.dim, emb.produces_sparse), ("BAAI/bge-m3", 1024, True))
        self.flag.BGEM3FlagModel.assert_not_called()
        emb.encode(["a"])
        emb.encode(["b"])
        self.flag.BGEM3FlagModel.assert_called_once_with(
            "BAAI/bge-m3", use_fp16=True, devices="mps"
        )

    def test_load_fetches_the_weights_once(self):
        emb = BgeM3Embedder(device="mps", lazy=True)
        emb.load()
        emb.load()
        emb.encode(["a"])
        self.flag.BGEM3FlagModel.assert_called_once()

    def test_lazy_without_a_device_picks_one_when_loading(self):
        with patch("src.ingest.device.pick_device", return_value="cuda") as pick:
            emb = BgeM3Embedder(lazy=True)
            pick.assert_not_called()
            emb.encode(["a"])
        self.assertEqual(self.flag.BGEM3FlagModel.call_args.kwargs["devices"], "cuda")


class TestEmbedderProtocol(unittest.TestCase):
    def test_compliant_object_is_instance(self):
        class Fake:
            name = "fake"
            dim = 8
            produces_sparse = False

            def encode(self, texts, batch_size=32, max_length=512):
                return ([], [])

        self.assertIsInstance(Fake(), Embedder)

    def test_object_missing_members_is_not_instance(self):
        class NotEmbedder:
            pass

        self.assertNotIsInstance(NotEmbedder(), Embedder)


class TestMakeEmbedder(unittest.TestCase):
    def test_returns_bge_m3_by_default(self):
        with patch("src.ingest.embedder.BgeM3Embedder") as B:
            out = make_embedder()
            B.assert_called_once()
            self.assertIs(out, B.return_value)

    def test_bge_m3_kind_accepted(self):
        with patch("src.ingest.embedder.BgeM3Embedder") as B:
            make_embedder("bge-m3", use_fp16=False)
            self.assertEqual(B.call_args.kwargs, {"use_fp16": False})

    def test_unknown_kind_raises(self):
        with self.assertRaisesRegex(ValueError, "Unknown embedder"):
            make_embedder("does-not-exist")


if __name__ == "__main__":
    unittest.main()
