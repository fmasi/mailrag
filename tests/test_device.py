import sys
import unittest
from unittest import mock

from src.ingest.device import pick_device, release_accelerator_cache


class TestPickDevice(unittest.TestCase):
    def test_prefers_cuda_then_mps_then_cpu(self):
        with (
            mock.patch("src.ingest.device._has_cuda", return_value=True),
            mock.patch("src.ingest.device._has_mps", return_value=True),
        ):
            self.assertEqual(pick_device(), "cuda")
        with (
            mock.patch("src.ingest.device._has_cuda", return_value=False),
            mock.patch("src.ingest.device._has_mps", return_value=True),
        ):
            self.assertEqual(pick_device(), "mps")
        with (
            mock.patch("src.ingest.device._has_cuda", return_value=False),
            mock.patch("src.ingest.device._has_mps", return_value=False),
        ):
            self.assertEqual(pick_device(), "cpu")

    def test_env_override(self):
        with mock.patch.dict("os.environ", {"RAG_EMBED_DEVICE": "cpu"}):
            self.assertEqual(pick_device(), "cpu")


class TestReleaseAcceleratorCache(unittest.TestCase):
    def _release(self, *, mps, cuda):
        torch = mock.Mock()
        torch.backends.mps.is_available.return_value = mps
        torch.cuda.is_available.return_value = cuda
        with mock.patch.dict(sys.modules, {"torch": torch}):
            release_accelerator_cache()
        return torch

    def test_empties_the_cache_of_the_backend_in_use(self):
        torch = self._release(mps=True, cuda=False)
        torch.mps.empty_cache.assert_called_once_with()
        torch.cuda.empty_cache.assert_not_called()
        torch = self._release(mps=False, cuda=True)
        torch.cuda.empty_cache.assert_called_once_with()
        torch.mps.empty_cache.assert_not_called()

    def test_cpu_only_host_touches_no_accelerator(self):
        torch = self._release(mps=False, cuda=False)
        torch.mps.empty_cache.assert_not_called()
        torch.cuda.empty_cache.assert_not_called()

    def test_missing_torch_is_not_an_error(self):
        with mock.patch.dict(sys.modules, {"torch": None}):
            release_accelerator_cache()
