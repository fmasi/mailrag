"""Pick a torch device for FlagEmbedding, portable across mac/linux/CI."""

import gc
import os


def _has_cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


def _has_mps() -> bool:
    try:
        import torch

        return torch.backends.mps.is_available()
    except Exception:
        return False


def pick_device() -> str:
    """RAG_EMBED_DEVICE overrides; else cuda > mps > cpu."""
    forced = os.getenv("RAG_EMBED_DEVICE", "").strip().lower()
    if forced in {"cuda", "mps", "cpu"}:
        return forced
    if _has_cuda():
        return "cuda"
    if _has_mps():
        return "mps"
    return "cpu"


def release_accelerator_cache() -> None:
    """Hand memory freed by a dropped model back to the OS (best effort, never raises).

    Call it after the last reference to the model is gone: torch keeps freed
    MPS/CUDA blocks in its own cache until it is told to empty it, and the model
    can sit in a reference cycle until ``gc`` runs. Does nothing on a CPU-only host.
    """
    gc.collect()
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # pragma: no cover - torch absent or backend quirk
        pass
