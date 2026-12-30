"""Explore stage: cluster the corpus embeddings at thread granularity and rank
noise pockets without spending the LLM.

Vectors auto-resolve: reuse the profile's Qdrant collection if it exists, else
embed fresh with BGE-M3. Metadata + pass1 tags always come from loading the
selected .eml on disk.
"""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import numpy as np

from src.cluster.noise_pockets import (
    ClusterReport,
    ThreadMeta,
    cluster_threads,
    format_report,  # re-export for the CLI
)
from src.data.noise_filter import NoiseFilter
from src.data.threading import compute_thread_id
from src.ingest.embedder import BgeM3Embedder
from src.ingest.hybrid_qdrant import get_client
from src.ingest.local_source import resolve_index_files
from src.ingest.qdrant_vectors import read_thread_vectors
from src.pipeline import pass1

__all__ = ["aggregate_threads", "run", "format_report"]


def _thread_id(email) -> str:
    return compute_thread_id(
        getattr(email, "message_id", "") or "",
        getattr(email, "in_reply_to", "") or "",
        getattr(email, "references", "") or "",
        subject=getattr(email, "subject", "") or "",
    )


def _is_tagged(email) -> bool:
    return bool(getattr(email, "noise_candidate", False) or getattr(email, "is_bulk", False))


def aggregate_threads(emails) -> Tuple[List[ThreadMeta], Dict[str, List[int]]]:
    """Group tagged emails into per-thread metadata.

    Returns ``(metas, tid_to_indices)`` where ``metas[j].thread_id`` corresponds
    to a ``tid_to_indices`` key; the index lists point back into ``emails`` (used
    to mean-pool fresh per-email vectors)."""
    tid_to_idx: Dict[str, List[int]] = defaultdict(list)
    for i, e in enumerate(emails):
        tid_to_idx[_thread_id(e)].append(i)

    metas: List[ThreadMeta] = []
    for tid, idxs in tid_to_idx.items():
        members = [emails[i] for i in idxs]
        senders = [getattr(m, "sender", "") or "unknown" for m in members]
        sender_counts = Counter(senders)
        dominant, dom_count = sender_counts.most_common(1)[0]
        subjects, seen = [], set()
        for m in members:
            s = getattr(m, "subject", "") or ""
            if s and s not in seen:
                seen.add(s)
                subjects.append(s)
            if len(subjects) >= 3:
                break
        metas.append(
            ThreadMeta(
                thread_id=tid,
                n_emails=len(members),
                dominant_sender=dominant,
                top_sender_share=round(dom_count / len(members), 4),
                n_senders=len(sender_counts),
                tag_fraction=round(sum(_is_tagged(m) for m in members) / len(members), 4),
                sample_subjects=subjects or ["(no subject)"],
                # source_id is the .eml file path (source is just the loader type);
                # downstream judge/prune hash these paths, so they must be real files.
                paths=[getattr(m, "source_id", "") or "" for m in members],
            )
        )
    return metas, dict(tid_to_idx)


def _load_emails(paths):
    from src.data.loaders.mail_archive_x import MailArchiveXLoader

    return MailArchiveXLoader(eml_files=paths).load()


# Model batches per ``encode`` call when a scan is streamed. Each call repeats one
# batch (FlagEmbedding probes for a batch size that fits), so 32 costs about 3%.
_BATCHES_PER_WINDOW = 32

# Tokens of each body a scan looks at. The lengths that order the windows must be
# cut at the same point as the texts, so both calls below get this value.
_SCAN_MAX_LENGTH = 512


def _embed_bodies(embedder, bodies: List[str], batch_size: int) -> np.ndarray:
    """Dense vector per body, equal to one ``encode`` call over all of them.

    One call holds the tokens and the sparse weights of the whole mailbox, which a
    scan never uses. So encode a window at a time and keep only the dense vectors.

    A vector depends (in the last fp16 bits) on the padding of the batch it was
    computed in, and ``encode`` batches texts longest first. The windows therefore
    follow that same order over the whole mailbox, so that every batch holds the
    texts it would have held in the single call. The exception is a machine short of
    memory: FlagEmbedding then shrinks the batch, and it now decides that per window
    rather than once for the mailbox, so last-bit differences are possible there.
    """
    window = batch_size * _BATCHES_PER_WINDOW
    if len(bodies) <= window:
        dense, _ = embedder.encode(bodies, batch_size=batch_size, max_length=_SCAN_MAX_LENGTH)
        return np.asarray(dense)

    neg_lengths = -embedder.token_lengths(bodies, max_length=_SCAN_MAX_LENGTH)
    order = np.argsort(neg_lengths)
    out = None
    starts = range(0, len(bodies), window)
    for number, start in enumerate(starts, 1):
        print(f"scan: embedding window {number} of {len(starts)}", flush=True)
        rows = order[start : start + window]
        # ``encode`` sorts the window again, and argsort shuffles texts of equal
        # length. Place each text where that shuffle puts it back in ``order``.
        placed = np.empty_like(rows)
        placed[np.argsort(neg_lengths[rows])] = rows
        dense, _ = embedder.encode(
            [bodies[i] for i in placed], batch_size=batch_size, max_length=_SCAN_MAX_LENGTH
        )
        dense = np.asarray(dense)
        if out is None:
            out = np.empty((len(bodies), dense.shape[1]), dtype=dense.dtype)
        out[placed] = dense
    return out


def _fresh_thread_vectors(emails, tid_to_idx, *, batch_size=32) -> Dict[str, np.ndarray]:
    """Embed each email body once, then mean-pool per thread."""
    embedder = BgeM3Embedder(device="mps", use_fp16=True)
    bodies = [getattr(e, "body", "") or "" for e in emails]
    dense = _embed_bodies(embedder, bodies, batch_size)
    # Widen to float64 per thread, not for the whole mailbox at once.
    return {tid: dense[idxs].astype(float).mean(axis=0) for tid, idxs in tid_to_idx.items()}


def run(
    profile,
    *,
    json_path: str,
    clusters: int | None = None,
    seed: int = 11,
    limit: int | None = None,
    force_fresh: bool = False,
    qdrant_url: str | None = None,
    top: int = 15,
    profile_path: str = "",
) -> ClusterReport:
    """Resolve thread vectors (Qdrant-or-fresh), cluster, write JSON, return the
    report. ``profile_path`` is recorded in the JSON for provenance only."""
    kept, _ = resolve_index_files(profile.resolved_root(), profile.selection_rules, None)
    if limit:
        kept = kept[:limit]
    if not kept:
        raise ValueError("no files selected; check the profile's selection_rules")

    emails = _load_emails(kept)
    pass1.run(emails, NoiseFilter.from_project_rules())  # tags noise_candidate
    metas, tid_to_idx = aggregate_threads(emails)

    url = qdrant_url or getattr(profile, "qdrant_url", None) or "http://localhost:6333"
    vector_source = "fresh"
    tvecs: Dict[str, np.ndarray] = {}
    if not force_fresh:
        client = get_client(url)
        if client.collection_exists(profile.collection):
            tvecs = read_thread_vectors(client, profile.collection)
            vector_source = "qdrant"
    if vector_source == "fresh":
        tvecs = _fresh_thread_vectors(emails, tid_to_idx)
        # The model went out of scope with that call, but its memory stays cached
        # in this process, which `mailrag run` keeps for the hours of LLM steps
        # that follow. Give it back now.
        from src.ingest.device import release_accelerator_cache  # noqa: PLC0415

        release_accelerator_cache()

    # Align metas to the threads that actually have a vector (a built collection
    # may have dropped some at index time; fresh embed covers all).
    aligned = [(m, tvecs[m.thread_id]) for m in metas if m.thread_id in tvecs]
    if not aligned:
        raise ValueError("no thread vectors resolved")
    metas_v = [m for m, _ in aligned]
    matrix = np.array([v for _, v in aligned], dtype=float)
    del emails, tvecs, aligned  # the bodies and a second copy of the vectors

    report = cluster_threads(matrix, metas_v, k=clusters, seed=seed)
    report.vector_source = vector_source

    payload = report.to_json_dict(
        profile=profile_path, collection=profile.collection, vector_source=vector_source
    )
    os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
    with open(json_path, "w") as fh:
        json.dump(payload, fh, indent=2)
    return report
