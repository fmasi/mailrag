# src/query/hybrid.py
"""Build a LlamaIndex hybrid (dense+sparse RRF) searcher over an existing bge-m3
Qdrant collection, with an opt-in cross-encoder reranker.

Framework-native: QdrantVectorStore (hybrid) + node-postprocessor reranker. The
only custom pieces are the bge-m3 adapters (src/query/bge_m3_embedding.py) and the
RRF callback (src/query/fusion.py). FlagEmbedding/reranker imports are lazy so this
module imports cleanly in the unit-test env.
"""

from typing import List, Optional, Set

from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.qdrant import QdrantVectorStore

from src.query.bge_m3_embedding import (
    BgeM3LlamaIndexEmbedding,
    make_bge_m3_sparse_query_fn,
)
from src.query.fusion import reciprocal_rank_fusion
from src.query.summary_rerank import make_summary_reranker
from src.query.thread_expand import (
    ThreadContext,
    assemble_threads,
    build_thread_contexts,
    extract_thread_ids,
)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
NIM_RERANK_MODEL = "nvidia/rerank-qa-mistral-4b"  # the only hosted NVIDIA reranker
NIM_RERANK_BASE_URL = "https://ai.api.nvidia.com/v1"  # reranking is on a separate host


def _qdrant_client(qdrant_url=None):
    """Construct a Qdrant client via the shared seam (``src/config/qdrant.py``).

    ``qdrant_url`` is an explicit override (e.g. from a corpus profile) that takes
    precedence over the environment, so the host CLI can target ``localhost`` without
    inheriting a container-oriented ``QDRANT_URL`` from ``.env`` (issue #29). When
    unset, the seam falls back to ``$QDRANT_URL`` (required) plus the optional
    ``$QDRANT_API_KEY`` / ``$QDRANT_PREFER_GRPC``.

    The seam is lean (stdlib + a lazy ``qdrant_client`` import), so importing it keeps
    this offline query path free of the heavy llama-index integrations.
    """
    from src.config.qdrant import get_qdrant_client

    return get_qdrant_client(url=qdrant_url)


def _make_reranker(model: str = DEFAULT_RERANK_MODEL, top_n: int = 5, use_fp16: bool = True):
    """Lazy-construct the cross-encoder reranker (heavy deps; patchable in tests)."""
    from llama_index.postprocessor.flag_embedding_reranker import FlagEmbeddingReranker

    return FlagEmbeddingReranker(model=model, top_n=top_n, use_fp16=use_fp16)


def make_nim_reranker(
    model: str = NIM_RERANK_MODEL, top_n: int = 5, api_key=None, base_url: str = NIM_RERANK_BASE_URL
):
    """Lazy-construct the NVIDIA reranking-NIM node-postprocessor.

    The only hosted NVIDIA reranker is ``rerank-qa-mistral-4b`` on the separate
    ``ai.api.nvidia.com`` host (the integrate endpoint exposes no reranker). Reads
    the key from ``NVIDIA_API_KEY`` when not passed. Patchable in tests.
    """
    import os

    from llama_index.postprocessor.nvidia_rerank import NVIDIARerank

    key = api_key or os.environ.get("NVIDIA_API_KEY")
    return NVIDIARerank(model=model, base_url=base_url, api_key=key, top_n=top_n)


# How many chunks a date-filtered search fetches before judging attachment chunks.
FILTERED_FETCH = 200


def _date_condition(since: Optional[str], before: Optional[str]):
    from qdrant_client import models

    return models.FieldCondition(
        key="date", range=models.DatetimeRange(gte=since or None, lt=before or None)
    )


def date_range_filter(since: Optional[str], before: Optional[str]):
    """Chunks dated in the window (``since`` inclusive, ``before`` exclusive) or undated.

    Works on the existing keyword-indexed ``date`` field (Qdrant parses the string),
    so no collection needs re-indexing. A date without an offset counts as UTC, and
    one dated "unknown" never matches. Attachment chunks have no ``date`` at all;
    :class:`HybridSearcher` judges those by their parent email.
    """
    if not since and not before:
        return None
    from qdrant_client import models

    return models.Filter(
        should=[
            _date_condition(since, before),
            models.IsEmptyCondition(is_empty=models.PayloadField(key="date")),
        ]
    )


class HybridSearcher:
    """Runs the retriever, then (optionally) the reranker postprocessor."""

    def __init__(
        self,
        retriever,
        reranker=None,
        *,
        client=None,
        collection=None,
        make_retriever=None,
        default_pool=20,
    ):
        self._retriever = retriever
        self._make_retriever = make_retriever
        self._default_pool = default_pool
        self._reranker = reranker
        self._client = client
        self._collection = collection

    def search(
        self,
        query: str,
        *,
        pool: Optional[int] = None,
        since: Optional[str] = None,
        before: Optional[str] = None,
    ) -> List:
        """Retrieve chunks. ``pool``, ``since`` and ``before`` apply to this call only."""
        dated = bool(since or before)
        if (pool is not None or dated) and self._make_retriever is None:
            raise ValueError("this searcher cannot change its pool or filter by date")
        if dated:
            # Attachment chunks carry no date of their own, so the filter lets every
            # undated chunk through and the parent email's date decides below. Fetch
            # wide first: the ones dropped must not eat the pool.
            wanted = pool or self._default_pool
            retriever = self._make_retriever(
                max(wanted, FILTERED_FETCH), date_range_filter(since, before)
            )
            nodes = self._within_email_dates(retriever.retrieve(query), since, before)[:wanted]
        elif pool is not None:
            nodes = self._make_retriever(pool).retrieve(query)
        else:
            nodes = self._retriever.retrieve(query)
        if self._reranker is not None:
            nodes = self._reranker.postprocess_nodes(nodes, query_str=query)
        return nodes

    def _within_email_dates(self, nodes: List, since, before) -> List:
        """Drop undated chunks whose own email is not dated within the window."""
        parents = {
            n.node.metadata.get("message_key") for n in nodes if not n.node.metadata.get("date")
        }
        parents.discard(None)
        in_window: Set[str] = set()
        if parents:
            from qdrant_client import models

            wanted = models.Filter(
                must=[
                    models.FieldCondition(
                        key="message_key", match=models.MatchAny(any=sorted(parents))
                    ),
                    _date_condition(since, before),
                ]
            )
            offset = None
            while True:
                points, offset = self._client.scroll(
                    self._collection,
                    scroll_filter=wanted,
                    limit=1000,
                    offset=offset,
                    with_payload=["message_key"],
                    with_vectors=False,
                )
                in_window.update(p.payload.get("message_key") for p in points)
                if offset is None:
                    break
        return [
            n
            for n in nodes
            if n.node.metadata.get("date") or n.node.metadata.get("message_key") in in_window
        ]

    def search_threads(self, query: str, **search_options) -> List[ThreadContext]:
        """Search, then expand the hits into attributed ThreadContexts."""
        if self._client is None or self._collection is None:
            raise ValueError("search_threads requires a Qdrant client and collection")
        nodes = self.search(query, **search_options)
        return assemble_threads(nodes, self._client, self._collection)

    def search_thread_ids(self, query: str, **search_options) -> List[str]:
        """The hits' thread ids in rank order, without assembling any thread."""
        return extract_thread_ids(self.search(query, **search_options))

    def threads_by_ids(self, thread_ids: List[str]) -> List[ThreadContext]:
        """Assemble exactly these threads, in this order (a key lookup, not a search)."""
        if self._client is None or self._collection is None:
            raise ValueError("threads_by_ids requires a Qdrant client and collection")
        return build_thread_contexts(self._client, self._collection, list(thread_ids))

    def thread_by_id(self, thread_id: str) -> Optional[ThreadContext]:
        """Fetch one thread by exact id, or ``None`` if it is not in the corpus.

        A key lookup, not a search: the id goes to Qdrant as a payload filter,
        so the result does not depend on whether the id happens to embed near
        its own thread. Deliberately independent of the retrieval ``mode`` this
        searcher was built with — a key fetch has no ranking to vary.

        Exists because resolving a known thread_id by re-running retrieval with
        it as the query succeeded only ~25% of the time (issue #109).
        """
        if self._client is None or self._collection is None:
            raise ValueError("thread_by_id requires a Qdrant client and collection")
        contexts = build_thread_contexts(self._client, self._collection, [thread_id])
        return contexts[0] if contexts else None


def build_hybrid_searcher(
    collection: str,
    *,
    client=None,
    qdrant_url=None,
    embedder=None,
    mode: str = "hybrid",
    rerank: bool = False,
    rerank_with_summary: bool = False,
    reranker=None,
    fusion_fn=None,
    dense_top_k: int = 20,
    sparse_top_k: int = 20,
    top_n: int = 5,
) -> HybridSearcher:
    """Wire a HybridSearcher over an existing bge-m3 collection.

    mode="dense" -> dense-only baseline; mode="sparse" -> sparse-only; mode="hybrid" -> dense+sparse RRF.
    rerank=True attaches the cross-encoder reranker (top_n results).
    rerank_with_summary=True scores the cross-encoder on summary+body (takes precedence over rerank).
    fusion_fn overrides the hybrid fusion callback (default RRF; see make_rank_fusion).
    `client`/`embedder` are injectable for testing; built lazily otherwise.
    `qdrant_url` overrides where the lazily-built client connects (profile-driven,
    defaults to the environment); ignored when `client` is injected.
    """
    if client is None:
        client = _qdrant_client(qdrant_url)
    if embedder is None:
        from src.ingest.embedder import BgeM3Embedder

        embedder = BgeM3Embedder()

    # One bge-m3 sparse encoder for both query AND doc roles. We never index docs via
    # this query path, but QdrantVectorStore's constructor eagerly builds a *default*
    # sparse_doc_fn (fastembed/SPLADE) when one isn't supplied — which both pulls an
    # unwanted dep and would be the wrong vocabulary. Passing our bge-m3 fn avoids that.
    sparse_fn = make_bge_m3_sparse_query_fn(embedder)
    if fusion_fn is None:
        fusion_fn = reciprocal_rank_fusion
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection,
        enable_hybrid=True,
        dense_vector_name=DENSE_VECTOR_NAME,
        sparse_vector_name=SPARSE_VECTOR_NAME,
        sparse_query_fn=sparse_fn,
        sparse_doc_fn=sparse_fn,
        hybrid_fusion_fn=fusion_fn,
    )
    index = VectorStoreIndex.from_vector_store(
        vector_store, embed_model=BgeM3LlamaIndexEmbedding(embedder=embedder)
    )
    query_mode = {"hybrid": "hybrid", "sparse": "sparse"}.get(mode, "default")

    def make_retriever(pool: Optional[int] = None, qdrant_filter=None):
        # sparse_top_k is forwarded in both modes; LlamaIndex ignores it in "default" (dense) mode.
        extra = {}
        if qdrant_filter is not None:
            extra["vector_store_kwargs"] = {"qdrant_filters": qdrant_filter}
        return index.as_retriever(
            vector_store_query_mode=query_mode,
            similarity_top_k=pool or dense_top_k,
            sparse_top_k=pool or sparse_top_k,
            **extra,
        )

    retriever = make_retriever()
    # An explicitly injected reranker (e.g. the NIM reranker) wins over the flags,
    # so a benchmark can hold ONE reranker constant across arms.
    if reranker is None:
        if rerank_with_summary:
            reranker = make_summary_reranker(top_n=top_n)
        elif rerank:
            reranker = _make_reranker(top_n=top_n)
    return HybridSearcher(
        retriever,
        reranker,
        client=client,
        collection=collection,
        make_retriever=make_retriever,
        default_pool=dense_top_k,
    )


def build_dense_searcher(
    collection: str,
    *,
    embed_model,
    client=None,
    qdrant_url=None,
    reranker=None,
    dense_top_k: int = 20,
) -> HybridSearcher:
    """Searcher over a DENSE-ONLY collection (e.g. a NIM-embedded collection).

    No sparse leg, no fusion — the C (NVIDIA-native) counterpart to
    ``build_hybrid_searcher``. ``embed_model`` is a LlamaIndex embedding used for the
    query vector (e.g. ``NVIDIAEmbedding`` for the e5 NIM). ``reranker`` is an optional
    node-postprocessor (e.g. ``make_nim_reranker()``); when None, retrieval is
    dense-only with no rerank. ``client``/``qdrant_url`` mirror the hybrid builder.
    """
    if client is None:
        client = _qdrant_client(qdrant_url)
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection,
        dense_vector_name=DENSE_VECTOR_NAME,
    )
    index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)
    retriever = index.as_retriever(similarity_top_k=dense_top_k)
    return HybridSearcher(retriever, reranker, client=client, collection=collection)
