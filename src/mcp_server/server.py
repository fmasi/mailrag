"""Stdio MCP server over the mailrag email-RAG QUERY/read surface.

A single, **multi-collection** server. Every tool is a thin wrapper over the
*existing* retrieval stack / attachment store — nothing about ranking, fusion,
answering or extraction is reimplemented here:

* ``list_collections()`` — discover the indexed corpora by asking Qdrant, marking
  which one is the resolved default.
* ``search_email(query, collection, top_k, mode)`` — hybrid (dense+sparse RRF),
  dense-only or sparse-only retrieval expanded into attributed email threads
  (``HybridSearcher.search_threads``). Returns ranked threads as JSON (no LLM).
* ``answer_question(query, collection, k)`` — the full RAG answer path: retrieve
  threads then ground an answer over the top-``k`` (``answer_from_threads``, one
  LLM call).
* ``list_attachments(thread_id, message_id, collection)`` — parity with the CLI
  ``attachments list``: the attachment rows for a thread or message.
* ``get_attachment(sha256, ocr)`` — parity with ``attachments get --text``: the
  EXTRACTED TEXT (+ metadata) for one attachment. Never returns raw bytes.

Every query tool takes an OPTIONAL ``collection`` so one running server can serve
any indexed corpus; searchers are cached per ``(collection, url, mode)``.

Configuration mirrors the CLI ``mailrag ask`` path:

* Collection — ``collection`` arg > the server's ``--collection`` > ``MAILRAG_COLLECTION`` env > the most recent
  onboarding manifest (``latest_manifest_collection``). A clear error is raised
  when neither is available, so the server never crashes on a missing corpus.
* Qdrant URL — ``MAILRAG_QDRANT_URL`` (a dedicated override that wins so the
  container-oriented ``QDRANT_URL`` from ``.env`` is not inherited on the host,
  the issue-#29 gotcha), else ``QDRANT_URL``, else ``http://localhost:6333``.
* Attachment store — ``RAG_ATTACH_STORE`` env, else ``~/.mailrag/attachments``.

The LLM used by ``answer_question`` is the unified ``Settings.llm`` stack
configured through the usual ``RAG_*`` env vars (see ``src.llm.client``).
"""

from __future__ import annotations

import contextvars
import functools
import logging
import os
import re
import threading
import time
from contextlib import contextmanager
from datetime import date
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.attachments.location import (  # noqa: F401 — re-exported: the public names live here
    DEFAULT_ATTACH_STORE,
    resolve_attach_store,
)
from src.attachments.location import safe_dirname as _safe_dirname  # noqa: F401
from src.attachments.store import AttachmentStore
from src.data.threading import normalize_message_id
from src.llm.answer import answer_from_threads
from src.mcp_server import usage
from src.mcp_server.embedder_pool import get_shared_embedder
from src.mcp_server.grep import grep_email as _grep_email
from src.mcp_server.limits import GREP_SLOTS, LLM_SLOTS, OCR_SLOTS, hold, limited
from src.onboard import latest_manifest_collection
from src.query.hybrid import build_hybrid_searcher
from src.untrusted import SERVER_INSTRUCTIONS, Rule, fence_enabled, seal

log = logging.getLogger(__name__)

SERVER_NAME = "mailrag"
DEFAULT_QDRANT_URL = "http://localhost:6333"
VALID_MODES = ("hybrid", "dense", "sparse")

# search_email output bounding (issue #84): default to a compact snippet window
# around the query match plus metadata, never the full thread body. A hard cap
# guarantees a single call can never emit an unbounded payload.
DEFAULT_SEARCH_MAX_CHARS = 500
HARD_SEARCH_MAX_CHARS = 4000

# Cache built searchers by (collection, qdrant_url, mode) so repeated tool calls
# in one server session reuse the same Qdrant client / index wiring.
_SEARCHER_CACHE: dict = {}
# Guards check-then-build in get_searcher: several sessions can now call into one
# process at once (the shared daemon), and two builds of the same key would waste
# a Qdrant client each.
_SEARCHER_LOCK = threading.Lock()


# The default collection of the session whose tool call is running. A context
# variable rather than an env var: the env is shared by everything in the process,
# so a server shared between sessions (one default each) would leak one session's
# default into another's calls. Set per call by ``_session_scoped``.
_SESSION_DEFAULT: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "mailrag_session_default_collection", default=None
)


def _session_scoped(default_collection: Optional[str]) -> Callable:
    """Decorator factory: run a tool with ``default_collection`` as the session default.

    ``None`` leaves the function untouched. The value is set around the call and
    restored after, so concurrent calls from different sessions never see each
    other's default. ``functools.wraps`` keeps the signature and docstring the
    SDK builds the tool schema from.
    """

    def decorate(fn: Callable) -> Callable:
        if not default_collection:
            return fn

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            token = _SESSION_DEFAULT.set(default_collection)
            try:
                return fn(*args, **kwargs)
            finally:
                _SESSION_DEFAULT.reset(token)

        return wrapper

    return decorate


def resolve_collection(collection: Optional[str] = None) -> str:
    """Resolve the collection to query.

    Precedence: explicit arg > the session default (``--collection``) >
    ``$MAILRAG_COLLECTION`` > the single corpus on
    this machine.

    There is deliberately **no silent fallback when more than one corpus
    exists**. The old behaviour picked whichever onboarding manifest was written
    last, which is fine with one corpus and dangerous with several: an agent
    researching work would be answered from personal mail with nothing said. So
    ambiguity refuses and names the options — the caller then chooses once, and
    passes it on every call. Asking for two corpora deliberately is still fine;
    being given one by accident is not.
    """
    coll = collection or _SESSION_DEFAULT.get() or os.environ.get("MAILRAG_COLLECTION")
    if coll:
        return coll

    try:
        from src.mcp_server.scoping import collection_profiles

        known = sorted(collection_profiles())
    except Exception:
        known = []

    if len(known) == 1:
        return known[0]
    if len(known) > 1:
        raise ValueError(
            "more than one corpus is configured on this machine "
            f"({', '.join(known)}), so there is no safe default: answering from "
            "the wrong one would mix corpora silently. Pass `collection` "
            "explicitly, or set MAILRAG_COLLECTION. Use list_collections() to see "
            "what is indexed."
        )

    coll = latest_manifest_collection()
    if not coll:
        raise ValueError(
            "no email collection configured: set MAILRAG_COLLECTION or run "
            "`mailrag onboard` first to build one"
        )
    return coll


def resolve_qdrant_url(qdrant_url: Optional[str] = None) -> str:
    """Resolve the Qdrant URL.

    Precedence: explicit arg > ``$MAILRAG_QDRANT_URL`` > ``$QDRANT_URL`` >
    ``http://localhost:6333``. ``MAILRAG_QDRANT_URL`` exists so a host-side MCP
    server can target ``localhost`` without inheriting a container-oriented
    ``QDRANT_URL`` from ``.env`` (issue #29).
    """
    return (
        qdrant_url
        or os.environ.get("MAILRAG_QDRANT_URL")
        or os.environ.get("QDRANT_URL")
        or DEFAULT_QDRANT_URL
    ).strip() or DEFAULT_QDRANT_URL


def _attachment_collection(collection: Optional[str]) -> str:
    """The collection whose attachment store to use, or a clear refusal.

    Attachments cannot be served corpus-agnostically any more: the stores are
    separate directories, so "which corpus" is part of the question, not a
    label. Refusing beats guessing — guessing here means reading someone's
    personal mail while they believe they are querying work.
    """
    try:
        return resolve_collection(collection)
    except ValueError as exc:
        raise ValueError(
            "attachment lookups need a collection: attachment stores are separate "
            "per corpus, so there is no corpus-wide default to fall back on. Pass "
            f"`collection`, or set MAILRAG_COLLECTION. ({exc})"
        ) from None


def assert_no_legacy_shared_store(root: Optional[str] = None) -> None:
    """Refuse to run against a pre-split shared store.

    A flat ``index.db`` at the root predates the split and holds every corpus in
    one index. Reusing it for a single collection is exactly the leak this
    removes, and it cannot be split after the fact — rows record the file they
    came from, not the collection they were indexed into. So say so, and let the
    (cheap) per-collection rebuild happen.
    """
    base = root or os.environ.get("RAG_ATTACH_STORE") or DEFAULT_ATTACH_STORE
    legacy = os.path.join(os.path.expanduser(base), "index.db")
    if os.path.exists(legacy):
        raise ValueError(
            f"found a pre-split shared attachment store at {legacy!r}, which mixes every "
            "corpus in one index. Attachment stores are now per-collection. Rebuild each "
            "corpus with `mailrag attachments build --profile <corpus.profile.json>` "
            "(minutes), then remove the old index.db and blobs/."
        )


def get_searcher(
    collection: Optional[str] = None,
    qdrant_url: Optional[str] = None,
    mode: str = "hybrid",
    *,
    factory=build_hybrid_searcher,
):
    """Build (and cache) a searcher for the resolved collection/URL/mode.

    ``mode`` selects the retrieval leg: ``hybrid`` (dense+sparse RRF, default),
    ``dense`` (dense-only) or ``sparse`` (sparse-only) — all natively supported by
    ``build_hybrid_searcher``. ``factory`` is injectable for tests so no live
    Qdrant is needed. Searchers are cached per ``(collection, url, mode)``.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    coll = resolve_collection(collection)
    url = resolve_qdrant_url(qdrant_url)
    key = (coll, url, mode)
    searcher = _SEARCHER_CACHE.get(key)  # cached keys never wait behind a slow build
    if searcher is None:
        with _SEARCHER_LOCK:
            searcher = _SEARCHER_CACHE.get(key)
            if searcher is None:
                # One lazily loaded bge-m3 for the whole process: a searcher per
                # (collection, mode) used to load its own ~1.1 GB copy of the weights.
                searcher = factory(coll, mode=mode, qdrant_url=url, embedder=get_shared_embedder())
                _SEARCHER_CACHE[key] = searcher
    return searcher


def _thread_snippet(text: str, query: str, max_chars: int) -> str:
    """A bounded window of ``text`` centred on the first ``query`` term hit.

    Keeps the payload small (issue #84): when ``text`` fits within ``max_chars``
    it is returned whole; otherwise a ``max_chars``-wide window is centred on the
    earliest matching query token (falling back to the head of the text when no
    token matches), with ``…`` markers where content was elided.
    """
    text = text or ""
    if len(text) <= max_chars:
        return text
    # Find the earliest position any query token appears (case-insensitive).
    lowered = text.lower()
    best = -1
    for token in {t for t in query.lower().split() if len(t) >= 3}:
        pos = lowered.find(token)
        if pos != -1 and (best == -1 or pos < best):
            best = pos
    if best == -1:
        window = text[:max_chars]
        return window + "…"
    start = max(0, best - max_chars // 2)
    end = start + max_chars
    return ("…" if start else "") + text[start:end] + ("…" if end < len(text) else "")


@contextmanager
def _attachment_store(collection: Optional[str] = None):
    """Yield an AttachmentStore for the duration of one tool call, or ``None``.

    Never raises: retrieval must keep working when the attachment store is
    absent, just without attachment names. A failure to open is still logged
    (rather than silently swallowed) so it is visible in server logs even
    though it never reaches the caller — the caller only sees the absence of
    ``attachment_names``, which is indistinguishable, by design, from a corpus
    that was simply never ingested. The log line is how "genuinely none" and
    "the store failed to open" are told apart after the fact.
    """
    store = None
    try:
        store = AttachmentStore(resolve_attach_store(collection=collection))
    except Exception:
        log.warning(
            "attachment store failed to open for collection=%r; continuing "
            "without attachment names",
            collection,
            exc_info=True,
        )
    try:
        yield store
    finally:
        if store is not None:
            try:
                store.close()
            except Exception:
                pass


def _attachment_names(ctx, store=None) -> Optional[List[str]]:
    """Real attachment filenames for a thread, or ``None`` when unknowable.

    ``None`` — which callers render as an ABSENT key, never an empty list — is
    the important case. This field used to read ``attachment_names`` off the
    email objects, which never carry it: the indexed payload has a singular
    ``attachment_name`` on attachment chunks only. So it was ``[]`` on every hit
    of every query, forever.

    That is worse than having no field. An agent builds its model of a corpus
    from what search returns, and a field that is always empty does not read as
    "not populated", it reads as "this corpus has no attachments" — which is a
    confident negative, stated on every result, that stops anyone opening the
    attachment tools at all. It cost a real session exactly that (field report,
    2026-08-20). Absence and not-looked-at must not share a representation; this
    is the same defect as the unbounded grep scan, wearing different clothes.

    So: names when the store can answer, and no field at all when it cannot.

    ``store=None`` means the caller's collection-scoped store is unavailable —
    either ``_attachment_store()`` failed to open it (already logged there) or
    no collection could be resolved to scope a lookup with in the first place.
    Either way this must NOT fall back to the plain, unscoped default store:
    that store belongs to no particular collection, may hold a different
    corpus (or a stale pre-split legacy store) entirely, and returning its
    names under a result labeled with a specific ``collection`` would be a
    cross-corpus data leak — exactly what per-collection store separation
    exists to prevent. So ``store=None`` means ``None`` out, unconditionally.
    """
    if store is None:
        return None
    try:
        gap = store.build_gap()
        if gap == "empty":
            return None  # never ingested — say nothing rather than say "none"
        message_ids = [getattr(e, "message_id", "") for e in getattr(ctx, "emails", []) or []]
        names = store.names_for(thread_id=getattr(ctx, "thread_id", None), message_ids=message_ids)
        # A sync-only store knows about recent mail. What it holds is worth
        # naming; an empty answer from it is not a claim it can make.
        return names if (names or gap is None) else None
    except Exception:
        # The attachment store is an optional companion to retrieval; search must
        # keep working when it is missing, just without this field.
        return None


# The pool build_hybrid_searcher retrieves before grouping into threads (pinned by a test).
CANDIDATE_CHUNKS = 20
# The pool used once a caller asks for more threads than the first sample holds.
MAX_CANDIDATE_CHUNKS = 200
DEFAULT_SEARCH_TOP_K = 5
# Threads one call can return, so the output stays bounded now the pool can widen.
HARD_SEARCH_TOP_K = 50
SEARCH_NOTE = (
    "Ranked sample, not a complete list: a thread missing here may still exist. "
    "Use grep_email for an exact name, number or address."
)
_ISO_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _date_window(since: Optional[str], before: Optional[str]) -> Dict[str, str]:
    """Validate the date bounds; return the ones given, as search keyword arguments."""
    window = {}
    for name, value in (("since", since), ("before", before)):
        if value is None or value == "":
            continue
        try:
            if not _ISO_DAY.fullmatch(value):
                raise ValueError
            date.fromisoformat(value)
        except ValueError:
            raise ValueError(f"{name} must be a date as YYYY-MM-DD, got {value!r}") from None
        window[name] = value
    if len(window) == 2 and window["since"] >= window["before"]:
        raise ValueError("since must be earlier than before (before is exclusive)")
    return window


def _thread_meta(ctx, store=None) -> Dict[str, Any]:
    """Envelope metadata for a thread's constituent emails (bounded output).

    Surfaces subject/date/from/to/message-id and attachment filenames so an
    agent can decide whether to pull the full body via ``get_thread`` — without
    the tool ever emitting the whole thread text by default (issue #84).
    """
    emails = list(getattr(ctx, "emails", []) or [])
    first = emails[0] if emails else None
    last = emails[-1] if emails else None
    meta: Dict[str, Any] = {
        "date": getattr(first, "date", "") if first else "",
        "last_date": getattr(last, "date", "") if last else "",
        "from": getattr(first, "sender", "") if first else "",
        "to": getattr(first, "to", "") if first else "",
        "message_ids": [getattr(e, "message_id", "") for e in emails],
    }
    names = _attachment_names(ctx, store=store)
    if names is not None:
        meta["attachment_names"] = names
    return meta


def _thread_to_dict(
    ctx,
    query: str = "",
    max_chars: int = DEFAULT_SEARCH_MAX_CHARS,
    store=None,
    collection: Optional[str] = None,
) -> Dict[str, Any]:
    """Serialize a ``ThreadContext`` into a **bounded** JSON result row.

    Returns a snippet window (``snippet``) plus metadata instead of the full
    thread body (issue #84). The full body is available on request via
    ``get_thread(thread_id, ...)`` / ``search_email(..., full=True)``.
    """
    row = {
        "thread_id": ctx.thread_id,
        "subject": ctx.subject,
        "num_emails": len(ctx.emails),
        "snippet": _thread_snippet(ctx.text, query, max_chars),
    }
    if collection:
        # Every result says which corpus answered it. Cross-corpus bleed is then
        # visible in the output rather than inferred from what a caller assumes
        # the default was — the same reason `complete` and `text_coverage` exist.
        row["collection"] = collection
    row.update(_thread_meta(ctx, store=store))
    return row


def _thread_to_full_dict(ctx, store=None, collection: Optional[str] = None) -> Dict[str, Any]:
    """Serialize a ``ThreadContext`` with the **full** thread text (opt-in path)."""
    row = {
        "thread_id": ctx.thread_id,
        "subject": ctx.subject,
        "num_emails": len(ctx.emails),
        "text": ctx.text,
    }
    if collection:
        row["collection"] = collection
    row.update(_thread_meta(ctx, store=store))
    return row


def list_collections(qdrant_url: Optional[str] = None, *, client=None) -> List[Dict[str, Any]]:
    """List the indexed corpora available on the resolved Qdrant instance.

    Asks Qdrant (``get_collections``) for every collection name and, for each,
    reports a cheap ``points_count`` when available (``None`` if that per-collection
    call fails). ``is_default`` marks the collection a call without ``collection``
    would use (:func:`resolve_collection`). With several corpora configured and no
    ``--collection`` or ``$MAILRAG_COLLECTION`` there is no default, and no row is flagged.

    ``client`` is injectable for tests. Raises ``ValueError`` with a clear message
    when Qdrant is unreachable, rather than crashing.
    """
    url = resolve_qdrant_url(qdrant_url)
    if client is None:
        from src.config.qdrant import get_qdrant_client

        try:
            client = get_qdrant_client(url=url)
        except Exception as exc:  # pragma: no cover - exercised via injected client
            raise ValueError(f"cannot reach Qdrant at {url}: {exc}") from exc
    try:
        collections = client.get_collections().collections
    except Exception as exc:
        raise ValueError(f"cannot list collections from Qdrant at {url}: {exc}") from exc

    # Flag only the default the other tools would really use. With several
    # corpora configured, resolve_collection refuses to guess, so there is no
    # default; flagging the latest manifest anyway sent agents to the wrong one.
    try:
        default: Optional[str] = resolve_collection(None)
    except Exception:
        default = None

    rows: List[Dict[str, Any]] = []
    for desc in collections:
        name = desc.name
        points: Optional[int] = None
        try:
            points = client.get_collection(name).points_count
        except Exception:
            points = None
        rows.append({"name": name, "points_count": points, "is_default": name == default})
    return rows


def _search(
    query: str,
    collection: Optional[str] = None,
    top_k: int = 5,
    mode: str = "hybrid",
    max_chars: int = DEFAULT_SEARCH_MAX_CHARS,
    full: bool = False,
    *,
    since: Optional[str] = None,
    before: Optional[str] = None,
    offset: int = 0,
    searcher=None,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """The rows of :func:`search_envelope`: threads most relevant to ``query``.

    Runs retrieval (``mode``: ``hybrid``/``dense``/``sparse``) and expands the hits
    into attributed threads, returning up to ``top_k`` **bounded** rows. Each row
    carries a ``snippet`` window (± context centred on the query match, capped by
    ``max_chars``) plus metadata — subject, date, from, to, message-ids and
    attachment names — instead of the full thread body (issue #84).

    Set ``full=True`` (or call ``get_thread``) to retrieve the whole thread text
    when you actually need it. ``max_chars`` is clamped to ``[1, {hard}]`` so a
    single call can never emit an unbounded payload.

    ``collection`` selects the corpus (defaults to the resolved collection).
    ``searcher`` is injectable for tests. Raises ``ValueError`` on invalid input or
    an unconfigured corpus.
    """.replace("{hard}", str(HARD_SEARCH_MAX_CHARS))
    if not query or not query.strip():
        raise ValueError("query must be a non-empty string")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    max_chars = min(max_chars, HARD_SEARCH_MAX_CHARS)
    top_k = min(top_k, HARD_SEARCH_TOP_K)
    if offset < 0:
        raise ValueError("offset must be >= 0")
    dates = _date_window(since, before)
    searcher = searcher or get_searcher(collection, mode=mode)
    # Resolve once so the attachment lookup is scoped to the SAME corpus that
    # was searched, never to whatever the server's default happens to be.
    resolved_collection: Optional[str]
    try:
        resolved_collection = resolve_collection(collection)
    except Exception:
        # Search must still work without a resolvable collection; it just cannot
        # scope an attachment lookup, so it will report no attachment names.
        resolved_collection = collection
    pool = CANDIDATE_CHUNKS
    # A default search is one retrieval; only paging or a larger top_k asks for more.
    if not offset and top_k <= DEFAULT_SEARCH_TOP_K:
        contexts = list(searcher.search_threads(query, **dates))
        page, in_sample = contexts[:top_k], len(contexts)
    else:
        ids = searcher.search_thread_ids(query, **dates)
        if offset + top_k > len(ids):
            # Past the first sample: append what a wider pool adds. The first sample
            # keeps its order in front, so pages never overlap or skip.
            pool = MAX_CANDIDATE_CHUNKS
            wider = searcher.search_thread_ids(query, pool=pool, **dates)
            seen = set(ids)
            ids += [t for t in wider if t not in seen]
        # Assemble only the page: a wide sample can hold hundreds of threads.
        page, in_sample = searcher.threads_by_ids(ids[offset : offset + top_k]), len(ids)
    # One store handle for the whole result set: attachment names are a per-hit
    # lookup, and opening a connection per row would make a 5-hit search pay for
    # five of them.
    with _attachment_store(resolved_collection) as store:
        if full:
            rows = [
                _thread_to_full_dict(c, store=store, collection=resolved_collection) for c in page
            ]
        else:
            rows = [
                _thread_to_dict(
                    c,
                    query=query,
                    max_chars=max_chars,
                    store=store,
                    collection=resolved_collection,
                )
                for c in page
            ]
    return rows, in_sample, pool


def search_email(
    query: str,
    collection: Optional[str] = None,
    top_k: int = 5,
    mode: str = "hybrid",
    max_chars: int = DEFAULT_SEARCH_MAX_CHARS,
    full: bool = False,
    *,
    since: Optional[str] = None,
    before: Optional[str] = None,
    offset: int = 0,
    searcher=None,
) -> List[Dict[str, Any]]:
    """The result rows alone; the MCP tool returns :func:`search_envelope`."""
    rows, _, _ = _search(
        query,
        collection,
        top_k,
        mode,
        max_chars,
        full,
        since=since,
        before=before,
        offset=offset,
        searcher=searcher,
    )
    return rows


def _day(value: Any) -> Optional[str]:
    """The ``YYYY-MM-DD`` prefix of a date string, or None if it has none."""
    found = _ISO_DAY.match(value) if isinstance(value, str) else None
    return found.group(0) if found else None


def search_envelope(
    query: str,
    collection: Optional[str] = None,
    top_k: int = 5,
    mode: str = "hybrid",
    max_chars: int = DEFAULT_SEARCH_MAX_CHARS,
    full: bool = False,
    *,
    since: Optional[str] = None,
    before: Optional[str] = None,
    offset: int = 0,
    searcher=None,
) -> Dict[str, Any]:
    """Search, and say how partial the answer is.

    ``{results, returned, threads_in_sample, candidate_chunks, offset, next_offset,
    exhaustive, oldest_date, newest_date, note}``. ``threads_in_sample`` above ``returned``
    means ``top_k`` trimmed threads off. ``exhaustive`` is always false. The dates
    span the returned rows only and are None when no row has a readable date.
    """
    rows, in_sample, pool = _search(
        query,
        collection,
        top_k,
        mode,
        max_chars,
        full,
        since=since,
        before=before,
        offset=offset,
        searcher=searcher,
    )
    end = offset + len(rows)
    more = bool(rows) and (end < in_sample or pool < MAX_CANDIDATE_CHUNKS)
    days = [d for r in rows for d in (_day(r.get("date")), _day(r.get("last_date"))) if d]
    return {
        "results": rows,
        "returned": len(rows),
        "threads_in_sample": in_sample,
        "candidate_chunks": pool,
        "offset": offset,
        "next_offset": end if more else None,
        "exhaustive": False,
        "oldest_date": min(days, default=None),
        "newest_date": max(days, default=None),
        "note": SEARCH_NOTE,
    }


def get_thread(
    thread_id: str,
    collection: Optional[str] = None,
    mode: str = "hybrid",
    *,
    searcher=None,
) -> Dict[str, Any]:
    """Fetch the **full** text of a single thread by ``thread_id`` (opt-in).

    The full-body companion to the bounded ``search_email`` (issue #84): given a
    ``thread_id`` returned by ``search_email``, return that thread's complete
    attributed text plus metadata.

    Resolution is an exact **key lookup** against the ``thread_id`` payload
    field, not a search. It used to re-run retrieval with the thread_id as the
    query and scan the hits for a matching id, which meant a successful lookup
    depended on an opaque message-id embedding near its own thread — it
    resolved only ~25% of the ids ``search_email`` had just returned (#109).

    ``mode`` is accepted for backward compatibility but no longer influences the
    result: a key fetch has no ranking to vary. It still selects which cached
    searcher is used, and all of them share one Qdrant client and collection.

    ``searcher`` is injectable for tests. Raises ``ValueError`` on a blank id, an
    unknown thread, or an unconfigured corpus.
    """
    # Normalise BEFORE validating, so the guards see the canonical form. Stored
    # thread_ids carry no angle brackets, but message_id does (`<abc@host>` vs
    # `abc@host`) and callers hand us ids from both fields, so normalise rather
    # than fail an otherwise-correct lookup on punctuation. Order matters: strip
    # after the emptiness check and `<>` survives it as a "real" id, only to come
    # back as `unknown thread ''` — sending the caller hunting for a thread that
    # was never named.
    thread_id = (thread_id or "").strip().strip("<>").strip()
    if not thread_id:
        raise ValueError("thread_id must be a non-empty string")
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    searcher = searcher or get_searcher(collection, mode=mode)
    context = searcher.thread_by_id(thread_id)
    if context is None:
        raise ValueError(f"unknown thread {thread_id!r}")
    resolved_collection: Optional[str]
    try:
        resolved_collection = resolve_collection(collection)
    except Exception:
        # Search must still work without a resolvable collection; it just cannot
        # scope an attachment lookup, so it will report no attachment names.
        resolved_collection = collection
    with _attachment_store(resolved_collection) as store:
        return _thread_to_full_dict(context, store=store, collection=resolved_collection)


@limited(GREP_SLOTS)
def grep_email(
    pattern: str,
    collection: Optional[str] = None,
    max_matches: int = 50,
    regex: bool = False,
    max_files: Optional[int] = None,
    max_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """Literal / regex search over the raw email corpus — no embeddings (issue #82).

    Thin wrapper over :func:`src.mcp_server.grep.grep_email`: walks the raw ``.eml``
    corpus, decodes each body (QP/base64 + HTML→text), and returns matching lines
    plus message metadata (subject/from/to/date/message-id/attachment names). The
    escape hatch for needle hunts (numbers, IDs, emails, error strings) where dense
    retrieval is blind. Attachment *contents* are not searched (issue #80).

    The scan is bounded by matches, files **and** wall clock, and the result
    reports ``scanned``/``corpus_files``/``complete`` so an empty result can be
    read correctly — see the underlying function for the cost model.
    ``max_seconds=None`` here means "use the module default" (60s), not "no
    deadline"; pass the deadline explicitly to widen it.

    Raises ``ValueError`` on a blank pattern, an invalid regex, or a missing corpus.
    """
    # Same resolution as every other tool (argument, --collection, env, the one
    # configured corpus, the manifest). Without it a call that left `collection`
    # out grepped the whole shared .eml root, work and personal mail together.
    # With several corpora and no default it refuses, as search_email does. With
    # no corpus configured at all it stays unscoped, so a bare MAILRAG_EML_ROOT
    # setup keeps working.
    if not collection:
        try:
            collection = resolve_collection(None)
        except ValueError:
            from src.mcp_server.scoping import collection_profiles

            if len(collection_profiles()) > 1:
                raise
            collection = None
    kwargs: Dict[str, Any] = {"collection": collection, "max_matches": max_matches, "regex": regex}
    if max_files is not None:
        kwargs["max_files"] = max_files
    if max_seconds is not None:
        kwargs["max_seconds"] = max_seconds
    return _grep_email(pattern, **kwargs)


# The LLM healthcheck sends a real completion, which on LM Studio can load the
# model. A success is remembered for a few minutes so a burst of answer_question
# calls does not pay it each time. A failure is never remembered.
HEALTHCHECK_TTL_SECONDS = 300.0
_HEALTH_OK_UNTIL: dict = {}
_HEALTH_LOCK = threading.Lock()


def _ensure_llm_healthy() -> None:
    from src.llm.client import default_model, resolve_llm_api_base
    from src.llm.client import healthcheck as _llm_healthcheck

    key = (resolve_llm_api_base(), default_model())
    with _HEALTH_LOCK:
        if _HEALTH_OK_UNTIL.get(key, 0.0) > time.monotonic():
            return
    _llm_healthcheck()  # raises on failure, so a failure is not recorded below
    with _HEALTH_LOCK:
        _HEALTH_OK_UNTIL[key] = time.monotonic() + HEALTHCHECK_TTL_SECONDS


def answer_question(
    query: str,
    collection: Optional[str] = None,
    k: int = 3,
    mode: str = "hybrid",
    *,
    since: Optional[str] = None,
    before: Optional[str] = None,
    searcher=None,
    healthcheck: bool = True,
) -> Dict[str, Any]:
    """Answer ``query`` with a grounded RAG answer over retrieved email threads.

    Retrieves threads then grounds a single-LLM-call answer over the top-``k``
    (``answer_from_threads``). Returns ``{"answer": str, "sources": [...]}`` where
    each source is the ``thread_id``/``subject`` that fed the answer.

    Retrieval goes through the **same** ``get_searcher(collection, mode=...)`` /
    ``search_threads(query)`` path as ``search_email`` — same ``mode`` default and
    the result is materialised to a list *before* it is both fed to the LLM and
    sliced for ``sources`` — so for the same query+collection the sources here are
    always a subset of what ``search_email`` returns. (Previously a lazy/consumed
    context sequence or a mode mismatch could yield an empty ``sources`` while
    ``search_email`` returned hits.)

    Before calling the LLM it runs :func:`src.llm.client.healthcheck` (unless
    ``healthcheck=False``) so a mis-configured endpoint / key fails with a clear,
    actionable message naming ``RAG_LLM_API_KEY`` — rather than a raw 401
    (issue #83). A pass is remembered for ``HEALTHCHECK_TTL_SECONDS`` per
    endpoint and model and forgotten when an answer fails; a failure is never
    remembered. Only the LLM work holds an LLM slot, not retrieval. The healthcheck is scoped to this LLM path only; ``search_email``
    / ``grep_email`` stay usable even when the LLM is down.

    ``collection`` selects the corpus (defaults to the resolved collection). Raises
    ``ValueError`` on invalid input or an unconfigured corpus.
    """
    if not query or not query.strip():
        raise ValueError("query must be a non-empty string")
    if k < 1:
        raise ValueError("k must be >= 1")
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    dates = _date_window(since, before)
    searcher = searcher or get_searcher(collection, mode=mode)
    # Materialise once: the SAME list feeds the answer and the sources, so the
    # two can never diverge (e.g. a generator consumed by answer_from_threads
    # before sources is computed).
    contexts = list(searcher.search_threads(query, **dates))
    # The LLM slot covers only the LLM work, not retrieval (which may load the
    # embedder), so a cold search never holds up another session's answer.
    with hold(LLM_SLOTS):
        if healthcheck:
            _ensure_llm_healthy()
        try:
            answer = answer_from_threads(query, contexts, k=k)
        except Exception:
            # A pass remembered for minutes would hide the clear healthcheck message
            # if the LLM has since gone down; forget it so the next call re-checks.
            with _HEALTH_LOCK:
                _HEALTH_OK_UNTIL.clear()  # every key: any pass may now be stale
            raise
    sources = [{"thread_id": c.thread_id, "subject": c.subject} for c in contexts[:k]]
    return {"answer": answer, "sources": sources}


# Below this density, extraction "succeeded" but the meaning is probably in the
# pixels. Calibrated on the live corpus (2026-08-20): ten text-bearing PDFs
# measured 99,000-225,000 chars/MB, while the two documents an agent actually
# had to render measured 1,869 (a partner PDF whose key fact is a horseshoe
# diagram of five names) and 66 (a 21 MB slide deck). The cut sits about 10x
# below the lowest text-bearing PDF and about 5x above the diagram PDF.
_SPARSE_TEXT_CHARS_PER_MB = 10_000
# Below this size the ratio is noise: a 2 KB file with one line of text scores
# enormously, and a 900-byte spacer scores zero, neither meaningfully.
_SPARSE_TEXT_MIN_SIZE = 50_000


def _text_coverage(text: str, size: int, mime: str) -> Dict[str, Any]:
    """Describe how much text came out relative to the file's size.

    ``text_status: "extracted"`` reads as success, and for a slide deck whose
    argument lives in a diagram it is a success that returns nothing useful. An
    agent told "extracted" stops looking; one told the text is sparse can go
    render the pages. This does not attempt to judge the CONTENT — only to say
    that little of it arrived, which is a fact the caller cannot otherwise see.
    """
    chars = len((text or "").strip())
    out: Dict[str, Any] = {"chars": chars}
    if not size or size < _SPARSE_TEXT_MIN_SIZE or mime.startswith("text/"):
        return out
    per_mb = chars / (size / 1_048_576)
    out["chars_per_mb"] = round(per_mb)
    if per_mb < _SPARSE_TEXT_CHARS_PER_MB:
        out["text_coverage"] = "sparse"
        out["note"] = (
            "Extraction succeeded but returned little text for a file this size, so the "
            "substance is probably pictorial — a diagram, a chart, a scan or an "
            "image-based slide. Treat the text as incomplete rather than as the "
            "document's content, and render the pages if the answer is not in it."
        )
    else:
        out["text_coverage"] = "rich"
    return out


def _meta_to_dict(meta) -> Dict[str, Any]:
    """Serialize an ``AttachmentMeta`` into a JSON-friendly result row."""
    return {
        "sha256": meta.sha256,
        "filename": meta.filename,
        "mime": meta.mime,
        "size": meta.size,
        "thread_id": meta.thread_id,
        "message_id": meta.message_id,
        "inline": meta.inline,
    }


def _require_populated_store(store) -> None:
    """Raise when the store has never been ingested, instead of returning nothing.

    An empty store answers every lookup with an empty list, which is
    indistinguishable from "this thread genuinely has no attachments" — so a
    caller reasonably concludes the mail has no attachments when in truth none
    have ever been ingested. That is the same failure the grep scan report
    exists to prevent: absence and not-looked-at must not share a
    representation. A bulk index does NOT populate this store (it extracts
    attachment text for retrieval down a separate path), so a fully indexed
    corpus with an empty store is the expected state until `attachments build`
    is run once. Sync writes it for the mail it brings in from then on.
    """
    gap = store.build_gap()
    if gap == "empty":
        raise ValueError(
            f"attachment store at {store.root!r} is empty — no attachments have been "
            "ingested, so every lookup returns nothing regardless of the thread. "
            "Populate it with `mailrag attachments build --profile <corpus.profile.json>`. "
            "(A bulk index extracts attachment TEXT for search down a separate path "
            "and never writes this store, so attachment content can be searchable while "
            "this store is still empty. Sync fills it only for mail it brings in.)"
        )
    if gap == "partial":
        raise ValueError(
            f"attachment store at {store.root!r} covers only part of the corpus: mail "
            "that sync brought in, or a build that was limited or interrupted. A full "
            "build has never completed, so finding nothing for this lookup does not mean "
            "the mail has no attachments. Run `mailrag attachments build --profile "
            "<corpus.profile.json>` once to cover the rest."
        )


def _message_id_spellings(message_id: str) -> List[str]:
    """The id as given, then bracketed and bare, without duplicates.

    Message ids are stored exactly as the header was written (whitespace
    collapsed), so a sender's bare ``abc@host`` stays bare. Trying the given
    spelling first means an id copied from a search result always matches.
    """
    given = message_id.strip()
    bare = normalize_message_id(given)
    return list(dict.fromkeys(s for s in (given, f"<{bare}>", bare) if s and s != "<>"))


def _qdrant_id_known(
    collection: str,
) -> Callable[[Optional[str], Optional[str]], Optional[bool]]:
    """Build an ``id_known`` check: is this thread or message indexed in *collection*?

    A payload-filter lookup that stops at the first match, no embedding and no ranking. Message ids match an
    email chunk's ``message_id`` or an attachment chunk's ``parent_message_id``.
    Returns ``None`` when Qdrant cannot answer, so an outage never turns into a
    false "not indexed".
    """

    def check(thread_id: Optional[str], message_id: Optional[str]) -> Optional[bool]:
        client = None
        try:
            from qdrant_client import models

            from src.config.qdrant import get_qdrant_client

            if message_id:
                spellings = _message_id_spellings(message_id)
                flt = models.Filter(
                    should=[
                        models.FieldCondition(key=k, match=models.MatchAny(any=spellings))
                        for k in ("message_id", "parent_message_id")
                    ]
                )
            else:
                flt = models.Filter(
                    must=[
                        models.FieldCondition(
                            key="thread_id", match=models.MatchValue(value=thread_id)
                        )
                    ]
                )
            client = get_qdrant_client(url=resolve_qdrant_url())
            # One matching point settles it: stop at the first, never count them all.
            points, _ = client.scroll(
                collection, scroll_filter=flt, limit=1, with_payload=False, with_vectors=False
            )
            return bool(points)
        except Exception:
            return None
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:  # noqa: S110 - closing is best effort
                    pass

    return check


def list_attachments(
    thread_id: Optional[str] = None,
    message_id: Optional[str] = None,
    collection: Optional[str] = None,
    include_boilerplate: bool = False,
    *,
    store=None,
    id_known: Optional[Callable[[Optional[str], Optional[str]], Optional[bool]]] = None,
) -> List[Dict[str, Any]]:
    """List the attachments belonging to a thread or message.

    Parity with the CLI ``attachments list``: at least one of ``thread_id`` /
    ``message_id`` must be given. Recurring small inline images (signature logos,
    spacer pixels) are excluded unless ``include_boilerplate=True`` — on a real
    corpus they are 61% of all rows and would bury the actual documents.
    Returns a row per attachment
    (``sha256``, ``filename``, ``mime``, ``size``, ``thread_id``, ``message_id``,
    ``inline``). ``collection`` selects which corpus's store to read; they are
    physically separate directories, so a thread id from one corpus cannot
    surface the other's attachments. ``store`` is injectable for tests.

    An id the collection has never indexed raises instead of returning ``[]``:
    an empty list means "this message has no attachments", and a wrong id (a
    Gmail hex id, or one from another corpus) must not read that way.
    ``id_known(thread_id, message_id)`` answers whether the id is indexed
    (``None`` when it cannot tell); it is injectable for tests and defaults to a
    Qdrant key lookup when the store is not injected.

    Raises ``ValueError`` when neither identifier is supplied.
    """
    # Thread ids are always stored bare (compute_thread_id normalises them), so
    # normalise. Message ids are stored as the sender wrote the header, usually
    # bracketed but not always, so the id is never rewritten: it is tried as
    # given first, then in the other spellings.
    thread_id = normalize_message_id(thread_id) or None
    message_id = (message_id or "").strip() or None
    if not thread_id and not message_id:
        raise ValueError("one of thread_id or message_id is required")
    owns = store is None
    if store is None:
        assert_no_legacy_shared_store()
        coll = _attachment_collection(collection)
        store = AttachmentStore(resolve_attach_store(collection=coll))
        if id_known is None:
            id_known = _qdrant_id_known(coll)
    try:
        raw: List[Any] = []
        for candidate in _message_id_spellings(message_id) if message_id else [None]:
            raw = store.list_for(
                thread_id=thread_id, message_id=candidate, include_boilerplate=True
            )
            if raw:
                message_id = candidate
                break
        if not raw:
            # Nothing here at all — the common case for most threads, and now a
            # single query rather than two, since there is nothing to filter.
            _require_populated_store(store)
            if id_known is not None and id_known(thread_id, message_id) is False:
                kind = "message_id" if message_id else "thread_id"
                raise ValueError(
                    f"that {kind} is not indexed in this collection, so there is nothing "
                    "to list (an empty list would have meant 'no attachments'). mailrag "
                    "ids are RFC Message-IDs, such as <abc123@mail.gmail.com>; a thread's "
                    "id is the Message-ID of its first message, with or without the angle "
                    "brackets. Gmail's hex thread and "
                    "message ids are not mailrag ids: take ids from search_email or "
                    "grep_email results. Each corpus is separate, so the message may be "
                    "in another collection: see list_collections()."
                )
            return []
        metas = (
            raw
            if include_boilerplate
            else store.list_for(
                thread_id=thread_id, message_id=message_id, include_boilerplate=False
            )
        )
        if not metas:
            # Everything here was decoration: a THIRD kind of nothing, which must
            # not read like "no attachments" or like "store never built". A
            # caller told the wrong one stops looking.
            raise ValueError(
                f"all {len(raw)} attachment(s) here are decoration (signature "
                "images, disclaimer graphics, spacer pixels) — there is no document "
                "attached. Pass include_boilerplate=true to see them anyway."
            )
        return [_meta_to_dict(m) for m in metas]
    finally:
        if owns:
            store.close()


def _extract_guard(extractor: str):
    """Slots to hold while extracting on a cache miss: OCR always, the LLM as well when
    the extractor is the vision model. Always OCR first, then LLM, so two callers can
    never each hold what the other waits for."""
    return hold(OCR_SLOTS, LLM_SLOTS) if extractor == "llm" else hold(OCR_SLOTS)


def get_attachment(
    sha256: str,
    ocr: Optional[str] = None,
    collection: Optional[str] = None,
    *,
    store=None,
) -> Dict[str, Any]:
    """Return the extracted TEXT (and metadata) for one attachment.

    Parity with the CLI ``attachments get --text``: extracts (or reads the cached)
    text for ``sha256`` and returns ``{sha256, filename, mime, size, text,
    text_status}``. ``ocr`` selects the extraction backend (``llm`` |
    ``tesseract``), like the CLI ``--extractor`` flag; defaults to
    ``$RAG_ATTACH_EXTRACTOR`` or ``llm``. Raw bytes are never returned over MCP.

    ``collection`` scopes the lookup to that corpus's store. A content hash is
    not a capability: without scoping, a sha256 belonging to a personal corpus
    resolved just as happily while an agent was querying a work one.

    ``store`` is injectable for tests. Raises ``ValueError`` on empty ``sha256`` or
    an unknown attachment.
    """
    if not sha256 or not sha256.strip():
        raise ValueError("sha256 must be a non-empty string")
    owns = store is None
    if store is None:
        assert_no_legacy_shared_store()
        store = AttachmentStore(resolve_attach_store(collection=_attachment_collection(collection)))
    if hasattr(store, "extract_guard"):  # the real store; test doubles may lack it
        # Only a cache miss is slow, so only that is bounded; cached reads never queue.
        store.extract_guard = _extract_guard
    try:
        try:
            fetched = store.fetch(sha256, extractor=ocr)
        except KeyError as exc:
            # `from None` on the store-empty path: the KeyError is noise once we
            # know the real cause is an un-ingested store, and chaining it buries
            # the actionable message under "another exception occurred".
            try:
                _require_populated_store(store)
            except ValueError as empty:
                raise empty from None
            raise ValueError(f"unknown attachment {sha256}") from exc
        row = {
            "sha256": fetched["sha256"],
            "filename": fetched["filename"],
            "mime": fetched["mime"],
            "size": fetched["size"],
            "text": fetched["text"],
            "text_status": fetched["text_status"],
        }
        row.update(
            _text_coverage(fetched["text"], fetched.get("size") or 0, fetched.get("mime") or "")
        )
        return row
    finally:
        if owns:
            store.close()


# Which result keys carry text taken from a message, per tool. ``seal`` fences exactly
# these on the wire (ids, hashes, counts and scan statistics stay verbatim: ids must
# round-trip as keys). A tool missing here fails ``test_every_tool_has_a_spec``.
_BODY = 200_000
_ID = Rule("id", 1100, ident=True)
# String values that are the server's own words or operator config, never mail text.
_VERBATIM = frozenset(
    {"sha256", "collection", "root", "text_status", "text_coverage", "stop_reason", "note", "name"}
)
_META = {
    "thread_id": _ID,
    "message_id": _ID,
    "message_ids": _ID,
    "subject": Rule("subject"),
    "from": Rule("from"),
    "to": Rule("to", 600),
    "date": Rule("date", 100),
    "last_date": Rule("date", 100),
    "attachment_names": Rule("filename"),
}
SEARCH_GUIDANCE = (
    "search_email returns a ranked sample, not a complete list: it looks at the best 20 matching "
    "passages (up to 200 when you ask for more than that sample holds, with top_k or offset), so a broad query returns only a few of the many threads that match, and not "
    "necessarily the newest. Not finding a thread in the results is not evidence that it does not "
    "exist. To find mail about a person, product or topic, include names, dates and specifics in "
    "the query, and run several narrower searches. When you know roughly when, pass since and before "
    "(YYYY-MM-DD). To find an exact word, name, number or address, "
    "use grep_email (it reads the raw mail and says when its scan was cut short). Without since/before, the dates in the results show what the sample happened to include, not a time window."
)


def server_instructions() -> str:
    """What the server tells the client once per session.

    The search guidance always applies. The fence paragraph is added unless the operator
    turned the fence off (``MAILRAG_FENCE=off``, benchmarks only).
    """
    return SEARCH_GUIDANCE + (" " + SERVER_INSTRUCTIONS if fence_enabled() else "")


TOOL_SPECS: Dict[str, Dict[str, Any]] = {
    "list_collections": {},
    "search_email": {
        "results": {
            **_META,
            "snippet": Rule("snippet", 8000, multiline=True),
            "text": Rule("body", _BODY, multiline=True),
        },
        "oldest_date": Rule("date", 100),
        "newest_date": Rule("date", 100),
    },
    "get_thread": {**_META, "text": Rule("body", _BODY, multiline=True)},
    "grep_email": {"matches": {**_META, "matches": Rule("match", 400)}},
    "answer_question": {
        "answer": Rule("answer", 20_000, multiline=True),
        "sources": {"subject": Rule("subject"), "thread_id": _ID},
    },
    "list_attachments": {
        "filename": Rule("filename"),
        "mime": Rule("mime", 100),
        "thread_id": _ID,
        "message_id": _ID,
    },
    "get_attachment": {
        "filename": Rule("filename"),
        "mime": Rule("mime", 100),
        "text": Rule("attachment", _BODY, multiline=True),
    },
}


def _sealed(tool: str) -> Callable:
    """Decorator for the MCP tool layer only: fence the mail-derived parts of the result.

    The pure functions (``search_email`` and the rest) stay unfenced because the CLI
    and the tests call them directly; the agent only ever sees the wrapped tools.
    """

    def decorate(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            result = fn(*args, **kwargs)
            if not fence_enabled():  # operator opt-out (MAILRAG_FENCE=off), benchmarks only
                return result
            return seal(result, TOOL_SPECS[tool], verbatim=_VERBATIM)

        return wrapper

    return decorate


def build_server(default_collection: Optional[str] = None):
    """Construct the ``MCPServer`` with the mailrag tools registered.

    Imported lazily so importing this module (e.g. for unit tests of the pure
    query/store functions) does not require the ``mcp`` SDK at import time.

    ``MCPServer`` is the SDK v2 name for what v1 called ``FastMCP``; v2 removed
    the old name outright rather than aliasing it, so this import is the whole
    of the v1 -> v2 migration for us. The decorator API below (``@server.tool``)
    and ``run(transport="stdio")`` are unchanged between the two.

    Imported from ``mcp.server`` rather than the deeper ``mcp.server.mcpserver``
    the migration guide shows: the shallower path is a deliberate re-export
    (``MCPServer`` is listed in ``mcp.server.__all__``), so it is the supported
    surface, while the deeper module is an internal layout detail that a v2.x
    patch could reorganise without a deprecation cycle.
    """
    from mcp.server import MCPServer

    server = MCPServer(SERVER_NAME, instructions=server_instructions())
    scoped = _session_scoped(default_collection)

    @server.tool(name="list_collections")
    @scoped
    @usage.instrument("list_collections")
    @_sealed("list_collections")
    def _tool_list_collections() -> List[Dict[str, Any]]:
        """Discover the indexed email corpora available on the Qdrant instance.

        Returns one row per collection: ``{name, points_count, is_default}``. Use
        ``name`` as the ``collection`` argument of the other tools. With several
        corpora there is usually no default (no row flagged): pass ``collection``
        on every call, and look in each corpus before concluding mail is absent.
        """
        return list_collections()

    @server.tool(name="search_email")
    @scoped
    @usage.instrument("search_email")
    @_sealed("search_email")
    def _tool_search_email(
        query: str,
        collection: Optional[str] = None,
        top_k: int = 5,
        mode: str = "hybrid",
        max_chars: int = DEFAULT_SEARCH_MAX_CHARS,
        full: bool = False,
        since: Optional[str] = None,
        before: Optional[str] = None,
        offset: int = 0,
    ) -> Dict[str, Any]:
        """Search the indexed email corpus; return the best-matching threads (bounded).

        THIS IS A RANKED SAMPLE, NOT AN EXHAUSTIVE LIST. Retrieval takes the 20 best
        matching passages and groups them into threads, so a broad query ("Claudette")
        returns a handful of the matching threads, ranked by relevance and not by date.
        Asking for more than those (``top_k``, or ``offset`` with ``next_offset``) adds
        threads from a pool of up to 200 passages, and no further. Not seeing a thread
        here does not mean it is absent. Query with specifics (names, subject words),
        narrow by time with ``since``/``before``, and repeat with narrower queries; for
        an exact name, number or address use ``grep_email``.

        Each hit is a compact ``snippet`` window around the match plus metadata
        (subject, date, from, to, message-ids, attachment names) — NOT the full
        thread body. Use ``get_thread`` or ``full=True`` for the whole text.

        Returns ``{results, returned, threads_in_sample, candidate_chunks, offset,
        next_offset, exhaustive, oldest_date, newest_date, note}``; the hits are in
        ``results``. To see more, call again with ``offset=next_offset`` (None when
        this sample has no more; a next page can still turn out empty).
        ``exhaustive`` is always false.

        Args:
            query: Natural-language search query.
            collection: Corpus to search (default: server-resolved collection).
            top_k: Maximum number of threads to return (default 5, at most 50).
            mode: Retrieval leg — ``hybrid`` (default), ``dense`` or ``sparse``.
            max_chars: Snippet window size per hit (default 500, hard cap 4000).
            full: Return the full thread text instead of a snippet (default False).
            since: Only mail dated on or after this day (YYYY-MM-DD, UTC).
            before: Only mail dated before this day (YYYY-MM-DD, UTC). A thread matches
                when a matching passage is in the range; the thread is returned whole.
            offset: Threads to skip, to page through the sample (default 0).
        """
        return search_envelope(
            query,
            collection=collection,
            top_k=top_k,
            mode=mode,
            max_chars=max_chars,
            full=full,
            since=since,
            before=before,
            offset=offset,
        )

    @server.tool(name="get_thread")
    @scoped
    @usage.instrument("get_thread")
    @_sealed("get_thread")
    def _tool_get_thread(
        thread_id: str,
        collection: Optional[str] = None,
        mode: str = "hybrid",
    ) -> Dict[str, Any]:
        """Fetch the FULL text of one thread by id (full-body companion to search).

        Args:
            thread_id: Thread id from a ``search_email`` hit.
            collection: Corpus to read (default: server-resolved collection).
            mode: Retrieval leg used to resolve the thread (default ``hybrid``).
        """
        return get_thread(thread_id, collection=collection, mode=mode)

    @server.tool(name="grep_email")
    @scoped
    @usage.instrument("grep_email")
    @_sealed("grep_email")
    def _tool_grep_email(
        pattern: str,
        collection: Optional[str] = None,
        max_matches: int = 50,
        regex: bool = False,
        max_files: Optional[int] = None,
        max_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Exact literal/regex search over the RAW email corpus — no embeddings.

        Use this, not ``search_email``, to look for an exact name, product, number or
        address: it checks the raw mail, not a ranked sample. The scan stops at
        ``max_matches``, ``max_files`` or ``max_seconds`` (default 60 s, which a rare
        pattern on a large corpus will usually hit). When ``complete`` is false an
        unknown part of the mail was not scanned: read ``stop_reason`` and raise the
        matching limit (``max_matches``: raise it, up to 500; ``max_files``: raise or
        drop it; ``deadline``: raise ``max_seconds``), or narrow the pattern.

        The escape hatch for needle hunts that retrieval is blind to: account
        numbers, order ids, email addresses, error strings — anything where the
        exact characters matter. Searches subject + decoded body (quoted-printable,
        base64, HTML→text). Attachment CONTENTS are not searched; use
        ``list_attachments`` / ``get_attachment`` for those.

        COST — read this before choosing arguments. There is no index: each call
        decodes raw ``.eml`` files one at a time (~2ms each, over a corpus that is
        routinely tens of thousands of messages). The scan stops the moment
        ``max_matches`` messages have matched, so a pattern that hits often returns
        in seconds — while a pattern that matches rarely, or not at all, walks the
        ENTIRE corpus. "Does X appear anywhere?" is the most expensive question you
        can ask here, and ``regex=True`` costs no more per message than a literal:
        what costs is how rarely the pattern hits.

        So: prefer a literal pattern; use ``max_matches=1`` for an existence check
        (it returns on the first hit); and bound the work with ``max_seconds`` /
        ``max_files`` rather than waiting — a partial answer you can describe beats
        a call that hangs until the client times out.

        Returns ``{matches, scanned, corpus_files, complete, stop_reason,
        elapsed_s, root}``. An empty ``matches`` means "not in this corpus" ONLY
        when ``complete`` is true. When it is false the needle is merely absent
        from the first ``scanned`` of ``corpus_files`` messages — report it that
        way, or re-run with a bigger budget. Do not turn a truncated scan into a
        confident "not found".

        Args:
            pattern: Literal string, or a regex when ``regex=True``.
            collection: Restrict the search to this corpus's files. Naming a
                collection no profile knows is an error, not a full-corpus scan.
            max_matches: Max matching messages (default 50, hard cap 500).
            regex: Treat ``pattern`` as a Python regex (default False = literal).
            max_files: Stop after scanning this many messages (default: no limit).
            max_seconds: Wall-clock budget in seconds (default 60, hard cap 900).
        """
        return grep_email(
            pattern,
            collection=collection,
            max_matches=max_matches,
            regex=regex,
            max_files=max_files,
            max_seconds=max_seconds,
        )

    @server.tool(name="answer_question")
    @scoped
    @usage.instrument("answer_question")
    @_sealed("answer_question")
    def _tool_answer_question(
        query: str,
        collection: Optional[str] = None,
        k: int = 3,
        since: Optional[str] = None,
        before: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Answer a question using a grounded RAG answer over the email corpus.

        Args:
            query: The question to answer.
            collection: Corpus to answer from (default: server-resolved collection).
            k: Number of retrieved threads to ground the answer on (default 3).
            since: Only use mail dated on or after this day (YYYY-MM-DD, UTC).
            before: Only use mail dated before this day (YYYY-MM-DD, UTC).
        """
        return answer_question(query, collection=collection, k=k, since=since, before=before)

    @server.tool(name="list_attachments")
    @scoped
    @usage.instrument("list_attachments")
    @_sealed("list_attachments")
    def _tool_list_attachments(
        thread_id: Optional[str] = None,
        message_id: Optional[str] = None,
        collection: Optional[str] = None,
        include_boilerplate: bool = False,
    ) -> List[Dict[str, Any]]:
        """List the files attached to a thread — the way in to their contents.

        Search only partly sees attachments. ``search_email`` and
        ``answer_question`` also search the text the indexer could extract from
        attached documents, but a hit is a fragment of the file, and a scan or
        an image whose text was not extracted is not in search at all.
        ``grep_email`` reads message bodies only. So when the real answer lives
        in a document somebody emailed (an invoice PDF, a spreadsheet of
        figures, a signed contract, a scanned letter, a ticket or boarding
        pass), search may find the covering email and miss the numbers. They
        are in the file: open it.

        Workflow: ``search_email`` / ``grep_email`` to find the thread → this tool
        to list its attachments → ``get_attachment(sha256)`` to read one. A search
        hit's ``attachment_names`` tells you a document exists; this tool gets you
        the ``sha256`` you need to open it.

        Returns a row per attachment: ``{sha256, filename, mime, size, thread_id,
        message_id, inline}``.

        Signature logos, spacer pixels and footer badges are excluded by default:
        on a real corpus they are 61% of every row and would bury the documents
        you are looking for. They are identified by RECURRENCE (a small inline
        image reused across several messages), not by name or type — because
        ``image002.png`` is a 259-byte spacer in one message and a 12 MB pasted
        screenshot in another. One-off inline images are therefore kept: a pasted
        screenshot is content. Pass ``include_boilerplate=True`` for the raw list.

        Ids are mailrag ids, taken from search_email / grep_email results: a
        message id is the email's RFC Message-ID (``<abc123@mail.gmail.com>``) and a
        thread id is the Message-ID of the thread's first message, without the
        angle brackets (either spelling is accepted). Gmail's hex ids do not work. An id this collection never indexed raises an error rather
        than returning an empty list; ``[]`` means the message has no attachments.

        Args:
            thread_id: Thread whose attachments to list (one of thread_id/message_id).
            message_id: Message whose attachments to list (one of thread_id/message_id).
            collection: Corpus to look in. Stores are physically separate per
                collection, so this scopes the answer — it is not a label.
            include_boilerplate: Include recurring inline decoration (default False).
        """
        return list_attachments(
            thread_id=thread_id,
            message_id=message_id,
            collection=collection,
            include_boilerplate=include_boilerplate,
        )

    @server.tool(name="get_attachment")
    @scoped
    @usage.instrument("get_attachment")
    @_sealed("get_attachment")
    def _tool_get_attachment(
        sha256: str, ocr: Optional[str] = None, collection: Optional[str] = None
    ) -> Dict[str, Any]:
        """Read the extracted TEXT of one attachment — PDF, spreadsheet, doc, scan.

        The only way to see inside an emailed document. Extracts (or serves the
        cached) text for the attachment identified by ``sha256``, running OCR when
        the file is a scan or an image. Raw bytes are never returned over MCP. Get
        the ``sha256`` from ``list_attachments``.

        Returns ``{sha256, filename, mime, size, text, text_status}``. Always check
        ``text_status``: it reports when extraction failed or OCR was unavailable,
        so an empty ``text`` is not evidence that the document is blank — and
        should not be reported as such.

        Args:
            sha256: Content hash of the attachment (from ``list_attachments``).
            ocr: Extraction backend — ``llm`` | ``tesseract``
                (default: ``$RAG_ATTACH_EXTRACTOR`` or ``llm``).
            collection: Corpus whose store holds it (default: server-resolved).
        """
        return get_attachment(sha256, ocr=ocr, collection=collection)

    return server


def serve(default_collection: Optional[str] = None) -> None:
    """Run the MCP server over stdio (blocking). Entry point for the launcher."""
    build_server(default_collection).run(transport="stdio")


if __name__ == "__main__":  # pragma: no cover
    serve()
