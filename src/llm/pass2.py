# src/llm/pass2.py
"""Orchestration for the LLM Pass-2 file sweep.

The core takes ``load_email`` and ``summarize`` callables so it can be tested
without a network or a real loader. ``file_sha256`` ties cache rows to the same
content-addressed hash space as the blacklist.
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional

from src.data.blacklist import file_sha256
from src.data.identity import email_identity
from src.llm.cache import Pass2Cache
from src.llm.pool import SweepPool


def _identity_from(email: Dict):
    """Derive (message_id, content_sha256) from a load_email dict, tolerating
    missing keys (older loaders may not surface a Message-ID)."""
    return email_identity(
        sender=email.get("sender", ""),
        subject=email.get("subject", ""),
        date=email.get("date"),
        body=email.get("body", ""),
        message_id=email.get("message_id", "") or "",
    )


# Failures of the ENDPOINT rather than of the message. These must never consume
# a message's retry budget: a closed LM Studio reports identically for every
# message, and counting those as per-message failures abandoned entire backlogs.
_TRANSIENT_EXC_NAMES = (
    "APIConnectionError",
    "APITimeoutError",
    "InternalServerError",
    "RateLimitError",
    "ServiceUnavailable",
    # Auth failures are endpoint-level and operator-fixable — LM Studio now
    # requires a token, and a missing key returns 401 for EVERY message. Charging
    # that to the messages would abandon a whole backlog over a config mistake.
    "AuthenticationError",
    "PermissionDeniedError",
    "LLMHealthcheckError",
)


def _prov_kwargs(model: str, provenance) -> Dict[str, str]:
    """Cache columns describing the judge. Falls back to the bare model id."""
    if provenance is None:
        return {"model": model}
    from src.llm.provenance import model_fingerprint  # noqa: PLC0415

    return {
        "model": model_fingerprint(provenance) or model,
        "quant": provenance.quant,
        "endpoint": provenance.endpoint,
        "source": provenance.source,
    }


# After this many endpoint failures in a row the sweep stops and leaves the rest
# pending for the next tick. A model that cannot load stops it at the first one.
_MAX_CONSECUTIVE_UNAVAILABLE = 3


class Outcome(str):
    """A per-file outcome string. ``stop`` means: do not try the remaining files."""

    stop = False


def _unavailable(stop: bool = False) -> "Outcome":
    out = Outcome("unavailable")
    out.stop = stop
    return out


def is_load_failure(exc: BaseException) -> bool:
    """True when the server refused to load the model (LM Studio: HTTP 400 "Failed to load model").

    That is the machine's state (memory guard, another model holding the GPU), the same
    for every message, so retrying it once per email only repeats the failed load.
    """
    seen = 0
    cur: BaseException | None = exc
    while cur is not None and seen < 10:
        # Both: the status says the server rejected the request, the text says why. The
        # text alone would let a mail that quotes the phrase stop every tick.
        status_400 = getattr(cur, "status_code", None) == 400 or (
            type(cur).__name__ == "BadRequestError"
        )
        if status_400 and "failed to load model" in str(cur).lower():
            return True
        cur = cur.__cause__ or cur.__context__
        seen += 1
    return False


def classify_failure(exc: BaseException) -> str:
    """``"unavailable"`` if *exc* means the endpoint is down, else ``"error"``.

    Walks the ``__cause__``/``__context__`` chain because the OpenAI-compatible
    clients wrap the underlying socket error.
    """
    if is_load_failure(exc):
        return _unavailable(stop=True)
    seen = 0
    cur: BaseException | None = exc
    while cur is not None and seen < 10:
        if isinstance(cur, (ConnectionError, TimeoutError)) or type(cur).__name__ in (
            _TRANSIENT_EXC_NAMES
        ):
            return _unavailable()
        if isinstance(cur, OSError) and not isinstance(cur, FileNotFoundError):
            return _unavailable()
        cur = cur.__cause__ or cur.__context__
        seen += 1
    return "error"


def process_file(
    path: str,
    cache: Pass2Cache,
    load_email: Callable[[str], Dict],
    summarize: Callable[[Dict], Dict],
    model: str,
    provenance=None,
    sha: Optional[str] = None,
) -> str:
    """Summarize+judge one file unless cached. Returns 'cached' | 'done' | 'error' | 'unavailable'.

    *sha* lets a caller that already hashed *path* (e.g. run_pass's serial
    sweep, reusing the ``--limit`` bounding loop's hash) pass the digest
    through instead of this function re-reading and re-hashing the file. It's
    a serial-path optimization only: run_pass's workers path never calls
    process_file at all (load_email/summarize/cache.put run inline there so
    the single SQLite connection stays off worker threads) and reuses its own
    precomputed hash through a plain ``(path, sha)`` tuple instead. When *sha*
    is supplied here, this skips the OSError guard around ``file_sha256`` —
    if *path* has since disappeared or gone unreadable, that surfaces later
    instead, as a normal ``load_email`` failure classified by
    ``classify_failure`` (still returns 'error', just through the other
    branch below).

    A pre-supplied *sha* also widens a pre-existing TOCTOU window: if
    *path*'s content changes between the hash and this call (rather than
    disappearing outright), the summary computed here gets cached under a
    now-stale sha. Not persistent corruption — the next run hashes the
    current content, misses the stale entry, and reprocesses correctly —
    just an orphaned cache row, and effectively theoretical for the
    immutable ``.eml`` files this pipeline actually processes.
    """
    if sha is None:
        try:
            sha = file_sha256(path)
        except OSError as exc:
            # A missing/unreadable .eml must not abort the sweep. It is
            # deterministic, so aborting means the same file kills every future
            # run at the same position and nothing after it is ever processed.
            print(f"  pass2 error on {path}: {exc}")
            return "error"
    if cache.has(sha):
        return "cached"
    try:
        email = load_email(path)
        record = summarize(email)
        mid, chash = _identity_from(email)
        cache.put(
            sha, record, message_id=mid, content_sha256=chash, **_prov_kwargs(model, provenance)
        )
        return "done"
    except Exception as exc:  # leave uncached so the next run retries it
        outcome = classify_failure(exc)
        print(f"  pass2 {outcome} on {path}: {exc}")
        return outcome


def _best_effort(action: Callable, *args, **kwargs) -> None:
    """Run a status print or bar update that must not cost a result: after Ctrl-C on
    ``mailrag ... | tee`` the pipe is already gone and any write to it raises."""
    try:
        action(*args, **kwargs)
    except (OSError, ValueError):  # broken pipe, or a stream already closed
        pass


def _save_in_flight(pool: SweepPool, save: Callable, bar, cause: BaseException) -> None:
    """The sweep is ending on *cause*: save the calls in flight, starting no new one.

    They are paid for (or minutes of local GPU), so they are waited for; the
    client's own timeout bounds that wait. A Ctrl-C during it stops waiting and
    saves only what has already come back. That Ctrl-C is raised from here when
    *cause* is something else, so a caller handling *cause* cannot swallow it.
    """

    def _drain(wait: bool) -> None:
        for landed in pool.results(wait=wait):
            if landed.error is None:
                try:
                    save(landed)
                except Exception as exc:  # one bad record must not lose the others
                    _best_effort(print, f"  pass2 could not save a result: {type(exc).__name__}")
            pool.settle()

    pressed = isinstance(cause, KeyboardInterrupt)
    why = "interrupted" if pressed else f"stopped by an error ({type(cause).__name__})"
    again = "Ctrl-C again" if pressed else "Ctrl-C"
    late: Optional[KeyboardInterrupt] = None
    try:
        pool.stop()
        if bar is not None:
            _best_effort(bar.close)
        _best_effort(
            print,
            f"\n  pass2: {why}; no new model calls. Saving the calls in flight "
            f"({again} to quit without waiting for them)",
            flush=True,
        )
        _drain(wait=True)
    except KeyboardInterrupt as exc:
        late = exc
        pool.stop()
        _drain(wait=False)
    _best_effort(
        print, "  pass2: finished results are saved; run the same command to carry on", flush=True
    )
    if late is not None and not pressed:
        raise late


def run_pass(
    paths: Iterable[str],
    cache: Pass2Cache,
    load_email: Callable[[str], Dict],
    summarize: Callable[[Dict], Dict],
    model: str,
    limit: Optional[int] = None,
    progress: bool = False,
    workers: int = 1,
    on_outcome: Optional[Callable[[str, str], None]] = None,
    provenance=None,
) -> Dict[str, int]:
    """Sweep *paths*, summarizing uncached files. Returns outcome counts.

    When *progress* is true, show a tqdm bar over the whole corpus (rate + ETA)
    with a running done/cached/err breakdown. Already-cached files advance the
    bar quickly, so a resumed run shows true overall position.

    When *workers* > 1, load+summarize (network-bound LLM calls) run in a thread
    pool with that many in-flight requests; all SQLite cache reads/writes stay on
    the calling thread so the single connection is never touched concurrently.

    Ctrl-C stops the sweep and propagates as ``KeyboardInterrupt``: queued files are
    never sent to the model, and every finished result is in the cache, so a rerun
    skips it. With *workers* > 1 the calls in flight are waited for and saved too
    (a second Ctrl-C gives up on them); those are not reported to *on_outcome*, and
    the next run reports them as ``"cached"``.  With one worker the single call in
    flight is dropped.

    *on_outcome* is called as ``on_outcome(path, outcome)`` for every path, with
    outcome in ``{"cached", "done", "error", "unavailable"}``. When the sweep stops early on an
    endpoint failure, the counts gain ``unattempted`` (files left pending, never tried).  Aggregate counts alone cannot
    tell a caller WHICH files succeeded — and with ``workers > 1`` results do not
    even arrive in input order — so any caller that records per-message state
    must use this rather than inferring from the counts.

    When *limit* is set, the bounding loop below must read+hash every candidate
    file to know whether it is already cache-covered. That hash is kept
    (``sha_of``) and threaded into the sweep that follows: a file that hashes
    successfully in the bounding loop is never re-hashed by the sweep. A file
    that raises OSError there is absent from ``sha_of``, so the sweep falls
    back to a fresh ``file_sha256`` call, which also fails -- one bounding-loop
    hash plus one sweep hash, not the two-per-mode this fix eliminates for
    every other bounded file.
    """
    counts = {"cached": 0, "done": 0, "error": 0, "unavailable": 0}

    def _record(path: str, outcome: str) -> None:
        counts[outcome] += 1
        if on_outcome is not None:
            on_outcome(path, outcome)

    paths = list(paths)
    # Hashes computed while bounding the run below, keyed by path, so the sweep
    # that follows never re-reads+re-hashes a file the bounding loop already
    # hashed to decide cache coverage (that double hashing used to double disk
    # I/O and CPU on every --limit-bounded run — see GH #184).
    sha_of: Dict[str, str] = {}
    if limit is not None:
        # Bound the WORK, not the file list. Slicing paths[:limit] caps how many
        # files are considered, which on a mostly-cached corpus means a "limit
        # 1500" run does nothing at all — the first 1,500 files are already
        # done. The reason to bound this sweep is that the remainder costs money
        # or hours, so the limit has to count the emails that actually incur it.
        bounded, remaining = [], limit
        for path in paths:
            if remaining <= 0:
                break
            bounded.append(path)
            try:
                sha = file_sha256(path)
            except OSError:
                remaining -= 1  # an unreadable file still consumes an attempt
                continue  # leave path in bounded so the sweep records "error"
            sha_of[path] = sha
            if not cache.has(sha):
                remaining -= 1
        paths = bounded

    bar = None
    if progress:
        try:
            from tqdm import tqdm

            bar = tqdm(total=len(paths), unit="email", desc="pass2", smoothing=0.05)
        except ImportError:  # bar is optional; fall back to silent sweep
            bar = None

    def _tick():
        if bar is not None:
            bar.update(1)
            bar.set_postfix(
                done=counts["done"], cached=counts["cached"], err=counts["error"], refresh=False
            )

    if workers and workers > 1:
        # Split cached vs. todo on this thread (serial cache.has), then fan the
        # LLM work out; cache.put happens here as each result lands.
        todo = []
        for path in paths:
            cur_sha = sha_of.get(path)
            if cur_sha is None:
                try:
                    cur_sha = file_sha256(path)
                except OSError as exc:  # see process_file: never abort the sweep
                    print(f"  pass2 error on {path}: {exc}")
                    _record(path, "error")
                    _tick()
                    continue
            if cache.has(cur_sha):
                _record(path, "cached")
                _tick()
            else:
                todo.append((path, cur_sha))

        def _work(item):
            email = load_email(item[0])
            pool.check()  # an interrupt while loading must not start a model call
            record = summarize(email)
            return (record, *_identity_from(email))

        def _save(landed) -> None:
            record, mid, chash = landed.value
            cache.put(
                landed.item[1],
                record,
                message_id=mid,
                content_sha256=chash,
                **_prov_kwargs(model, provenance),
            )

        pool = SweepPool(_work, todo, workers)
        queued = len(todo)
        del todo  # the pool has its own queue, which shrinks as it goes
        streak, stopped, attempted = 0, False, 0
        limit_streak = max(
            _MAX_CONSECUTIVE_UNAVAILABLE, workers + 1
        )  # in-flight calls fail together
        try:
            pool.start()
            for landed in pool.results():
                path = landed.item[0]
                outcome = "done"
                try:
                    if landed.error is not None:
                        raise landed.error
                    _save(landed)
                except Exception as exc:  # leave uncached so a rerun retries it
                    outcome = classify_failure(exc)
                    print(f"  pass2 {outcome} on {path}: {exc}")
                # Settled only once saved: an interrupt before this line leaves the
                # result in the pool, and _save_in_flight picks it up.
                pool.settle()
                attempted += 1
                _record(path, outcome)
                streak = streak + 1 if outcome == "unavailable" else 0
                if getattr(outcome, "stop", False) or streak >= limit_streak:
                    stopped = True
                    pool.stop()  # queued work never starts; running calls finish
                _tick()
        except BaseException as exc:  # Ctrl-C, or a caller's on_outcome that raised
            _save_in_flight(pool, _save, bar, exc)
            raise
        if stopped:
            counts["unattempted"] = queued - attempted
            print(
                "  pass2: endpoint unavailable; stopped the sweep, "
                f"{counts['unattempted']} file(s) not attempted and left pending"
            )
        if bar is not None:
            bar.close()
        return counts

    streak = 0
    for i, path in enumerate(paths):
        outcome = process_file(
            path, cache, load_email, summarize, model, provenance, sha=sha_of.get(path)
        )
        _record(path, outcome)
        _tick()
        if outcome == "unavailable":
            streak += 1
        elif outcome != "cached":
            streak = 0
        if getattr(outcome, "stop", False) or streak >= _MAX_CONSECUTIVE_UNAVAILABLE:
            counts["unattempted"] = len(paths) - i - 1
            print(
                "  pass2: endpoint unavailable; stopping the sweep, "
                f"{counts['unattempted']} file(s) not attempted and left pending"
            )
            break
    if bar is not None:
        bar.close()
    return counts


def noise_hashes(cache: Pass2Cache, min_confidence: float) -> List[str]:
    """File shas judged noise at/above *min_confidence* (for blacklisting)."""
    return [row["sha256"] for row in cache.iter_noise(min_confidence)]


def agreement_rate(local: Dict[str, bool], ref: Dict[str, bool]) -> float:
    """Fraction of shared keys where the two is_noise judgments agree."""
    keys = set(local) & set(ref)
    if not keys:
        return 0.0
    return sum(1 for k in keys if local[k] == ref[k]) / len(keys)


def sample_files(paths: Iterable[str], n: Optional[int], seed: int = 0) -> List[str]:
    """Deterministic random sample of *n* paths (all of them if n is None or >= len).

    Used by ``run --sample`` to spot-check a representative subset, unlike
    ``--limit`` which takes the first N in resolution order.
    """
    import random

    items = list(paths)
    if n is None or n >= len(items):
        return items
    return random.Random(seed).sample(items, n)  # noqa: S311 - seeded sampling, not crypto


def apply_pass2(emails, cache: Pass2Cache, min_confidence: float = 0.7):
    """Apply cached Pass-2 judgments to *emails* before indexing.

    Drops emails judged noise at/above *min_confidence* (the confident-noise
    prune that saves DB space) and injects the cached summary onto each kept,
    non-noise email. Emails with no cache row — or noise below the threshold —
    are KEPT untouched, so a partial/resumable cache never silently loses mail
    (zero-loss stays the default; only confident noise is removed). The raw
    ``.eml`` files remain on disk, so a drop is reversible by rebuilding.

    Returns ``(kept_emails, dropped_count)``. ``source_id`` is the file path.
    """
    kept = []
    dropped = 0
    for email in emails:
        mid, chash = email_identity(
            sender=getattr(email, "sender", "") or "",
            subject=getattr(email, "subject", "") or "",
            date=getattr(email, "date", None),
            body=getattr(email, "body", "") or "",
            message_id=getattr(email, "message_id", "") or "",
        )
        row = cache.get_resilient(
            file_sha256(email.source_id), message_id=mid, content_sha256=chash
        )
        if row is not None and row["is_noise"] and row["confidence"] >= min_confidence:
            dropped += 1
            continue
        if row is not None and not row["is_noise"] and row["summary"]:
            email.summary = row["summary"]
        kept.append(email)
    return kept, dropped


def inject_summaries(emails, cache: Pass2Cache) -> int:
    """Set ``.summary`` on each email whose source file has a kept (non-noise)
    cached summary. Returns how many were set. ``source_id`` is the file path."""
    n = 0
    for email in emails:
        mid, chash = email_identity(
            sender=getattr(email, "sender", "") or "",
            subject=getattr(email, "subject", "") or "",
            date=getattr(email, "date", None),
            body=getattr(email, "body", "") or "",
            message_id=getattr(email, "message_id", "") or "",
        )
        # Exact file-bytes match first, then fall back to stable identifiers so a
        # re-exported mailbox still reuses the cached summary.
        row = cache.get_resilient(
            file_sha256(email.source_id), message_id=mid, content_sha256=chash
        )
        if row is not None and not row["is_noise"] and row["summary"]:
            email.summary = row["summary"]
            n += 1
    return n
