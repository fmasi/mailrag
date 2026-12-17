"""Orchestrate one sync run: fetch -> judge -> index, skipping what is unavailable.

The defining property here is **spool-first stage skipping**. Onboarding is
right to fail fast — if Qdrant is down there is no point starting a six-hour
build. A scheduled sync is the opposite: it runs unattended on a laptop that
sleeps, moves between networks, and has Docker stopped half the time. So each
stage runs only if its backend answers, and a message that could not be judged
or indexed this run is simply picked up by the next one:

===================  =========================================================
Unavailable          Behaviour
===================  =========================================================
Network / IMAP       warn, exit cleanly, retry next tick
LLM endpoint         mail is still fetched and spooled; ``judged_at`` stays NULL
Qdrant               mail is still fetched and judged; ``indexed_at`` stays NULL
===================  =========================================================

Nothing is lost because the ledger records each stage separately, and nothing is
repeated because the Pass-2 cache and deterministic point ids make re-running a
stage over already-processed mail free.

The cursor is committed **per batch**, and it advances past a message that fails
to spool. A poison message parks with its error rather than blocking every later
message behind it forever — the one lesson worth taking from msgvault's sync.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional

from src.sync.accounts import AccountConfig
from src.sync.sources import Folder, MessageSource
from src.sync.spool import Spool, SpoolError
from src.sync.state import STATUS_FAILED, STATUS_OK, STATUS_PARTIAL, SyncState

log = logging.getLogger(__name__)

# How often a long judge sweep re-stamps its LM Studio claim (lmstudio_share).
_CLAIM_REFRESH_SECONDS = 600

# Commit the cursor every N spooled messages. Small enough that an interruption
# costs little re-fetching, large enough to keep SQLite writes off the hot path.
CURSOR_COMMIT_EVERY = 20

# Give up on a message after this many failed judge attempts. Without a bound a
# deterministically-failing message re-issues a real LLM call on every tick.
MAX_JUDGE_ATTEMPTS = 3


class PermanentIndexError(RuntimeError):
    """The index stage refused for a reason retrying cannot fix.

    A legacy collection or an index-policy mismatch needs an operator decision
    (usually one ``--recreate``). Treating it as a transient outage would hide a
    permanent failure behind a "deferred" line, silently, every cadence tick.
    """


@dataclass
class SyncReport:
    """What one run did — the payload behind the CLI's summary line."""

    account_id: str
    fetched: int = 0
    already_had: int = 0
    judged: int = 0
    indexed: int = 0
    errors: int = 0
    folders_synced: int = 0
    folders_reset: int = 0
    skipped_stages: List[str] = field(default_factory=list)
    messages: List[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        if self.skipped_stages or self.errors:
            return STATUS_PARTIAL
        return STATUS_OK

    def summary(self) -> str:
        parts = [
            f"fetched {self.fetched} (had {self.already_had})",
            f"judged {self.judged}",
            f"indexed {self.indexed}",
        ]
        if self.folders_reset:
            parts.append(f"{self.folders_reset} folder(s) re-enumerated")
        if self.errors:
            parts.append(f"{self.errors} error(s)")
        if self.skipped_stages:
            parts.append(f"skipped: {', '.join(self.skipped_stages)}")
        return "; ".join(parts)


def fetch_account(
    account: AccountConfig,
    source: MessageSource,
    state: SyncState,
    *,
    report: Optional[SyncReport] = None,
    limit: Optional[int] = None,
) -> SyncReport:
    """Fetch every in-scope folder into the spool, advancing cursors as it goes."""
    report = report or SyncReport(account_id=account.id)
    spool = Spool(account.resolved_spool_root())

    for listed in source.list_folders():
        if not account.wants(listed.role):
            continue
        try:
            folder = source.open_folder(listed)
        except Exception as exc:  # noqa: BLE001 — one bad folder must not end the run
            log.warning("skipping folder %s: %s", listed.name, exc)
            report.messages.append(f"folder {listed.name}: {exc}")
            report.errors += 1
            continue

        cursor, stored_generation = state.get_cursor(account.id, folder.name)
        if folder.generation and stored_generation and folder.generation != stored_generation:
            # The provider voided everything it previously told us (IMAP
            # UIDVALIDITY bump, mailbox recreated). Drop the cursor, keep the
            # ledger: re-enumeration then costs bandwidth, not LLM calls.
            log.info(
                "folder %s generation %s -> %s; re-enumerating",
                folder.name,
                stored_generation,
                folder.generation,
            )
            state.reset_folder(account.id, folder.name, folder.generation)
            cursor = None
            report.folders_reset += 1
        if cursor is None:
            cursor = source.initial_cursor(folder)

        report.folders_synced += 1
        cursor = _fetch_folder(account, source, state, spool, folder, cursor, report, limit=limit)
        state.set_cursor(
            account.id,
            folder.name,
            cursor,
            generation=folder.generation,
            role=folder.role.value,
        )
    return report


def _fetch_folder(account, source, state, spool, folder: Folder, cursor, report, *, limit=None):
    """Spool one folder's delta. Returns the cursor reached, committed periodically."""
    since_commit = 0
    for message in source.fetch_delta(folder, cursor):
        try:
            result = spool.write(message.raw)
        except SpoolError as exc:
            # Park it and move the cursor on regardless. A message that cannot be
            # parsed will never parse, and leaving the watermark behind it would
            # re-fetch it — and stall everything after it — on every future run.
            log.warning("could not spool %s/%s: %s", folder.name, message.source_uid, exc)
            # Record it before moving on, or the message vanishes: no ledger row,
            # no .eml, no UID anywhere, and --status honestly reporting 0 errors.
            # judged_at/indexed_at are pre-set so it never enters those stages.
            state.record_poison(
                account.id, folder=folder.name, source_uid=message.source_uid, error=str(exc)
            )
            report.messages.append(f"{folder.name}/{message.source_uid}: {exc}")
            report.errors += 1
            cursor = source.advance(cursor, message)
            continue

        if state.have_message(account.id, result.message_key):
            report.already_had += 1
        else:
            report.fetched += 1
        # Recorded either way: a second sighting retargets the row to the folder
        # it was most recently seen in without re-triggering any stage.
        state.record_fetched(
            account.id,
            message_key=result.message_key,
            content_sha256=result.content_sha256,
            message_id=result.message_id,
            folder=folder.name,
            source_uid=message.source_uid,
            eml_path=result.path,
            internal_date=message.internal_date.isoformat() if message.internal_date else None,
        )
        cursor = source.advance(cursor, message)

        since_commit += 1
        if since_commit >= CURSOR_COMMIT_EVERY:
            state.set_cursor(
                account.id,
                folder.name,
                cursor,
                generation=folder.generation,
                role=folder.role.value,
            )
            since_commit = 0
        if limit is not None and (report.fetched + report.already_had) >= limit:
            break
    return cursor


def judge_pending(
    account: AccountConfig,
    state: SyncState,
    *,
    profile,
    model: str,
    workers: int = 1,
    report: Optional[SyncReport] = None,
    run_pass_fn: Optional[Callable] = None,
    probe_fn: Optional[Callable] = None,
    share: Any = None,
) -> SyncReport:
    """Run the Pass-2 summarize/judge sweep over spooled-but-unjudged mail.

    Costs one LLM call per *new* email and nothing for anything the cache has
    already seen, so re-running after a failure is cheap. A dead endpoint marks
    the stage skipped rather than failing the run — the mail is already safely on
    disk, and the next tick will judge it.

    ``share`` coordinates the LM Studio this machine shares with other projects
    (``gate``/``refresh``/``release``, default :mod:`src.llm.lmstudio_share`).
    """
    report = report or SyncReport(account_id=account.id)
    pending = state.pending(account.id, "judged", since=account.index_since_bound())
    if not pending:
        return report

    by_path = {r["eml_path"]: r["message_key"] for r in pending if r["eml_path"]}
    # A spool file that no longer exists is deterministic: leaving it in the list
    # means the same failure at the same position on every future run, stalling
    # the account permanently now that indexing waits on judging.
    missing = [p for p in by_path if not os.path.exists(p)]
    if missing:
        # Terminal, not merely an error: the file is gone and no future run can
        # recover it. Recording an error but leaving the row pending made the
        # account permanently "partial", re-reported the same failure every tick,
        # and (because indexing waits on judging) blocked the row from indexing
        # forever.
        state.abandon(account.id, [by_path[p] for p in missing], "spooled file is missing")
        report.errors += len(missing)
        report.messages.append(f"{len(missing)} spooled file(s) missing; abandoned")
        for path in missing:
            del by_path[path]
    if not by_path:
        return report

    # LM Studio is shared with other projects, one large model at a time. The
    # first request below would load ours on demand, so ask first. A deferral
    # costs nothing: the mail stays spooled and the next tick judges it. It is
    # checked only when there is work, so an idle tick never touches the server.
    if share is None:
        from src.llm import lmstudio_share as share  # noqa: PLC0415

    reason = share.gate(model)
    if reason:
        log.info("judge deferred: %s", reason)
        report.skipped_stages.append("judge")
        report.messages.append(f"judge deferred: {reason} ({len(by_path)} message(s))")
        return report

    # Collected per path, because the aggregate counts cannot say WHICH files
    # succeeded — and with workers > 1 results do not arrive in input order.
    # Inferring it positionally (as this did) marks failed messages judged and
    # leaves successful ones pending, permanently, since judged_at is never
    # cleared. Found in review of #101.
    succeeded: List[str] = []
    errored_paths: List[str] = []
    unavailable_paths: List[str] = []
    # A backlog sweep can outlast the claim. Re-stamp it every few minutes from
    # the worker callbacks (several threads, hence the lock).
    last_refresh = [time.monotonic()]
    refresh_lock = threading.Lock()

    def on_outcome(path: str, outcome: str) -> None:
        with refresh_lock:
            if time.monotonic() - last_refresh[0] >= _CLAIM_REFRESH_SECONDS:
                last_refresh[0] = time.monotonic()
                share.refresh(model)
        if outcome in ("done", "cached"):
            succeeded.append(path)
        elif outcome == "unavailable":
            # The ENDPOINT failed, not this message. Recorded separately so it
            # cannot consume the message's retry budget.
            unavailable_paths.append(path)
        else:
            errored_paths.append(path)

    try:
        try:
            (run_pass_fn or _default_run_pass)(
                profile=profile,
                paths=list(by_path),
                model=model,
                workers=workers,
                on_outcome=on_outcome,
            )
        finally:
            # Give the server back as soon as the sweep ends, however it ended:
            # the request TTL unloads the model, the claim must not outlive it.
            share.release(model)
    except Exception as exc:  # noqa: BLE001 — an unreachable LLM is expected, not exceptional
        log.warning("judge stage unavailable (%s); %d message(s) deferred", exc, len(by_path))
        report.skipped_stages.append("judge")
        report.messages.append(f"judge deferred: {exc}")
        # Whatever completed before the failure is still durably cached, so
        # crediting it costs nothing and avoids re-paying for it next run. It
        # goes through the SAME credit helper as the success path — doing the
        # re-queue on only one branch is what stranded the completed prefix of a
        # died-mid-sweep run with permanently summary-less vectors.
        _credit_judged(account, state, [by_path[p] for p in succeeded if p in by_path], report)
        return report

    _credit_judged(account, state, [by_path[p] for p in succeeded if p in by_path], report)

    # Deterministic failures must not retry forever: each one is a real (possibly
    # paid) LLM call on every tick with nothing recording that it has already
    # failed a hundred times.
    if unavailable_paths:
        # A dead endpoint reports identically for every message, so this is a
        # stage outage however many messages it touched — not N failures.
        log.warning("judge endpoint unavailable for %d message(s)", len(unavailable_paths))
        report.skipped_stages.append("judge")
        deferred = len(by_path) - len(succeeded) - len(errored_paths)
        report.messages.append(f"judge deferred: endpoint unavailable ({deferred} message(s))")

    failed_keys = [by_path[p] for p in errored_paths if p in by_path]
    # Attempts are spent only on failures attributable to the MESSAGE. The
    # primary defence is classification (``classify_failure`` in llm/pass2.py);
    # this is the backstop for a transport failure that classification missed:
    # if EVERY message in a multi-message sweep failed and none succeeded, that
    # is far more likely to be the endpoint than N simultaneously-poison
    # messages, so nothing is charged. A lone failing message in a
    # single-message sweep is charged — otherwise a genuinely poison message
    # could never be abandoned.
    # A whole-sweep failure is ambiguous: the endpoint may be down, or every
    # remaining message may be poison — which is the STEADY STATE of this queue
    # once good mail drains. One tiny probe settles what the heuristic alone
    # cannot; without it, two deterministically-failing messages issue real LLM
    # calls every tick forever and pin the account at "partial".
    looks_like_an_outage = (
        len(by_path) > 1
        and not succeeded
        and len(errored_paths) == len(by_path)
        and not _endpoint_is_up(model, probe_fn)
    )
    if failed_keys and unavailable_paths:
        # The sweep stopped on an endpoint failure, so the same outage can have produced
        # these errors (a request in flight when the model went away). Record them, but
        # do not spend the messages' retry budget on them.
        for key in failed_keys:
            state.record_error(account.id, key, "pass-2 judge failed (endpoint unavailable)")
        report.errors += len(errored_paths)
        return report
    if failed_keys and looks_like_an_outage:
        for key in failed_keys:
            state.record_error(account.id, key, "pass-2 judge failed (whole sweep failed)")
        report.errors += len(errored_paths)
        report.skipped_stages.append("judge")
        return report
    if failed_keys:
        attempts = state.bump_attempts(account.id, failed_keys)
        exhausted = [k for k, n in attempts.items() if n >= MAX_JUDGE_ATTEMPTS]
        for key in failed_keys:
            state.record_error(account.id, key, "pass-2 judge failed")
        if exhausted:
            state.abandon(
                account.id, exhausted, f"pass-2 judge failed {MAX_JUDGE_ATTEMPTS}x; abandoned"
            )
            report.messages.append(
                f"{len(exhausted)} message(s) abandoned after {MAX_JUDGE_ATTEMPTS} judge failures"
            )
    report.errors += len(errored_paths)
    return report


def _endpoint_is_up(model: str, probe_fn: Optional[Callable] = None) -> bool:
    """One tiny completion against the configured endpoint. False if unreachable."""
    try:
        if probe_fn is not None:
            probe_fn(model)
        else:
            from src.llm.client import healthcheck  # noqa: PLC0415

            healthcheck(model=model)
        return True
    except Exception as exc:  # noqa: BLE001 — any failure means "cannot confirm it is up"
        log.info("judge endpoint probe failed (%s); treating the sweep as an outage", exc)
        return False


def _credit_judged(account, state, keys, report) -> None:
    """Record a successful judgment for these messages.

    There is no re-queue step here any more, and that is the point: a message
    that was indexed before its summary existed sits in ``INDEXED_UNJUDGED``, and
    the transition table sends it back to the index queue on the JUDGED event
    (see :mod:`src.sync.lifecycle`). Forgetting to do that on one of the two
    exit paths was defect #1 of the fourth review round; it is now not something
    a caller can forget, because a caller no longer does it.
    """
    if not keys:
        return
    requeued = sum(1 for r in state.rows(account.id, keys) if r["state"] == "indexed_unjudged")
    report.judged += state.mark_judged(account.id, keys)
    if requeued:
        report.messages.append(f"{requeued} message(s) re-queued for indexing with their summary")


def _default_run_pass(*, profile, paths, model, workers, on_outcome=None):
    """Bridge to the existing Pass-2 machinery, scoped to the delta's files."""
    from src.llm import client as llm_client  # noqa: PLC0415
    from src.llm import rubrics, summary  # noqa: PLC0415
    from src.llm.cache import Pass2Cache  # noqa: PLC0415
    from src.llm.pass2 import run_pass  # noqa: PLC0415
    from src.llm.provenance import describe_backend  # noqa: PLC0415
    from src.pipeline.pass2 import _make_load_email  # noqa: PLC0415

    cache = Pass2Cache(profile.pass2_cache)
    try:
        cl = llm_client.make_client()
        # Record WHICH judge produced these rows. Scheduled sync is the path this
        # matters most on: nobody is watching, so a model or quant change here
        # would otherwise be undetectable after the fact.
        prov = describe_backend(model=model, api_base=getattr(cl, "base_url", ""))
        log.info("judge: %s", prov.label())

        def summarize(email):
            return summary.parse_response(
                llm_client.chat(cl, model, rubrics.build_prompt(profile.rubric, email, 4000))
            )

        return run_pass(
            paths,
            cache,
            _make_load_email(4000),
            summarize,
            model,
            progress=False,
            workers=workers,
            on_outcome=on_outcome,
            provenance=prov,
        )
    finally:
        cache.close()


def index_pending(
    account: AccountConfig,
    state: SyncState,
    *,
    profile,
    embedder_factory: Callable[[], Any],
    report: Optional[SyncReport] = None,
    index_fn: Optional[Callable] = None,
    attach_fn: Optional[Callable] = None,
    require_judged: bool = True,
    embed_summary: bool = True,
) -> SyncReport:
    """Index spooled-but-unindexed mail into the account's collection, incrementally.

    Uses ``recreate=False``, which is only safe because point ids are
    deterministic and each email's existing points are deleted before its new
    ones land (issue #101, slice 1).

    ``embedder_factory`` is a zero-arg callable, not an embedder: building one
    loads a ~2 GB model onto the GPU, and every scheduled tick that finds nothing
    to index would otherwise pay for it. It is called only once the delta is known
    to be non-empty — below the early returns, immediately before the indexer.
    """
    report = report or SyncReport(account_id=account.id)
    # The lifecycle decides what is indexable — not an ad-hoc filter here. With a
    # judge stage configured, unjudged mail waits (so nothing is ever embedded
    # without its summary); without one it is indexed directly, and the
    # transition table re-queues it automatically if a judgment arrives later.
    since = account.index_since_bound()
    pending = state.pending(account.id, "indexed", judge_configured=require_judged, since=since)
    if require_judged:
        waiting = len(state.pending(account.id, "judged", since=since))
        if waiting:
            report.messages.append(f"{waiting} message(s) awaiting judge before indexing")

    by_path = {r["eml_path"]: r["message_key"] for r in pending if r["eml_path"]}
    missing = [p for p in by_path if not os.path.exists(p)]
    if missing:
        # Same terminal treatment as the judge stage. Without it the dead path is
        # handed to the loader, silently skipped, reported as a dedup loser (the
        # wrong cause), and re-loaded on every tick forever.
        state.abandon(account.id, [by_path[p] for p in missing], "spooled file is missing")
        report.errors += len(missing)
        report.messages.append(f"{len(missing)} spooled file(s) missing; abandoned")
        for path in missing:
            del by_path[path]
    if not by_path:
        return report

    # Attachment bytes go to the collection's store in the same stage that indexes
    # their text, and FIRST. Once a message is marked indexed nothing revisits it,
    # so a store write that failed after the index would be a message whose
    # attachments are searchable but can never be listed or fetched, with nothing
    # to say so (#160). Failing here defers the whole stage instead: the write is
    # idempotent, the next tick retries it, and it costs no model load.
    #
    # It also runs before the indexer's own refusal checks, so while Qdrant is
    # down or a collection is REFUSED each tick re-reads the pending files here.
    # That is a parse and a hash per message and no model. It writes nothing the
    # second time, and OCR runs only for small images not yet measured.
    try:
        stored = (attach_fn or _default_attach)(paths=list(by_path), collection=account.collection)
    except Exception as exc:  # noqa: BLE001 — sorted into refusal or outage just below
        if _attach_failure_is_permanent(exc):
            # Retrying cannot fix an unwritable directory, a corrupt index or a
            # missing collection. Deferred, it would stall indexing forever
            # behind a quiet "skipped" on every tick.
            log.error("attachment store refused: %s", exc)
            report.messages.append(f"attachment store REFUSED (needs operator action): {exc}")
            report.errors += 1
            return report
        log.warning("attachment store unavailable (%s); %d message(s) deferred", exc, len(by_path))
        report.skipped_stages.append("attachments")
        report.messages.append(f"attachment store deferred: {exc}")
        return report
    if stored:
        report.messages.append(f"stored {stored} new attachment(s)")

    # Below every early return: the delta is non-empty, so the model load is work
    # we are definitely going to use.
    embedder = embedder_factory()

    try:
        result = (index_fn or _default_index)(
            profile=profile,
            embedder=embedder,
            paths=list(by_path),
            collection=account.collection,
            embed_summary=embed_summary,
        )
    except PermanentIndexError as exc:
        # An operator-fixable refusal (legacy collection, policy mismatch). Filing
        # it as a transient outage would repeat it silently every cadence tick.
        log.error("index stage refused: %s", exc)
        report.messages.append(f"index REFUSED (needs operator action): {exc}")
        report.errors += 1
        return report
    except Exception as exc:  # noqa: BLE001 — Qdrant in Docker is routinely down
        log.warning("index stage unavailable (%s); %d message(s) deferred", exc, len(by_path))
        report.skipped_stages.append("index")
        report.messages.append(f"index deferred: {exc}")
        return report

    # (chunks, handled_keys) — handled means "the indexer is done with it",
    # which includes emails it deliberately DROPPED (confident noise) as well as
    # those it wrote. Marking only what was written would leave every pruned
    # noise email pending forever, re-loaded on every tick: a backlog that grows
    # and never drains. Only the dedup losers are left pending, and those
    # self-heal because their surviving twin is not in the next delta.
    chunks, handled_keys = result
    keys = [k for k in by_path.values() if k in handled_keys]
    # Anything the indexer did not account for cannot be retried into success:
    # its document was rejected, its body cleaned to nothing, or it lost a dedup
    # it will lose again. These are ABANDONED (terminal, with the reason
    # recorded, recoverable via --requeue) rather than left pending: leaving them
    # pending grew the per-tick load set forever while --status reported a
    # backlog that never drained, and a retried dedup loser re-adds the duplicate
    # chunk its twin's absence let it win.
    unhandled = [k for k in by_path.values() if k not in handled_keys]
    if unhandled:
        state.abandon(account.id, unhandled, "indexer produced no chunks for this message")
        report.errors += len(unhandled)
    skipped = len(unhandled)
    report.indexed += state.mark_indexed(account.id, keys)
    report.messages.append(f"indexed {chunks} chunk(s)")
    if skipped:
        report.messages.append(
            f"{skipped} message(s) deduped against existing mail (retry next run)"
        )
    return report


def _attach_failure_is_permanent(exc: Exception) -> bool:
    """Would the next tick only repeat this failure of the attachment step?

    Only failures of the STORE are listed. A bare ``ValueError`` is not: that is
    what a single message's unstorable header raises, and treating it as a
    refusal let one crafted email stop the whole account.
    """
    if isinstance(
        exc, (PermanentIndexError, PermissionError, NotADirectoryError, IsADirectoryError)
    ):
        return True
    if isinstance(exc, sqlite3.OperationalError):
        # Locked by a reader or out of disk: an outage. Read-only or unopenable:
        # nothing changes until someone fixes the directory.
        primary = (getattr(exc, "sqlite_errorcode", None) or 0) & 0xFF
        return primary in (sqlite3.SQLITE_READONLY, sqlite3.SQLITE_CANTOPEN)
    return isinstance(exc, sqlite3.DatabaseError)  # corrupt, or not a database


# Small inline images measured per run. Each costs ~0.05s of OCR, and the work
# list is everything in the store not yet measured, which after a build run with
# --no-classify is the whole backlog. Capped, it drains over a few runs instead
# of holding one tick for minutes.
ATTACH_CLASSIFY_PER_RUN = 500


def _default_attach(*, paths, collection) -> int:
    """Write the delta's attachment bytes to the collection's store.

    The same ingest ``mailrag attachments build`` runs, over the same files, so a
    store filled by sync and one filled by a build hold the same rows. Returns
    the number of rows this call added, so a repeat reports nothing. Safe to
    repeat: blobs are content-addressed and a (message, sha256) row is inserted
    once.
    """
    from src.attachments.classify import classify_blobs  # noqa: PLC0415
    from src.attachments.ingest_eml import ingest_eml  # noqa: PLC0415
    from src.attachments.location import resolve_attach_store  # noqa: PLC0415
    from src.attachments.store import AttachmentStore  # noqa: PLC0415

    if not collection:
        # No collection resolves to the store ROOT: the pre-split shared layout,
        # where one corpus could list another's files.
        raise PermanentIndexError(
            "an account needs a collection before its attachments can be stored"
        )

    store = AttachmentStore(resolve_attach_store(collection=collection))
    try:
        # Before the first row: a store sync starts from empty holds recent mail
        # only, and the tools must keep saying so until a build covers the rest.
        store.mark_partial()
        before = store.count()
        counts = ingest_eml(paths, store)
        added = store.count() - before
        if counts["bad_parts"] or counts["skipped"]:
            # Counts only: which message, and what was in it, stays out of the log.
            log.warning(
                "attachment ingest: %d part(s) could not be stored, %d message(s) unreadable",
                counts["bad_parts"],
                counts["skipped"],
            )
        try:
            # The cheap measurement the boilerplate filter reads. Not fatal: it
            # works from the store's unmeasured blobs, and neither a failure nor
            # a missing OCR engine records anything, so a later run redoes it.
            classify_blobs(store, limit=ATTACH_CLASSIFY_PER_RUN)
        except Exception as exc:  # noqa: BLE001
            log.warning("attachment classify skipped (%s); retried on the next run", exc)
    finally:
        store.close()
    return added


def _default_index(*, profile, embedder, paths, collection, embed_summary=True):
    """Load the delta's files and append them to the collection.

    Returns ``(chunks, indexed_message_keys)``. The guards are checked BEFORE the
    expensive load/pass-2/OCR work, so a permanent refusal costs one round trip
    rather than re-doing the whole delta on every scheduled tick.
    """
    from src.data.loaders.mail_archive_x import MailArchiveXLoader  # noqa: PLC0415
    from src.data.noise_filter import NoiseFilter  # noqa: PLC0415
    from src.indexing.attachment_docs import build_attachment_documents  # noqa: PLC0415
    from src.indexing.contextual_index import build_contextual_index  # noqa: PLC0415
    from src.indexing.policy import describe_mismatch, policy_fingerprint  # noqa: PLC0415
    from src.ingest import hybrid_qdrant as hq  # noqa: PLC0415
    from src.llm.cache import Pass2Cache  # noqa: PLC0415
    from src.llm.pass2 import apply_pass2  # noqa: PLC0415
    from src.pipeline import pass1  # noqa: PLC0415

    # Fail fast on the operator-fixable refusals, before any work is done.
    client = hq.get_client(profile.qdrant_url)
    if hq.has_legacy_points(client, collection):
        raise PermanentIndexError(
            f"collection '{collection}' predates deterministic point ids; appending would "
            "duplicate every chunk. Rebuild once with `mailrag index --recreate`."
        )
    existing_policy = hq.collection_policy(client, collection)
    incoming = policy_fingerprint(
        chunk_size=profile.chunk_size,
        chunk_overlap=profile.chunk_overlap,
        embed_summary=embed_summary,
        embedder_name=type(embedder).__name__,
        dim=getattr(embedder, "dim", 1024),
    )
    if existing_policy and existing_policy != incoming:
        raise PermanentIndexError(describe_mismatch(collection, existing_policy, incoming))

    emails = MailArchiveXLoader(eml_files=list(paths)).load()
    loaded_keys = {e.message_key() for e in emails}
    emails, _stats = pass1.run(emails, NoiseFilter.from_project_rules())

    if profile.pass2_cache:
        cache = Pass2Cache(profile.pass2_cache)
        try:
            emails, _dropped = apply_pass2(emails, cache)
        finally:
            cache.close()

    # Everything that reached the indexer. Anything in `loaded_keys` but not here
    # was deliberately dropped (confident noise, pass-1 rules) and is DONE — not
    # pending. Anything here that produces no chunks lost the corpus-wide dedup
    # and should be retried, so it is excluded from `handled` below.
    reached_indexer = {e.message_key() for e in emails}

    # Mail that was indexed earlier and has now been judged confident noise (or
    # dropped by pass-1) still has points in the collection. Nothing else will
    # ever revisit it — indexed_at is write-once and it can never re-enter a
    # delta — so its points must be removed here or the prune silently fails to
    # prune and noise stays searchable forever.
    dropped = loaded_keys - reached_indexer
    if dropped:
        removed = hq.delete_by_message_keys(client, collection, dropped)
        if removed:
            log.info("removed points for %d message(s) dropped before indexing", removed)

    attachment_docs = build_attachment_documents(
        [e.source_id for e in emails if getattr(e, "source_id", None)],
        extractor_name="tesseract",
    )
    result = build_contextual_index(
        emails,
        collection=collection,
        embedder=embedder,
        chunk_size=profile.chunk_size,
        chunk_overlap=profile.chunk_overlap,
        embed_summary=embed_summary,
        recreate=False,  # incremental — see issue #101 slice 1
        qdrant_url=profile.qdrant_url,
        apply_noise_filter=False,
        extra_docs=attachment_docs,
    )
    # handled = written  ∪  deliberately dropped  ∪  unparseable-at-load.
    # Only the dedup losers stay pending.
    # handled = everything this run is DONE with, whatever the outcome: written,
    # deliberately dropped, rejected by the splitter, or absorbed by the in-run
    # dedup. Nothing is left pending, because nothing pending here would ever
    # succeed on a later identical attempt.
    handled = loaded_keys | reached_indexer | set(result.failed_message_keys)
    if result.failed_message_keys:
        log.warning(
            "%d document(s) could not be split and were skipped", len(result.failed_message_keys)
        )
    return result.chunks, handled


def sync_account(
    account: AccountConfig,
    *,
    state: SyncState,
    source_factory: Callable[[AccountConfig], MessageSource],
    profile=None,
    embedder_factory: Optional[Callable[[], Any]] = None,
    model: str = "",
    workers: int = 1,
    fetch_only: bool = False,
    limit: Optional[int] = None,
    embed_summary: bool = True,
) -> SyncReport:
    """Run one full sync for one account. Never raises for an expected outage.

    The run record is opened first and always closed, so ``--status`` can tell
    "never ran" from "ran and failed" — and a run killed mid-flight is superseded
    by the next one rather than blocking it.
    """
    report = SyncReport(account_id=account.id)
    run_id = state.start_run(account.id)
    source = None
    try:
        try:
            source = source_factory(account)
            fetch_account(account, source, state, report=report, limit=limit)
        except Exception as exc:  # noqa: BLE001 — no network is normal on a laptop
            log.warning("fetch stage unavailable (%s)", exc)
            report.skipped_stages.append("fetch")
            report.messages.append(f"fetch deferred: {exc}")
        finally:
            if source is not None:
                source.close()

        # Stages below still run on whatever is already spooled, so an outage in
        # one stage never strands mail that an earlier run fetched.
        judged_configured = bool(model)
        if not fetch_only and profile is not None:
            if judged_configured:
                judge_pending(
                    account, state, profile=profile, model=model, workers=workers, report=report
                )
            elif state.pending(account.id, "judged", since=account.index_since_bound()):
                # Without a model there IS no judge stage. Say so — reporting a
                # clean "ok" while silently indexing unjudged mail hides the
                # single most consequential thing about the run.
                report.skipped_stages.append("judge (no --model)")
        if not fetch_only and profile is not None and embedder_factory is not None:
            index_pending(
                account,
                state,
                profile=profile,
                embedder_factory=embedder_factory,
                report=report,
                # With no judge stage configured, waiting for judgments that will
                # never come would mean never indexing at all.
                require_judged=judged_configured,
                embed_summary=embed_summary,
            )

        state.finish_run(
            run_id,
            status=report.status,
            fetched=report.fetched,
            judged=report.judged,
            indexed=report.indexed,
            errors=report.errors,
            message="; ".join(report.messages)[:2000],
        )
    except Exception as exc:  # noqa: BLE001 — last resort: never leave a run 'running'
        state.finish_run(run_id, status=STATUS_FAILED, message=str(exc))
        raise
    return report
