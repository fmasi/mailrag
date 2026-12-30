"""`mailrag` command-line entry: `onboard`, `ask`, and pipeline subcommands.

Run as `python -m src.cli ...` (the repo-root `mailrag` shim wraps this). Poetry
stays package-mode=false, so no console_scripts are installed.

Verbs form a cost-ordered ladder (see docs/VERBS.md):
    scope · measure · tag · scan · judge · calibrate · summarize · prune · index · ask
Older names (select/profile/pass1/explore/pass2/build/query) remain as hidden
aliases for one release.
"""

import argparse
import datetime
import functools
import os
import shlex
import sys

from dotenv import load_dotenv

from src.attachments.location import DEFAULT_ATTACH_STORE as _DEFAULT_ATTACH_STORE
from src.attachments.store import AttachmentStore
from src.data.loaders.mail_archive_x import MailArchiveXLoader
from src.data.noise_filter import NoiseFilter
from src.ingest.embedder import BgeM3Embedder  # module-level so tests patch src.cli.BgeM3Embedder
from src.ingest.local_source import resolve_index_files
from src.llm import calibration as calibration_lib
from src.persona import executor as persona_executor
from src.persona import registry as persona_registry
from src.persona import runner as persona_runner
from src.persona import wizard as persona_wizard
from src.pipeline import build as build_stage
from src.pipeline import calibrate as calibrate_stage
from src.pipeline import explore as explore_stage
from src.pipeline import judge as judge_stage
from src.pipeline import pass1
from src.pipeline import pass2 as pass2_stage
from src.pipeline import profile as profile_stage
from src.pipeline import prune as prune_stage
from src.pipeline import select as select_stage
from src.profile import CorpusProfile, ProfileChangedError


def _add_profile_arg(p):
    p.add_argument("--profile", required=True, help="path to the corpus profile JSON")


def _cmd_tag(args):
    prof = CorpusProfile.load(args.profile)
    kept, _ = resolve_index_files(prof.resolved_root(), prof.selection_rules, None)
    emails = MailArchiveXLoader(eml_files=kept).load()
    _, stats = pass1.run(emails, NoiseFilter.from_project_rules())
    print(f"tag: dropped {stats.dropped}; kept {stats.kept}; tagged {stats.tagged}")
    return 0


def _cmd_index(args):
    prof = CorpusProfile.load(args.profile)
    res = build_stage.run(
        prof,
        # lazy: build reads the mail and extracts the attachments first, a long
        # stretch with no use for ~2 GB of loaded weights.
        embedder=BgeM3Embedder(device="mps", use_fp16=True, lazy=True),
        recreate=args.recreate,
        limit=args.limit,
        embed_summary=args.embed_summary,
        noise_min_confidence=args.noise_confidence,
        allow_legacy_append=args.allow_legacy_append,
    )
    # Deliberately does not write the profile back: build only READS it. It used
    # to save the copy it had loaded before an hours-long run, which reverted a
    # calibrate that finished in between. save() merges now, so that particular
    # loss cannot recur, but a command that changes nothing has nothing to save.
    print(f"DONE: {res.chunks} chunks -> '{res.collection}'")
    return 0


def _cmd_measure(args):
    prof = CorpusProfile.load(args.profile)
    rep = profile_stage.run(prof, set_profile=True)
    prof.save(args.profile)
    print(f"suggested chunk_size = {rep.suggested_chunk_size} (bodies {rep.bodies})")
    return 0


def _cmd_summarize(args):
    prof = CorpusProfile.load(args.profile)
    if not prof.rubric:
        raise ValueError("profile has no rubric set")
    cal = prof.calibration
    calibrated = cal is not None and cal.get("rubric") == prof.rubric and cal.get("passed")
    if not args.force and not calibrated:
        print(
            f"error: rubric '{prof.rubric}' is not calibrated; run "
            f"`mailrag calibrate --profile {args.profile} --model {args.model}` "
            f"first (or pass --force)",
            file=sys.stderr,
        )
        return 2
    counts = pass2_stage.run(prof, model=args.model, workers=args.workers, limit=args.limit)
    print(f"summarize: {counts}")
    return 0


def _cmd_judge(args):
    prof = CorpusProfile.load(args.profile)
    if not prof.rubric:
        raise ValueError("profile has no rubric set")
    cal = prof.calibration
    calibrated = cal is not None and cal.get("rubric") == prof.rubric and cal.get("passed")
    if not args.force and not calibrated:
        print(
            f"error: rubric '{prof.rubric}' is not calibrated; run "
            f"`mailrag calibrate --profile {args.profile} --model {args.model}` "
            f"first (or pass --force)",
            file=sys.stderr,
        )
        return 2
    scan_json = args.scan_json or (args.profile.rsplit(".", 1)[0] + ".scan.json")
    try:
        counts = judge_stage.run(
            prof,
            model=args.model,
            scan_json=scan_json,
            min_score=args.min_score,
            workers=args.workers,
        )
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"judge: {counts}")
    return 0


def _cmd_prune(args):
    prof = CorpusProfile.load(args.profile)
    if not prof.blacklist:
        prof.blacklist = args.profile.rsplit(".", 1)[0] + ".blacklist.txt"
    hashes, preview = prune_stage.collect(
        prof, source=args.source, min_confidence=args.min_confidence
    )
    if not hashes:
        print("prune: nothing to blacklist")
        return 0
    print(f"prune: {len(hashes)} files would be blacklisted (source={args.source}); sample:")
    for line in preview:
        print(f"  {line}")
    if not args.yes:
        print(f"dry run — re-run with --yes to write {prof.blacklist}")
        return 0
    n = prune_stage.run(
        prof, source=args.source, min_confidence=args.min_confidence, confirm=lambda p: True
    )
    prof.save(args.profile)
    print(f"prune: blacklisted {n} -> {prof.blacklist}")
    return 0


def _cmd_calibrate(args):
    prof = CorpusProfile.load(args.profile)
    if not prof.rubric:
        raise ValueError("profile has no rubric set")
    report = calibrate_stage.run(
        prof,
        model=args.model,
        sample=args.sample,
        seed=args.seed,
        workers=args.workers,
        progress=True,
    )
    print(calibration_lib.format_report(report))
    # passed=True records only that calibration was RUN for this rubric (the gate is
    # a forcing-function to make the human read the buckets above, not an automatic
    # quality verdict). The human reads false-noise/false-keep and decides; --force
    # skips the gate entirely.
    if prof.calibration:
        print(f"  (overwriting previous calibration for rubric '{prof.calibration.get('rubric')}')")
    prof.calibration = {
        "rubric": report.rubric,
        "passed": True,
        "noise_rate": report.noise_rate,
        "sample": report.sample,
        "false_noise": len(report.false_noise),
        "false_keep": len(report.false_keep),
        "at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    prof.save(args.profile)
    print(f"\ncalibration recorded for rubric '{report.rubric}' -> {args.profile}")
    return 0


def _cmd_scope(args):
    prof = CorpusProfile.load(args.profile)
    select_stage.run(prof)
    prof.save(args.profile)
    print(f"selected {len(prof.selection_rules)} rule(s) -> {args.profile}")
    # Report the consequence immediately. A skip and an oversight are
    # indistinguishable once the profile is saved, and a real corpus lost 16% of
    # its mail to choices nobody ever saw totalled up.
    from src.ingest.coverage import coverage, render

    print()
    print(render(coverage([prof], prof.resolved_root()), limit=8))
    return 0


def _cmd_coverage(args):
    """Report how much mail the profiles claim, and what none of them do."""
    from src.ingest.coverage import coverage, load_profiles, render

    profiles = load_profiles(args.profile)
    if not profiles:
        print("no readable profiles given (--profile can be repeated)")
        return 1
    root = args.root or profiles[0].resolved_root()
    print(render(coverage(profiles, root), limit=args.limit))
    return 0


def _configure_coverage(p):
    p.add_argument(
        "--profile",
        action="append",
        required=True,
        help="corpus profile (repeat to check several against one root)",
    )
    p.add_argument("--root", default=None, help="corpus root (default: the first profile's)")
    p.add_argument("--limit", type=int, default=12, help="unclaimed folders to list")


def _cmd_scan(args):
    prof = CorpusProfile.load(args.profile)
    default_json = args.profile.rsplit(".", 1)[0] + ".scan.json"
    out = args.json or default_json
    try:
        report = explore_stage.run(
            prof,
            json_path=out,
            clusters=args.clusters,
            seed=args.seed,
            limit=args.limit,
            force_fresh=args.fresh,
            qdrant_url=args.qdrant_url,
            top=args.top,
            profile_path=args.profile,
        )
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(explore_stage.format_report(report, top=args.top))
    print(f"wrote {out}")
    return 0


_LLM_STEPS = {"calibrate", "summarize", "judge"}


def _cmd_run(args):
    reg = persona_registry.load_registry()
    try:
        persona = reg.get(args.persona)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    needs_model = any(s.verb in _LLM_STEPS for s in persona.steps)
    if needs_model and not args.model:
        print(f"error: persona '{persona.name}' has LLM steps; pass --model", file=sys.stderr)
        return 2
    handlers = persona_runner.build_handlers(
        profile_path=args.profile, model=args.model, workers=args.workers, limit=args.limit
    )
    missing = persona_executor.missing_handlers(persona, handlers)
    if missing:
        print(
            f"error: persona '{persona.name}' needs verb(s) not yet implemented: "
            f"{', '.join(missing)} (coming in the persona engine). "
            f"Try 'llm-none' or 'llm-all'.",
            file=sys.stderr,
        )
        return 2
    prof = CorpusProfile.load(args.profile)
    print(f"running persona '{persona.name}' ({persona.label})")
    persona_executor.run_persona(
        prof,
        persona,
        handlers,
        on_step=lambda s: print(f"  ▶ {s.verb}"),
        on_skip=lambda s: print(f"  – skip {s.verb} (optional)"),
    )
    prof.save(args.profile)
    print(f"persona '{persona.name}' complete -> {args.profile}")
    return 0


def _cmd_wizard(args):
    if args.classic:
        return persona_wizard.run_wizard(args.profile, model=args.model, limit=args.limit)
    # Default: the full-screen Textual app (src/tui). Imported lazily so the
    # classic path and the rest of the CLI never pay the textual import.
    from src.tui.app import run_tui

    return run_tui(args.profile, model=args.model, limit=args.limit)


def _cmd_onboard(args):
    from src.onboard import run_onboard

    report = run_onboard(
        args.source,
        collection=args.collection,
        chunk_size=args.chunk_size,
        queries_path=args.queries,
        validate=not args.no_validate,
        limit=args.limit,
        noise_min_confidence=args.noise_confidence,
        model=args.model,
        qdrant_url=args.qdrant_url,
    )
    print(report.one_line())
    return 0


def _cmd_import(args):
    from src.ingest.mbox_import import DEFAULT_SKIP_LABELS, import_mbox

    report = import_mbox(
        args.sources,
        args.into,
        args.collection,
        skip_labels=() if args.keep_all else DEFAULT_SKIP_LABELS,
    )
    print(
        f"imported: {report.written} new, {report.already_present} already there, "
        f"{report.unparseable} unreadable, {report.duplicates} repeated in the input"
    )
    if report.ignored_members:
        print(f"ignored {report.ignored_members} zip member(s) that are not .mbox files")
    if report.oddities["unsplit"]:
        print(
            f"{report.oddities['unsplit']} separator-like line(s) kept inside a message "
            "(no blank line before them): check the export if mail seems missing"
        )
    if report.oddities["leading"]:
        print(f"content before the first message dropped in {report.oddities['leading']} file(s)")
    if report.qdrant_unchecked:
        print("Qdrant not reachable: check no collection of this name exists before indexing")
    skipped = ", ".join(f"{label} {n}" for label, n in sorted(report.skipped.items()))
    print(f"skipped by label: {skipped or 'none'}")
    print(f"next: mailrag index --profile {shlex.quote(report.profile_path)}")
    return 0


def _cmd_ask(args):
    from src.onboard import latest_manifest_collection

    prof = CorpusProfile.load(args.profile) if args.profile else None
    collection = (
        args.collection or (prof.collection if prof else None) or latest_manifest_collection()
    )
    if not collection:
        print(
            "no collection given and no manifest found; run `mailrag onboard` first",
            file=sys.stderr,
        )
        return 2
    # Resolve the Qdrant URL explicitly rather than letting the query path read
    # QDRANT_URL from .env: that var targets the container (host.docker.internal)
    # and is unresolvable on the host (#29). Precedence: flag > profile > localhost.
    qdrant_url = args.qdrant_url or (prof.qdrant_url if prof else None) or "http://localhost:6333"
    from src.llm.answer import answer_from_threads
    from src.query.hybrid import build_hybrid_searcher

    searcher = build_hybrid_searcher(collection, mode="hybrid", qdrant_url=qdrant_url)
    contexts = searcher.search_threads(args.text)
    print(answer_from_threads(args.text, contexts, k=args.k))
    return 0


def _configure_onboard(p):
    p.add_argument("source")
    p.add_argument("--collection", default=None)
    p.add_argument("--chunk-size", type=int, default=None)
    p.add_argument("--queries", default=None)
    p.add_argument("--no-validate", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--noise-confidence", type=float, default=0.7)
    p.add_argument("--model", default=None)
    p.add_argument("--qdrant-url", default="http://localhost:6333")


def _configure_ask(p):
    p.add_argument("text")
    p.add_argument("--collection", default=None)
    p.add_argument(
        "--profile", default=None, help="corpus profile JSON; supplies collection + qdrant_url"
    )
    p.add_argument(
        "--qdrant-url",
        default=None,
        help="override Qdrant URL (default: profile, else http://localhost:6333)",
    )
    p.add_argument("--k", type=int, default=3)


def _cmd_usage(args):
    """Report what the MCP tools are actually used for (see usage_report)."""
    from src.mcp_server.usage import resolve_usage_log
    from src.mcp_server.usage_report import load, render, summarise

    path = args.log or resolve_usage_log()
    if path is None:
        print("usage logging is disabled (MAILRAG_MCP_USAGE_LOG)")
        return 0
    print(render(summarise(load(os.path.expanduser(path))), limit=args.limit))
    return 0


def _configure_usage(p):
    p.add_argument("--log", default=None, help="usage log path (default: $MAILRAG_MCP_USAGE_LOG)")
    p.add_argument("--limit", type=int, default=5, help="rows per detail section")


def _cmd_mcp(args):
    """Run the stdio MCP server exposing search_email / answer_question.

    ``--collection`` is passed to the server as its session default (never put in
    the environment, which is shared by the whole process); ``--qdrant-url`` goes
    through the environment, mirroring `mailrag ask`."""
    if args.qdrant_url:
        os.environ["MAILRAG_QDRANT_URL"] = args.qdrant_url
    from src.mcp_server.server import serve

    # The collection goes in as this server's session default, not into the
    # environment: the env is process-wide and would leak across sessions.
    serve(args.collection)  # blocks, serving over stdio until the client disconnects
    return 0


def _configure_mcp(p):
    p.add_argument(
        "--collection",
        default=None,
        help="collection to serve (default: $MAILRAG_COLLECTION or latest manifest)",
    )
    p.add_argument(
        "--qdrant-url",
        default=None,
        help="Qdrant URL (default: $MAILRAG_QDRANT_URL / $QDRANT_URL, else localhost)",
    )


def _configure_index(p):
    _add_profile_arg(p)
    p.add_argument(
        "--recreate",
        action="store_true",
        help="drop and rebuild the collection; omit to index INCREMENTALLY "
        "(each email's existing chunks are replaced, so re-running is safe)",
    )
    p.add_argument(
        "--allow-legacy-append",
        action="store_true",
        help="append into a collection built before deterministic ids even though "
        "that duplicates every chunk (default: refuse and ask for one --recreate)",
    )
    p.add_argument("--limit", type=int, default=None)
    p.add_argument(
        "--embed-summary",
        action="store_true",
        help="consume the summarize cache: drop confident noise and embed summaries",
    )
    p.add_argument(
        "--noise-confidence",
        type=float,
        default=0.7,
        help="with --embed-summary, drop noise at/above this confidence",
    )


def _configure_summarize(p):
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "stop after this many UNCACHED emails (cached ones are free and do not "
            "count) — bounds a paid run, since the sweep is resumable and the "
            "remainder can finish on another endpoint"
        ),
    )
    _add_profile_arg(p)
    p.add_argument("--model", required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--force", action="store_true", help="run even if the rubric is not calibrated")


def _configure_calibrate(p):
    _add_profile_arg(p)
    p.add_argument("--model", required=True)
    p.add_argument("--sample", type=int, default=200)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--workers", type=int, default=4)


def _configure_scan(p):
    _add_profile_arg(p)
    p.add_argument(
        "--clusters",
        type=int,
        default=None,
        help="number of clusters (default: heuristic from corpus size)",
    )
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument(
        "--fresh",
        action="store_true",
        help="force fresh BGE-M3 embed, skip reusing the Qdrant collection",
    )
    p.add_argument("--qdrant-url", default=None)
    p.add_argument("--json", default=None, help="output path (default: <profile-stem>.scan.json)")
    p.add_argument("--top", type=int, default=15, help="rows printed")


def _configure_run(p):
    _add_profile_arg(p)
    p.add_argument(
        "--persona", required=True, help="persona name (see personas.yaml / docs/VERBS.md)"
    )
    p.add_argument("--model", default=None, help="LLM model for calibrate/summarize steps")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="cap the corpus for scan/summarize/index — fast end-to-end test",
    )


def _configure_wizard(p):
    _add_profile_arg(p)
    p.add_argument(
        "--model", default=None, help="LLM model for the LLM steps (else you're prompted)"
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="cap the corpus for scan/summarize/index — fast end-to-end test",
    )
    p.add_argument(
        "--classic",
        action="store_true",
        help="use the legacy line-by-line prompt flow instead of the full-screen TUI",
    )


def _configure_judge(p):
    _add_profile_arg(p)
    p.add_argument("--model", required=True)
    p.add_argument(
        "--scan-json",
        default=None,
        help="scan artifact to read suspects from (default: <profile-stem>.scan.json)",
    )
    p.add_argument(
        "--min-score",
        type=float,
        default=0.6,
        help="judge threads in clusters scoring at/above this",
    )
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--force", action="store_true", help="run even if the rubric is not calibrated")


def _configure_prune(p):
    _add_profile_arg(p)
    p.add_argument(
        "--from",
        dest="source",
        required=True,
        choices=["tag", "judge", "summarize"],
        help="drop source: tag (regex), or the judge/summarize verdict cache",
    )
    p.add_argument("--min-confidence", type=float, default=0.7)
    p.add_argument(
        "--yes", action="store_true", help="write the blacklist (without it, dry-run preview only)"
    )


from src.attachments.build import CLASSIFY_MAX_SIZE as _CLASSIFY_MAX_SIZE  # noqa: E402


def _attach_store_for(args, collection: str) -> str:
    """Per-collection store path, unless --store was given explicitly.

    Attachment stores are separate directories per corpus so that a work corpus
    and a personal one cannot surface each other's files. The profile already
    names its collection, so the build needs no extra flag.
    """
    from src.attachments.location import resolve_attach_store

    # An explicit --store is an escape hatch and wins outright: the caller has
    # named a directory, so there is nothing left to infer.
    explicit = getattr(args, "store", None)
    if explicit and explicit != _DEFAULT_ATTACH_STORE:
        return explicit
    if not collection:
        raise ValueError(
            "this verb needs --collection: attachment stores are separate per corpus, "
            "so there is no shared store to read from"
        )
    # The same resolution the MCP server and sync use, $RAG_ATTACH_STORE included.
    # Building into ~/.mailrag while the server read from the env override left
    # the two looking at different directories.
    return os.path.expanduser(resolve_attach_store(collection=collection))


def _cmd_attachments_build(args):
    from src.attachments.build import build_store
    from src.onboard import record_profile_for_collection

    prof = CorpusProfile.load(args.profile)
    # Register the collection -> profile mapping that grep scoping relies on.
    record_profile_for_collection(prof.collection, args.profile)
    counts = build_store(
        prof,
        _attach_store_for(args, prof.collection),
        limit=args.limit,
        classify=not args.no_classify,
        extractor=args.extractor,
        classify_max_size=args.classify_max_size,
    )
    classified = counts.pop("classified")
    counts.pop("complete")
    print(f"attachments: {counts}")
    if classified is not None:
        print(f"classified: {classified}")
    return 0


def _cmd_attachments_list(args):
    store = AttachmentStore(_attach_store_for(args, args.collection))
    try:
        metas = store.list_for(thread_id=args.thread_id, message_id=args.message_id)
    finally:
        store.close()
    for m in metas:
        print(f"{m.sha256}  {m.size:>9}  {m.mime:<28}  {m.filename}")
    print(f"({len(metas)} attachment(s))")
    return 0


def _cmd_attachments_get(args):
    store = AttachmentStore(_attach_store_for(args, args.collection))
    try:
        f = store.fetch(args.sha256, extractor=args.extractor, force=args.force)
        if args.out:
            with open(args.out, "wb") as fh:
                fh.write(store.get_bytes(args.sha256))
            print(f"wrote {f['size']} bytes -> {args.out}")
        elif args.text:
            print(f"[{f['text_status']}] {f['filename']} ({f['mime']})")
            print(f["text"])
        else:
            print(
                f"{f['filename']} ({f['mime']}, {f['size']} bytes) "
                f"text_status={f['text_status']} path={f['path']}"
            )
    finally:
        store.close()
    return 0


def _cmd_collection_delete(args):
    """Remove one collection and what belongs only to it (dry run without --yes)."""
    from src import collection_delete
    from src.terminal_text import printable

    plan = collection_delete.plan_delete(
        args.name,
        qdrant_url=args.qdrant_url,
        accounts_path=args.accounts,
        profile_path=args.profile,
    )
    # Before anything goes: a run that is stopped must leave the list behind.
    for line in collection_delete.render(plan, dry_run=not args.yes):
        print(printable(line), flush=True)
    if plan.empty:
        print(f"nothing here belongs to a collection named {args.name!r}")
        return 1
    if not args.yes:
        print("dry run: nothing was deleted. Run again with --yes to delete")
        return 0
    collection_delete.execute(plan)
    print("done: everything listed under 'removing' is gone")
    return 0


def _sync_state_path(args):
    from src.sync.state import SyncState  # noqa: PLC0415

    return SyncState(os.path.expanduser(args.state or "~/.mailrag/sync_state.db"))


def _sync_accounts(args):
    """The accounts this invocation targets, with actionable errors when there are none."""
    from src.sync.accounts import load_accounts  # noqa: PLC0415

    accounts = load_accounts(args.accounts)
    if not accounts:
        path = args.accounts or "~/.mailrag/accounts.yaml"
        raise SystemExit(
            f"no accounts configured in {path}.\n"
            "Create it with an entry like:\n\n"
            "accounts:\n"
            "  - id: personal\n"
            "    source: imap\n"
            "    host: imap.mail.me.com\n"
            "    login: you@example.com\n"
            "    secret: keychain:mailrag.imap.personal\n"
            "    collection: personal\n"
            "    profile: ~/.mailrag/personal.json\n"
            "    spool_root: ~/mail/personal/incoming\n"
        )
    if args.account:
        chosen = [a for a in accounts if a.id == args.account]
        if not chosen:
            known = ", ".join(a.id for a in accounts)
            raise SystemExit(f"no account {args.account!r}; known: {known}")
        return chosen
    return accounts


def _cmd_sync(args):
    """Fetch new mail into the spool, then judge and index the delta."""
    from datetime import datetime, timezone  # noqa: PLC0415

    state = _sync_state_path(args)
    try:
        try:
            accounts = _sync_accounts(args)
        except (Exception, SystemExit) as exc:
            if not args.check_source:
                raise
            # Exit 1 means "mail is waiting"; an account that no longer resolves is
            # "could not look". The text names accounts and paths, never secrets.
            print(f"  WARNING: could not check the mailbox: {exc}")
            return 2

        if args.check_source and not args.status:
            raise ValueError("--check-source goes with --status")

        if args.status:
            checks = set()
            from src.sync.health import health_warnings  # noqa: PLC0415

            for account in accounts:
                st = state.status(account.id, since=account.index_since_bound())
                last = st["last_run"]
                print(f"\n{account.id}  ->  collection '{account.collection}'")
                for f in st["folders"]:
                    print(
                        f"  {f['name']:<24} role={f['role']:<8} "
                        f"cursor={f['cursor_kind'] or '(none)'} last_sync={f['last_sync_at'] or '-'}"
                    )
                c = st["counts"]
                print(
                    f"  messages: {c['total']} total, {c['done']} done, "
                    f"{c['pending_judge']} awaiting judge, {c['pending_index']} awaiting index, "
                    f"{c['errors']} error(s)"
                )
                if c.get("held_back"):
                    print(
                        f"  {c['held_back']} older than index_since {account.index_since}: "
                        "downloaded, held back from judge and index"
                    )
                if c.get("abandoned"):
                    print(
                        f"  {c['abandoned']} abandoned — recoverable with "
                        f"`mailrag sync --account {account.id} --requeue`"
                    )
                if last is None:
                    print("  last run: never")
                else:
                    print(
                        f"  last run: {last['status']} at {last['completed_at'] or last['started_at']}"
                        f" (fetched {last['fetched']}, judged {last['judged']},"
                        f" indexed {last['indexed']})"
                    )
                    if last["message"]:
                        # Where "index REFUSED (needs operator action)" lives —
                        # printing only the status would hide the one line that
                        # says what to do.
                        print(f"  note: {last['message']}")
                # Every judgement about whether this account is HEALTHY lives in
                # src.sync.health, pure and tested. Inline here it was untestable,
                # which is how a 48h threshold went unnoticed against a 4h tick.
                for warning in health_warnings(
                    last_run=last,
                    last_success=state.last_successful_run(account.id),
                    now=datetime.now(timezone.utc),
                ):
                    print(f"  WARNING: {warning}")
                if args.check_source:
                    checks.add(_check_source(account, state))
            return 1 if 1 in checks else 2 if 2 in checks else 0

        if args.requeue:
            for account in accounts:
                rows = state.abandoned(account.id)
                if not rows:
                    print(f"{account.id}: nothing abandoned")
                    continue
                for r in rows:
                    print(f"  {r['message_key']}  ({r['error']})")
                n = state.requeue(account.id)
                print(f"{account.id}: re-queued {n} message(s)")
            return 0

        if args.install_agent:
            return _install_sync_agent(args, accounts)
        if args.install_check_agent:
            return _install_check_agent(args)

        from src.sync.factory import build_source  # noqa: PLC0415
        from src.sync.runner import sync_account  # noqa: PLC0415

        # Memoised and hoisted out of the loop deliberately: `functools.cache`
        # makes a multi-account tick load bge-m3 at most once instead of once per
        # account, and passing the factory (not an embedder) means an idle tick —
        # no new mail on any account — never loads it at all.
        embedder_factory = functools.cache(lambda: BgeM3Embedder(device="mps", use_fp16=True))

        if args.due_only:
            # Opt-in, and only the generated scheduler unit passes it: a human
            # running `mailrag sync` means "now", and silently skipping an account
            # they asked for would be astonishing. The scheduler is the only
            # caller that ticks at the SHORTEST cadence and so needs to hold the
            # slower accounts back.
            from src.sync.schedule import is_due  # noqa: PLC0415

            now = datetime.now(timezone.utc)
            due = []
            for account in accounts:
                success = state.last_successful_run(account.id)
                if is_due(
                    cadence_seconds=account.cadence_seconds(),
                    last_success_completed_at=success["completed_at"] if success else None,
                    now=now,
                ):
                    due.append(account)
                else:
                    # Said out loud, in the log: a skip that leaves no trace is
                    # indistinguishable from a scheduler that has stopped firing.
                    print(f"{account.id}: not due (cadence {account.cadence}) — skipping")
            accounts = due
            if not accounts:
                return 0

        rc = 0
        for account in accounts:
            profile, factory = None, None
            if not args.fetch_only:
                if not account.profile:
                    raise SystemExit(
                        f"account {account.id!r} has no 'profile:' — needed to judge and index "
                        "(or pass --fetch-only to just spool the mail)"
                    )
                profile = CorpusProfile.load(account.profile)
                # The embedder is needed to INDEX; --model only gates the LLM
                # judge pass. Tying the two would make "keep the index fresh
                # without paying for summaries" impossible.
                factory = embedder_factory
            report = sync_account(
                account,
                state=state,
                source_factory=build_source,
                profile=profile,
                embedder_factory=factory,
                model=args.model or "",
                workers=args.workers,
                fetch_only=args.fetch_only,
                limit=args.limit,
                embed_summary=account.embed_summary,
            )
            print(f"{account.id}: {report.summary()}")
            for msg in report.messages:
                if "REFUSED" in msg:
                    print(f"  !! {msg}", file=sys.stderr)
            # Errors count too: a PERMANENT refusal deliberately does not set a
            # skipped stage, and exiting 0 would record it in the scheduler's log
            # as a clean tick — the opposite of escalating it.
            if report.skipped_stages or report.errors:
                rc = max(rc, 1)
        return rc
    finally:
        state.close()


def _install_sync_agent(args, accounts):
    """Write a launchd LaunchAgent (macOS) or systemd user timer (Linux)."""
    import sys as _sys  # noqa: PLC0415

    from src.sync import schedule  # noqa: PLC0415

    account = accounts[0] if len(accounts) == 1 else None
    # Derived from accounts.yaml, never defaulted. The old `else 43200` applied to
    # every multi-account install and was invisible: the unit actually running had
    # been hand-edited to 14400, so config and reality had drifted with nothing to
    # reconcile them. The unit ticks at the shortest cadence and `--due-only`
    # holds the slower accounts back.
    interval = schedule.unit_interval_seconds(a.cadence_seconds() for a in accounts)
    repo_root = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
    log_path = os.path.expanduser(args.log or "~/.mailrag/sync.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    if _sys.platform == "darwin":
        target = os.path.expanduser(f"~/Library/LaunchAgents/{schedule.LAUNCHD_LABEL}.plist")
        content = schedule.render_launchd_plist(
            interval_seconds=interval,
            repo_root=repo_root,
            log_path=log_path,
            conda_env=args.conda_env,
            account=account.id if account else None,
            model=args.model,
        )
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8") as fh:
            fh.write(content)
        print(f"wrote {target}\n\n{schedule.install_hint('darwin')}")
        return 0

    service, timer = schedule.render_systemd_units(
        interval_seconds=interval,
        repo_root=repo_root,
        log_path=log_path,
        conda_env=args.conda_env,
        account=account.id if account else None,
        model=args.model,
    )
    unit_dir = os.path.expanduser("~/.config/systemd/user")
    os.makedirs(unit_dir, exist_ok=True)
    for name, body in (
        (f"{schedule.SYSTEMD_UNIT}.service", service),
        (f"{schedule.SYSTEMD_UNIT}.timer", timer),
    ):
        with open(os.path.join(unit_dir, name), "w", encoding="utf-8") as fh:
            fh.write(body)
    print(f"wrote units in {unit_dir}\n\n{schedule.install_hint('linux')}")
    return 0


def _install_check_agent(args) -> int:
    """Write the daily source-check LaunchAgent (macOS only)."""
    from src.sync import schedule  # noqa: PLC0415

    repo_root = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
    log_path = os.path.expanduser(args.log or "~/.mailrag/check.log")
    if sys.platform != "darwin":
        print(
            "--install-check-agent writes a macOS LaunchAgent. Elsewhere, schedule "
            "`mailrag sync --status --check-source` with cron and alert on a non-zero exit."
        )
        return 1
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    target = os.path.expanduser(f"~/Library/LaunchAgents/{schedule.CHECK_LABEL}.plist")
    # The job runs from the repo, so relative paths are resolved now.
    passed = []
    if args.account:
        passed += ["--account", args.account]
    for flag, value in (("--accounts", args.accounts), ("--state", args.state)):
        if value:
            passed += [flag, os.path.abspath(os.path.expanduser(value))]
    content = schedule.render_launchd_check_plist(
        repo_root=repo_root, log_path=log_path, conda_env=args.conda_env, extra_args=passed
    )
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target, "w", encoding="utf-8") as fh:
        fh.write(content)
    print(f"wrote {target}\n\n{schedule.install_hint('darwin', label=schedule.CHECK_LABEL)}")
    return 0


def _check_source(account, state) -> int:
    """Compare the index with the mailbox. 0 up to date, 1 behind, 2 could not look."""
    from datetime import datetime, timezone  # noqa: PLC0415

    from src.sync.factory import build_source  # noqa: PLC0415
    from src.sync.freshness import Uncheckable, source_lag_warnings  # noqa: PLC0415

    source = None
    try:
        source = build_source(account)
        warnings = source_lag_warnings(account, source, state, datetime.now(timezone.utc))
        code = 1 if warnings else 0
    except Uncheckable as exc:
        warnings, code = [f"could not check the mailbox: {exc}"], 2
    except Exception as exc:  # noqa: BLE001 — "could not look" is itself worth an alarm
        # The type only: login and secret errors spell out the address or keychain entry.
        warnings, code = [f"could not check the mailbox ({type(exc).__name__})"], 2
    finally:
        if source is not None:
            source.close()
    for warning in warnings:
        print(f"  WARNING: {warning}")
    if not warnings:
        print("  source: up to date")
    return code


def _configure_sync(p):
    p.add_argument(
        "--accounts", default=None, help="accounts.yaml (default ~/.mailrag/accounts.yaml)"
    )
    p.add_argument("--account", default=None, help="sync only this account id")
    p.add_argument("--state", default=None, help="sync state DB (default ~/.mailrag/sync_state.db)")
    p.add_argument("--status", action="store_true", help="print sync state and exit")
    p.add_argument(
        "--check-source",
        action="store_true",
        help="with --status: ask the mailbox (read-only, dates only) whether mail is waiting "
        "not fetched or not indexed after 24h; exits 1 if so, 2 if it cannot tell",
    )
    p.add_argument(
        "--requeue",
        action="store_true",
        help="put abandoned messages back in the queue (see --status) and exit",
    )
    p.add_argument(
        "--fetch-only",
        action="store_true",
        help="spool new mail but skip judging and indexing (no LLM, no Qdrant)",
    )
    p.add_argument(
        "--due-only",
        action="store_true",
        help="skip accounts whose 'cadence:' has not elapsed since their last successful "
        "run (what the generated scheduler unit passes; a manual run means 'now')",
    )
    p.add_argument("--model", default=None, help="LLM model for the summarize/judge pass")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--limit", type=int, default=None, help="stop after this many messages per account"
    )
    p.add_argument(
        "--install-agent",
        action="store_true",
        help="write a launchd LaunchAgent (macOS) or systemd user timer (Linux) and exit",
    )
    p.add_argument(
        "--install-check-agent",
        action="store_true",
        help="write a daily LaunchAgent (macOS) that runs --status --check-source and exit",
    )
    p.add_argument(
        "--conda-env",
        default=None,
        help="with --install-agent or --install-check-agent: conda env to run in (a scheduler inherits no shell setup)",
    )
    p.add_argument(
        "--log",
        default=None,
        help="with --install-agent or --install-check-agent: log file for the scheduled run",
    )


def _configure_import(p):
    p.add_argument("sources", nargs="+", help="mbox files, or zip files that contain them")
    p.add_argument("--into", required=True, help="new directory that will hold this import")
    p.add_argument("--collection", required=True, help="name of the collection for this mailbox")
    p.add_argument(
        "--keep-all",
        action="store_true",
        help="also import mail labelled Spam, Trash or Chat",
    )


def _add_verb(sub, name, configure, func, *, help, aliases=()):
    """Register a verb plus hidden aliases (old names) sharing one handler."""
    p = sub.add_parser(name, help=help)
    configure(p)
    p.set_defaults(func=func)
    for alias in aliases:
        # No help kwarg -> argparse adds the alias to `choices` (so it still works)
        # but not to the help listing; the subparsers metavar keeps it out of usage.
        ap = sub.add_parser(alias)
        configure(ap)
        ap.set_defaults(func=func)
    return p


def build_parser():
    p = argparse.ArgumentParser(prog="mailrag")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="<verb>")

    _add_verb(
        sub,
        "onboard",
        _configure_onboard,
        _cmd_onboard,
        help="build a validated assistant from an .eml dir",
    )
    _add_verb(
        sub,
        "import",
        _configure_import,
        _cmd_import,
        help="convert a mailbox export (mbox or zip) into a new collection's .eml folder",
    )
    _add_verb(
        sub,
        "ask",
        _configure_ask,
        _cmd_ask,
        aliases=["query"],
        help="ask a question against an indexed collection",
    )
    _add_verb(
        sub,
        "coverage",
        _configure_coverage,
        _cmd_coverage,
        help="report mail that no profile selects (indexed and searchable nowhere)",
    )
    _add_verb(
        sub,
        "usage",
        _configure_usage,
        _cmd_usage,
        help="report which MCP tools agents actually use, and what they cost",
    )
    _add_verb(
        sub,
        "mcp",
        _configure_mcp,
        _cmd_mcp,
        help="run the MCP server (stdio) over the indexed corpus",
    )
    _add_verb(
        sub,
        "sync",
        _configure_sync,
        _cmd_sync,
        help="fetch new mail and index the delta (keeps a collection fresh)",
    )
    _add_verb(
        sub,
        "scope",
        _add_profile_arg,
        _cmd_scope,
        aliases=["select"],
        help="choose which folders/accounts are in play",
    )
    _add_verb(
        sub,
        "measure",
        _add_profile_arg,
        _cmd_measure,
        aliases=["profile"],
        help="measure corpus and suggest chunk_size",
    )
    _add_verb(
        sub,
        "tag",
        _add_profile_arg,
        _cmd_tag,
        aliases=["pass1"],
        help="regex/header tag of obvious bulk noise (no LLM)",
    )
    _add_verb(
        sub,
        "scan",
        _configure_scan,
        _cmd_scan,
        aliases=["explore"],
        help="cluster embeddings to surface noise pockets (no LLM)",
    )
    _add_verb(
        sub,
        "calibrate",
        _configure_calibrate,
        _cmd_calibrate,
        help="judge a sample with the rubric and bucket mistakes",
    )
    _add_verb(
        sub,
        "judge",
        _configure_judge,
        _cmd_judge,
        help="cheap LLM verdict-only on scan suspects (no summary)",
    )
    _add_verb(
        sub,
        "summarize",
        _configure_summarize,
        _cmd_summarize,
        aliases=["pass2"],
        help="LLM summary + noise judgement over a corpus",
    )
    _add_verb(
        sub,
        "prune",
        _configure_prune,
        _cmd_prune,
        help="blacklist confident noise before the LLM/index pass",
    )
    _add_verb(
        sub,
        "index",
        _configure_index,
        _cmd_index,
        aliases=["build"],
        help="embed and index a corpus from a profile",
    )
    _add_verb(sub, "run", _configure_run, _cmd_run, help="run a persona recipe end-to-end")
    _add_verb(
        sub,
        "wizard",
        _configure_wizard,
        _cmd_wizard,
        help="full-screen guided pipeline (persona → scope → review → live run)",
    )

    at = sub.add_parser("attachments", help="ingest / list / fetch email attachments")
    at_sub = at.add_subparsers(dest="action", required=True, metavar="<action>")

    atb = at_sub.add_parser("build", help="ingest the profile's attachments into the store")
    _add_profile_arg(atb)
    atb.add_argument("--store", default=_DEFAULT_ATTACH_STORE)
    atb.add_argument("--limit", type=int, default=None)
    atb.add_argument(
        "--no-classify",
        action="store_true",
        help="skip the noise-signal pass (listings then fall back to the metadata heuristic)",
    )
    atb.add_argument(
        "--classify-max-size",
        type=int,
        default=_CLASSIFY_MAX_SIZE,
        help=f"only measure blobs smaller than this (default {_CLASSIFY_MAX_SIZE} bytes)",
    )
    atb.add_argument(
        "--extractor",
        default=None,
        help=(
            "OCR backend for the noise-signal pass "
            "(default: $RAG_ATTACH_CLASSIFY_EXTRACTOR or tesseract)"
        ),
    )
    atb.set_defaults(func=_cmd_attachments_build)

    atl = at_sub.add_parser("list", help="list a thread's / message's attachments")
    atl.add_argument("--thread-id", default=None)
    atl.add_argument("--message-id", default=None)
    atl.add_argument("--store", default=_DEFAULT_ATTACH_STORE)
    atl.add_argument(
        "--collection",
        default=None,
        help="corpus whose attachment store to read (stores are separate per collection)",
    )
    atl.set_defaults(func=_cmd_attachments_list)

    atg = at_sub.add_parser("get", help="fetch an attachment by sha256")
    atg.add_argument("sha256")
    atg.add_argument(
        "--collection",
        default=None,
        help="corpus whose attachment store to read (stores are separate per collection)",
    )
    atg.add_argument("--text", action="store_true", help="print extracted text")
    atg.add_argument("--out", default=None, help="write raw bytes to this path")
    atg.add_argument("--store", default=_DEFAULT_ATTACH_STORE)
    atg.add_argument(
        "--extractor",
        default=None,
        help="OCR backend: llm | tesseract (default: RAG_ATTACH_EXTRACTOR or llm)",
    )
    atg.add_argument(
        "--force",
        action="store_true",
        help="re-extract even if a cached result exists for this extractor",
    )
    atg.set_defaults(func=_cmd_attachments_get)

    co = sub.add_parser("collection", help="manage a collection (delete)")
    co_sub = co.add_subparsers(dest="action", required=True, metavar="<action>")
    cod = co_sub.add_parser("delete", help="remove a collection and the files only it uses")
    cod.add_argument("name")
    cod.add_argument(
        "--yes", action="store_true", help="delete (without it, only list what would go)"
    )
    cod.add_argument(
        "--qdrant-url",
        default=None,
        help="Qdrant URL (default: the collection's profile, else http://localhost:6333)",
    )
    cod.add_argument(
        "--accounts", default=None, help="accounts.yaml (default ~/.mailrag/accounts.yaml)"
    )
    cod.add_argument(
        "--profile",
        default=None,
        help="a profile of this collection kept where mailrag does not look (it must name it)",
    )
    cod.set_defaults(func=_cmd_collection_delete)

    return p


def main(argv=None):
    load_dotenv()
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, ProfileChangedError, PermissionError) as e:
        # PermissionError: a profile its owner made read-only is refused by
        # save(), and that is an answer for the user, not a stack trace.
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
