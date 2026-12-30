"""Turn a mailbox export (mbox, or zips holding mbox files) into ``.eml`` files.

Everything downstream already reads ``.eml``, so this is only a converter. One
import owns one directory::

    <dir>/eml/<YYYY>/<MM>/*.eml     the messages
    <dir>/<collection>.profile.json the profile ``mailrag index`` takes
    <dir>/.mailrag-import.json      marker: this directory belongs to <collection>

The marker is what later lets ``collection delete`` remove raw mail: only a
directory an import created is ever treated as deletable.

Messages are read as a stream, one at a time, so a multi-gigabyte mbox never has
to fit in memory or be unzipped first. Re-running is safe: file names come from
the message identity, so a message already there is left alone.

Nothing about a message (sender, subject, label) is printed or logged, only
counts.
"""

from __future__ import annotations

import csv
import email.errors
import email.header
import fcntl
import glob
import json
import os
import re
import shutil
import zipfile
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import IO, Iterable, Iterator, Optional, Sequence, Tuple

from src.attachments.location import safe_dirname
from src.onboard import MANIFEST_DIR, record_profile_for_collection
from src.profile import CorpusProfile
from src.sync.spool import Spool, SpoolError

MARKER = ".mailrag-import.json"
LOCK = ".import.lock"
DEFAULT_QDRANT_URL = "http://localhost:6333"
EML_DIR = "eml"
# Gmail's own label names. A localised export may spell them differently, which
# is why the report counts what was skipped.
DEFAULT_SKIP_LABELS = ("Spam", "Trash", "Chat")

# ``From <envelope> <weekday> <month> <day> <time> ... <year>``. The full shape is
# required so that a body line such as "From January to March 2024" does not
# split a message. It must also follow a blank line, as the format prescribes: a
# sender can write such a line into a message, and splitting there would file
# their text as a separate mail with headers of their choosing.
_SEPARATOR = re.compile(
    rb"^From \S+ +(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun),? +"
    rb"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) +\d{1,2} +"
    rb"\d\d:\d\d(?::\d\d)?\b.*\b\d{4}\b"
)
_QUOTED_FROM = re.compile(rb"^>+From ")


@dataclass
class ImportReport:
    written: int = 0
    already_present: int = 0
    unparseable: int = 0
    duplicates: int = 0
    ignored_members: int = 0
    oddities: Counter = field(default_factory=Counter)
    qdrant_unchecked: bool = False
    skipped: Counter = field(default_factory=Counter)
    profile_path: str = ""


def iter_mbox_messages(stream: IO[bytes], oddities: Optional[Counter] = None) -> Iterator[bytes]:
    """Yield each message of an mbox byte stream, without its separator line.

    Undoes ``>From `` quoting. *oddities* counts what a damaged or unusual file
    would otherwise lose without a word: ``unsplit`` (a separator-shaped line with
    no blank line before it, kept inside the message) and ``leading`` (content
    before the first separator, dropped).
    """
    oddities = Counter() if oddities is None else oddities
    lines: list = []
    started = leading = False
    after_blank = True  # the very first line may be a separator
    for line in stream:
        blank = line in (b"\n", b"\r\n")
        if _SEPARATOR.match(line):
            if after_blank:
                if started and lines:
                    yield _join(lines)
                lines, started, after_blank = [], True, False
                continue
            oddities["unsplit"] += 1
        after_blank = blank
        if started:
            lines.append(line[1:] if _QUOTED_FROM.match(line) else line)
        elif not blank and not leading:
            leading = True
            oddities["leading"] += 1
    if started and lines:
        yield _join(lines)


def _join(lines: list) -> bytes:
    # The blank line before the next separator belongs to the mbox, not the mail.
    if lines and lines[-1] in (b"\n", b"\r\n"):
        lines = lines[:-1]
    return b"".join(lines)


def gmail_labels(raw: bytes) -> list:
    """The ``X-Gmail-Labels`` of a raw message (comma separated, maybe encoded)."""
    head = re.split(rb"\r?\n\r?\n", raw, maxsplit=1)[0]
    match = re.search(rb"(?im)^X-Gmail-Labels:[ \t]*(.*(?:\r?\n[ \t].*)*)", head)
    if not match:
        return []
    text = re.sub(r"\r?\n[ \t]+", " ", match.group(1).decode("utf-8", errors="replace")).strip()
    try:
        text = str(email.header.make_header(email.header.decode_header(text)))
    except (ValueError, LookupError, email.errors.HeaderParseError):
        pass  # keep the undecoded text; plain labels still match
    text = re.sub(r"[\r\n]+", " ", text)
    try:
        items = [item for row in csv.reader([text], skipinitialspace=True) for item in row]
    except csv.Error:
        items = text.split(",")  # one odd header must not end the import
    return [item.strip() for item in items]


@contextmanager
def _mbox_streams(path: str, report: "ImportReport") -> Iterator[Iterable[Tuple[str, IO[bytes]]]]:
    """``(name, stream)`` for every mbox in *path*. The one place that knows zips.

    Member names are only used to pick ``.mbox`` files: nothing is extracted to a
    path taken from the archive.
    """
    if not zipfile.is_zipfile(path):
        with open(path, "rb") as fh:
            yield [(os.path.basename(path), fh)]
        return
    with zipfile.ZipFile(path) as archive:

        def members() -> Iterator[Tuple[str, IO[bytes]]]:
            for info in archive.infolist():
                if info.filename.lower().endswith(".mbox"):
                    with archive.open(info) as fh:
                        yield info.filename, fh
                elif not info.is_dir():
                    report.ignored_members += 1

        yield members()


def read_marker(directory: str) -> dict:
    """The import marker of *directory*, or ``{}`` when there is none."""
    try:
        with open(os.path.join(directory, MARKER), encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_marker(directory: str, collection: str) -> None:
    path = os.path.join(directory, MARKER)
    data = {
        "collection": collection,
        # A marker copied or moved elsewhere no longer matches where it is.
        "directory": directory,
        "created_at": read_marker(directory).get("created_at")
        or datetime.now(timezone.utc).isoformat(),
    }
    with open(f"{path}.tmp", "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    os.replace(f"{path}.tmp", path)


def _claim_directory(directory: str, collection: str) -> None:
    """Mark *directory* as this collection's, refusing one that holds other things."""
    marker = read_marker(directory)
    if marker and marker.get("collection") != collection:
        raise ValueError(f"{directory} already holds the import of another collection")
    if not marker:
        leftovers = {LOCK, f"{MARKER}.tmp"}
        if set(os.listdir(directory)) - leftovers:
            raise ValueError(f"{directory} is not empty; give the import a new directory")
    os.chmod(directory, 0o700)
    _write_marker(directory, collection)


@contextmanager
def _locked(directory: str) -> Iterator[None]:
    """Hold the directory for one import: a second run would wipe our temp files."""
    os.makedirs(directory, mode=0o700, exist_ok=True)
    with open(os.path.join(directory, LOCK), "w") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"another import is running in {directory}") from exc
        yield


def _within(path: str, parent: str) -> bool:
    return os.path.commonpath([path, parent]) == parent


def _sync_accounts() -> list:
    from src.sync.accounts import load_accounts

    return load_accounts(None)


def _refuse_overlap(directory: str) -> None:
    """Never put one mailbox inside another corpus: it would be indexed with it."""
    parent = os.path.dirname(directory)
    while parent != os.path.dirname(parent):
        if os.path.exists(os.path.join(parent, MARKER)):
            raise ValueError(f"{directory} is inside another import")
        parent = os.path.dirname(parent)
    roots = []
    for path in _known_profiles().values():
        try:
            prof = CorpusProfile.load(path)
        except (OSError, ValueError, TypeError, AttributeError):
            continue
        if prof.root:
            roots.append(prof.resolved_root())
    roots += [a.resolved_spool_root() for a in _sync_accounts() if a.spool_root]
    for root in map(os.path.realpath, roots):
        if root == os.path.join(directory, EML_DIR):
            continue  # this import's own profile
        if _within(directory, root) or _within(root, directory):
            raise ValueError(f"{directory} overlaps the mail folder of another corpus: {root}")


def _known_profiles() -> dict:
    from src.mcp_server.scoping import collection_profiles

    return collection_profiles()


def _refuse_taken_name(collection: str, profile_path: str) -> None:
    """One export per collection: never mix it into mail that is already there.

    Compared without case, since names that differ only by case share files.
    """
    name = collection.casefold()
    mine = os.path.realpath(profile_path)
    taken = ValueError(f"collection {collection!r} is already in use; pick another name")
    for other, path in _known_profiles().items():
        if other.casefold() == name and os.path.realpath(path) != mine:
            raise taken
    # A manifest may name no profile (``onboard``) or one on an unmounted disk.
    for path in glob.glob(os.path.join(os.fspath(MANIFEST_DIR), "*.json")):
        if os.path.basename(path)[: -len(".json")].casefold() != name:
            continue
        try:
            with open(path, encoding="utf-8") as fh:
                recorded = json.load(fh).get("profile_path")
        except (OSError, ValueError, AttributeError):
            recorded = None
        # The same file name in another place is this import before it was moved.
        if not recorded or os.path.basename(recorded) != os.path.basename(mine):
            raise taken
        if os.path.exists(recorded) and os.path.realpath(recorded) != mine:
            raise taken
    if any(a.collection.casefold() == name for a in _sync_accounts()):
        raise taken


def _in_qdrant(collection: str, qdrant_url: str) -> Optional[bool]:
    """Whether Qdrant already holds *collection*; None when it cannot be asked."""
    from src.ingest import hybrid_qdrant

    try:
        names = hybrid_qdrant.get_client(qdrant_url).get_collections().collections
    except Exception:  # noqa: BLE001 — an import does not need a running server
        return None
    return any(c.name.casefold() == collection.casefold() for c in names)


def import_mbox(
    sources: Sequence[str],
    into: str,
    collection: str,
    *,
    skip_labels: Sequence[str] = DEFAULT_SKIP_LABELS,
    qdrant_url: str = DEFAULT_QDRANT_URL,
) -> ImportReport:
    """Convert every mbox in *sources* into ``<into>/eml`` and write the profile."""
    if safe_dirname(collection) != collection:
        raise ValueError("collection name may only use letters, digits, '.', '_' and '-'")
    paths = [os.path.expanduser(s) for s in sources]
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise ValueError(f"no such file: {missing[0]}")
    directory = os.path.realpath(os.path.expanduser(into))
    profile_path = os.path.join(directory, f"{collection}.profile.json")
    report = ImportReport(profile_path=profile_path)
    _refuse_taken_name(collection, profile_path)
    _refuse_overlap(directory)
    if not read_marker(directory):
        exists = _in_qdrant(collection, qdrant_url)
        if exists:
            raise ValueError(f"Qdrant already has a collection named {collection!r}")
        report.qdrant_unchecked = exists is None

    with _locked(directory):
        _claim_directory(directory, collection)
        # Before converting, so an interrupted run already owns its name.
        root = os.path.join(directory, EML_DIR)
        _write_profile(profile_path, directory, collection, qdrant_url)
        # A killed run can leave a half-written temp file, which ends in .eml.
        shutil.rmtree(os.path.join(root, ".tmp"), ignore_errors=True)
        _convert(paths, Spool(root), {label.casefold() for label in skip_labels}, report)
        shutil.rmtree(os.path.join(root, ".tmp"), ignore_errors=True)
    return report


def _write_profile(profile_path: str, directory: str, collection: str, qdrant_url: str) -> None:
    root = os.path.join(directory, EML_DIR)
    cache = os.path.join(directory, f"{collection}.pass.db")
    if os.path.exists(profile_path):  # keep later edits (chunk size, rules)
        prof = CorpusProfile.load(profile_path)
        if prof.collection != collection:
            raise ValueError(f"{profile_path} belongs to another collection")
        prof.root, prof.pass2_cache = root, cache  # the directory may have moved
    else:
        prof = CorpusProfile(
            root=root,
            selection_rules=[{"type": "prefix", "value": ""}],
            collection=collection,
            pass2_cache=cache,
            qdrant_url=qdrant_url,
        )
    prof.save(profile_path)
    record_profile_for_collection(collection, profile_path)


def _convert(paths: Sequence[str], spool: Spool, skip: set, report: ImportReport) -> None:
    seen: set = set()
    for path in paths:
        messages = 0
        try:
            with _mbox_streams(path, report) as streams:
                for _name, stream in streams:
                    for raw in iter_mbox_messages(stream, report.oddities):
                        messages += 1
                        _take(raw, spool, skip, seen, report)
        except (zipfile.BadZipFile, RuntimeError, NotImplementedError) as exc:
            raise ValueError(f"cannot read the archive {path}: {exc}") from exc
        if not messages and os.path.getsize(path):
            raise ValueError(f"no mail found in {path}: not an mbox, or a zip holding .mbox files")


def _take(raw: bytes, spool: Spool, skip: set, seen: set, report: ImportReport) -> None:
    hit = next((label for label in gmail_labels(raw) if label.casefold() in skip), None)
    if hit:
        report.skipped[hit] += 1
        return
    try:
        result = spool.write(raw)
    except SpoolError:
        report.unparseable += 1
        return
    if result.is_new:
        report.written += 1
    elif result.path in seen:
        report.duplicates += 1  # same Message-ID twice in this input: one is kept
    else:
        report.already_present += 1
    seen.add(result.path)
