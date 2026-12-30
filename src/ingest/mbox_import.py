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
import email.header
import json
import os
import re
import shutil
import zipfile
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import BinaryIO, Iterable, Iterator, Sequence, Tuple

from src.attachments.location import safe_dirname
from src.onboard import record_profile_for_collection
from src.profile import CorpusProfile
from src.sync.spool import Spool, SpoolError

MARKER = ".mailrag-import.json"
EML_DIR = "eml"
# Gmail's own label names. A localised export may spell them differently, which
# is why the report counts what was skipped.
DEFAULT_SKIP_LABELS = ("Spam", "Trash", "Chat")

# ``From <envelope> ... <year>``. Requiring the trailing year keeps a body line
# such as "From now on" from splitting a message.
_SEPARATOR = re.compile(rb"^From \S+ .*\d{4}\s*$")
_QUOTED_FROM = re.compile(rb"^>+From ")


@dataclass
class ImportReport:
    written: int = 0
    already_present: int = 0
    unparseable: int = 0
    skipped: Counter = field(default_factory=Counter)
    profile_path: str = ""


def iter_mbox_messages(stream: BinaryIO) -> Iterator[bytes]:
    """Yield each message of an mbox byte stream, without its separator line.

    Undoes ``>From `` quoting. Anything before the first separator is ignored.
    """
    lines: list = []
    started = False
    after_blank = True  # the very first line may be a separator
    for line in stream:
        if after_blank and _SEPARATOR.match(line):
            if started and lines:
                yield _join(lines)
            lines, started, after_blank = [], True, False
            continue
        after_blank = line in (b"\n", b"\r\n")
        if started:
            lines.append(line[1:] if _QUOTED_FROM.match(line) else line)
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
    return [item.strip() for row in csv.reader([text], skipinitialspace=True) for item in row]


@contextmanager
def _mbox_streams(path: str) -> Iterator[Iterable[Tuple[str, BinaryIO]]]:
    """``(name, stream)`` for every mbox in *path*. The one place that knows zips.

    Member names are only used to pick ``.mbox`` files: nothing is extracted to a
    path taken from the archive.
    """
    if not zipfile.is_zipfile(path):
        with open(path, "rb") as fh:
            yield [(os.path.basename(path), fh)]
        return
    with zipfile.ZipFile(path) as archive:

        def members() -> Iterator[Tuple[str, BinaryIO]]:
            for info in archive.infolist():
                if info.filename.lower().endswith(".mbox"):
                    with archive.open(info) as fh:
                        yield info.filename, fh

        yield members()


def read_marker(directory: str) -> dict:
    """The import marker of *directory*, or ``{}`` when there is none."""
    try:
        with open(os.path.join(directory, MARKER), encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _claim_directory(directory: str, collection: str) -> None:
    """Mark *directory* as this collection's, refusing one that holds other things."""
    marker = read_marker(directory)
    if marker:
        if marker.get("collection") != collection:
            raise ValueError(f"{directory} already holds the import of another collection")
        return
    if os.path.isdir(directory) and os.listdir(directory):
        raise ValueError(f"{directory} is not empty; give the import a new directory")
    os.makedirs(directory, mode=0o700, exist_ok=True)
    with open(os.path.join(directory, MARKER), "w", encoding="utf-8") as fh:
        json.dump(
            {"collection": collection, "created_at": datetime.now(timezone.utc).isoformat()}, fh
        )


def import_mbox(
    sources: Sequence[str],
    into: str,
    collection: str,
    *,
    skip_labels: Sequence[str] = DEFAULT_SKIP_LABELS,
    qdrant_url: str = "",
) -> ImportReport:
    """Convert every mbox in *sources* into ``<into>/eml`` and write the profile."""
    if safe_dirname(collection) != collection:
        raise ValueError("collection name may only use letters, digits, '.', '_' and '-'")
    missing = [s for s in sources if not os.path.isfile(os.path.expanduser(s))]
    if missing:
        raise ValueError(f"no such file: {missing[0]}")
    directory = os.path.realpath(os.path.expanduser(into))
    profile_path = os.path.join(directory, f"{collection}.profile.json")
    _refuse_taken_name(collection, profile_path)
    _claim_directory(directory, collection)

    root = os.path.join(directory, EML_DIR)
    # A killed run can leave a half-written temp file, which ends in .eml.
    shutil.rmtree(os.path.join(root, ".tmp"), ignore_errors=True)
    spool = Spool(root)
    report = ImportReport(profile_path=profile_path)
    skip = {label.casefold() for label in skip_labels}
    found = 0
    for source in sources:
        with _mbox_streams(os.path.expanduser(source)) as streams:
            for _name, stream in streams:
                found += 1
                for raw in iter_mbox_messages(stream):
                    _take(raw, spool, skip, report)
    shutil.rmtree(os.path.join(root, ".tmp"), ignore_errors=True)
    if not found:
        raise ValueError("no .mbox file found in the input")

    if not os.path.exists(profile_path):  # keep later edits (chunk size, rules)
        prof = CorpusProfile(
            root=root,
            selection_rules=[{"type": "prefix", "value": ""}],
            collection=collection,
            pass2_cache=os.path.join(directory, f"{collection}.pass.db"),
        )
        if qdrant_url:
            prof.qdrant_url = qdrant_url
        prof.save(profile_path)
    record_profile_for_collection(collection, profile_path)
    return report


def _take(raw: bytes, spool: Spool, skip: set, report: ImportReport) -> None:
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
    else:
        report.already_present += 1


def _refuse_taken_name(collection: str, profile_path: str) -> None:
    """One export per collection: never mix it into mail that is already there."""
    from src.mcp_server.scoping import collection_profiles

    other = collection_profiles().get(collection)
    if other and os.path.realpath(other) != os.path.realpath(profile_path):
        raise ValueError(f"collection {collection!r} already belongs to another profile")
