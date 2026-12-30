"""Remove one collection and everything on this machine that belongs only to it.

Two steps, so the operator sees the list before anything goes: ``plan_delete``
looks and touches nothing, ``execute`` carries out a plan.

The rules, in the order they matter:

* **Never take another collection's data.** Every other profile, manifest and
  sync account is read first; a file one of them uses stays. When one of them
  cannot be read there is no way to know what it uses, so the delete is refused.
* **Raw mail is not ours to delete**, except the copies ``mailrag import`` made.
  Those carry a marker naming the collection and the directory it was written
  for, and only files of the shape the importer writes are removed.
* **Symlinks are never followed**: a linked file or folder is reported and left.
* **A run that stops half way can be run again.** Qdrant goes first, and the
  records that say where the rest lives (import marker, profile, manifest) last.

Only counts, names and paths are printed, never anything taken from a message.
"""

from __future__ import annotations

import errno
import fcntl
import json
import os
import re
import shlex
import shutil
import stat
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Iterable, Iterator, List, Optional, Set, Tuple

from src.attachments.location import resolve_attach_store, safe_dirname

DEFAULT_QDRANT_URL = "http://localhost:6333"

# The layout `mailrag import` writes (src/ingest/mbox_import.py, src/sync/spool.py).
MARKER = ".mailrag-import.json"
LOCK = ".import.lock"
EML_DIR = "eml"
_MAIL_DIR = re.compile(r"\d{4}/\d{2}|undated")
_MAIL_FILE = re.compile(r"[A-Za-z0-9._-]{0,80}-[0-9a-f]{12}\.eml")
_IMPORT_DIR = re.compile(r"\d{4}(/\d{2})?|undated|\.tmp")

_SQLITE_SIDECARS = ("-wal", "-shm", "-journal")


@dataclass
class ImportDir:
    """A directory ``mailrag import`` created for this collection."""

    directory: str
    messages: int
    profile: Optional[str]


@dataclass
class DeletePlan:
    name: str
    qdrant_url: str
    in_qdrant: bool = False
    url_given: bool = False  # the operator named the server, not a profile or a default
    accounts_path: Optional[str] = None
    profile_given: Optional[str] = None
    store: Optional[str] = None
    files: List[str] = field(default_factory=list)  # pass caches and scan reports
    imports: List[ImportDir] = field(default_factory=list)
    profiles: List[str] = field(default_factory=list)
    manifest: Optional[str] = None
    kept: List[str] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not (
            self.in_qdrant
            or self.store
            or self.files
            or self.imports
            or self.profiles
            or self.manifest
        )

    def rerun(self) -> str:
        """The command that finishes a run that stopped half way.

        It names the server, because the profile that did may be gone by then,
        and drops ``--profile`` once that file has been removed."""
        args = ["mailrag", "collection", "delete", self.name, "--yes"]
        args += ["--qdrant-url", self.qdrant_url]
        if self.accounts_path:
            args += ["--accounts", self.accounts_path]
        if self.profile_given and os.path.exists(self.profile_given):
            args += ["--profile", self.profile_given]
        return shlex.join(args)

    def removals(self) -> List[str]:
        """What a run removes, in the order it removes it."""
        out = []
        if self.in_qdrant:
            out.append(f"Qdrant collection {self.name!r} at {self.qdrant_url}")
        if self.store:
            out.append(f"attachment store {self.store}")
        out += self.files
        for item in self.imports:
            out.append(
                f"imported mail {os.path.join(item.directory, EML_DIR)} "
                f"({item.messages} message(s)), its profile and import marker"
            )
        out += self.profiles
        if self.manifest:
            out.append(self.manifest)
        return out


@dataclass
class _Profile:
    path: str
    data: dict
    users: Set[str] = field(default_factory=set)  # collections that depend on this file


# --- reading what is on this machine ----------------------------------------


def _client(url: str):
    from src.ingest import hybrid_qdrant

    return hybrid_qdrant.get_client(url)


def _accounts(path: Optional[str]) -> list:
    from src.sync.accounts import load_accounts

    try:
        return load_accounts(path)
    except ValueError:
        raise  # already names the account and the field
    except Exception as exc:  # noqa: BLE001 - yaml errors quote the file, logins included
        raise ValueError(
            f"cannot read the sync accounts ({type(exc).__name__}); nothing was deleted"
        ) from None


def _read_json(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"cannot read {path} ({type(exc).__name__}), so it is unknown which files it "
            "uses. Repair or remove it, then try again; nothing was deleted"
        ) from None
    return data if isinstance(data, dict) else {}


def _manifest_dir() -> str:
    from src.onboard import manifest_dir

    return os.path.abspath(manifest_dir())


def _json_files(directory: str, suffix: str) -> List[str]:
    try:
        names = os.listdir(directory)
    except FileNotFoundError:
        return []
    return [os.path.join(directory, n) for n in sorted(names) if n.endswith(suffix)]


def _key(path: str) -> str:
    """Comparable form of a path. Case is ignored, as macOS file systems do;
    elsewhere that can only keep a file too many, never delete one."""
    return os.path.realpath(os.path.expanduser(path)).casefold()


def _overlap(a: str, b: str) -> bool:
    a, b = _key(a), _key(b)
    return os.path.commonpath([a, b]) in (a, b)


def _same_storage(a: str, b: str) -> bool:
    """Whether two different names share a manifest or an attachment store."""
    return b.casefold() in (a.casefold(), safe_dirname(a).casefold())


def _scan_json(profile_path: str) -> str:
    return profile_path.rsplit(".", 1)[0] + ".scan.json"


class _Machine:
    """Every collection known here, and which files each one uses."""

    def __init__(self, name: str, accounts: list, profile: Optional[str] = None):
        self.name = name
        self.manifest_dir = _manifest_dir()
        self.manifest = os.path.join(self.manifest_dir, f"{name}.json")
        self.manifest_data: dict = {}
        self.others: Set[str] = {a.collection for a in accounts}
        self.missing_profile: Optional[str] = None
        self._recorded: Set[str] = set()  # collections with a manifest
        self._profiles: Dict[str, _Profile] = {}
        self._shared_files: Set[str] = set()
        self._shared_names: Set[str] = set()  # relative paths: only the file name is known
        self._shared_roots: List[str] = []

        for account in accounts:
            if account.profile:
                self._use_profile(account.profile, account.collection)
            self._shared_roots += [p for p in (account.spool_root, account.path) if p]
        self._read_manifests()
        self._read_profile_dir()
        if profile:
            self._add_profile(profile, _read_json(profile))
        self._note_shared()

    def _read_manifests(self) -> None:
        for path in _json_files(self.manifest_dir, ".json"):
            data = _read_json(path)
            collection = data.get("collection")
            if not isinstance(collection, str) or not collection:
                continue  # a scan report or the like, not a manifest
            if "root" in data:  # `sync` setups keep the profile itself here
                self._add_profile(path, data)
            if os.path.basename(path) == f"{collection}.json":
                self._recorded.add(collection)
            if collection == self.name:
                if os.path.basename(path) == f"{self.name}.json":
                    self.manifest_data = data
            else:
                self.others.add(collection)
                self._shared_files.add(_key(path))
                if isinstance(data.get("source"), str):
                    self._shared_roots.append(data["source"])
            if data.get("profile_path"):
                self._use_profile(data["profile_path"], collection)

    def _read_profile_dir(self) -> None:
        from src.mcp_server.scoping import profile_dir

        for path in _json_files(profile_dir(), ".profile.json"):
            self._add_profile(path, _read_json(path))

    def _add_profile(self, path: str, data: dict) -> _Profile:
        prof = self._profiles.get(_key(path))
        if prof is None:
            # No collection named means the default one: used, but not "named by".
            prof = _Profile(os.path.abspath(path), data, {str(data.get("collection") or "")})
            self._profiles[_key(path)] = prof
            self.others |= prof.users - {"", self.name}
        return prof

    def _use_profile(self, path: str, collection: str) -> None:
        path = os.path.expanduser(path)
        if not os.path.exists(path):
            if collection != self.name:
                raise ValueError(
                    f"the profile of collection {collection!r} is missing ({path}), so it is "
                    "unknown which files it uses. Reconnect its disk, or remove the stale "
                    "record that names it; nothing was deleted"
                )
            self.missing_profile = path
            return
        known = self._profiles.get(_key(path))
        prof = known or self._add_profile(path, _read_json(path))
        prof.users.add(collection)

    def _note_shared(self) -> None:
        self.others.discard(self.name)
        for other in self.others:
            self._shared_files.add(_key(os.path.join(self.manifest_dir, f"{other}.pass.db")))
        for prof in self._profiles.values():
            if prof.users == {self.name}:
                continue
            self._shared_files |= {_key(prof.path), _key(_scan_json(prof.path))}
            for used in (prof.data.get("pass2_cache"), prof.data.get("blacklist")):
                if used and os.path.isabs(used):
                    self._shared_files.add(_key(used))
                elif used:
                    self._shared_names.add(os.path.basename(used).casefold())
            if prof.data.get("root"):
                self._shared_roots.append(prof.data["root"])

    def without_records(self, collections: Iterable[str]) -> List[str]:
        """Those with neither a manifest nor a profile: what they use is unknown."""
        known = self._recorded.union(*(p.users for p in self._profiles.values()))
        return sorted(set(collections) - known)

    def own_profiles(self) -> List[_Profile]:
        return [p for p in self._profiles.values() if p.users == {self.name}]

    def shared_profiles(self) -> List[_Profile]:
        return [p for p in self._profiles.values() if self.name in p.users and len(p.users) > 1]

    def shares_file(self, path: str) -> bool:
        return (
            _key(path) in self._shared_files
            or os.path.basename(path).casefold() in self._shared_names
        )

    def shares_folder(self, path: str) -> bool:
        return any(_overlap(path, root) for root in self._shared_roots)


# --- planning ----------------------------------------------------------------


def plan_delete(
    name: str,
    *,
    qdrant_url: Optional[str] = None,
    accounts_path: Optional[str] = None,
    profile_path: Optional[str] = None,
) -> DeletePlan:
    """List what deleting *name* removes and what it cannot. Changes nothing.

    ``profile_path`` adds a profile that no manifest or profile folder leads to.

    Raises:
        ValueError: when the delete must not go ahead: unsafe name, a sync account
            still feeding the collection, another collection sharing its files, an
            unreadable record, or Qdrant out of reach.
    """
    if not name or safe_dirname(name) != name:
        raise ValueError("collection name may only use letters, digits, '.', '_' and '-'")
    accounts = _accounts(accounts_path)
    feeding = [a for a in accounts if _same_storage(a.collection, name)]
    if feeding:
        raise ValueError(_feeding_message(name, feeding))
    if profile_path:
        profile_path = _check_profile(profile_path, name)
    machine = _Machine(name, accounts, profile_path)
    own = machine.own_profiles()
    url = qdrant_url or _profile_url(own)
    in_qdrant, others = _ask_qdrant(url, name)
    clash = sorted(o for o in machine.others | others if o != name and _same_storage(o, name))
    if clash:
        raise ValueError(
            f"collection {clash[0]!r} shares files with {name!r} (the names differ only by "
            "case or punctuation); nothing was deleted"
        )

    plan = DeletePlan(
        name,
        url,
        in_qdrant,
        url_given=bool(qdrant_url),
        accounts_path=accounts_path,
        profile_given=profile_path,
    )
    if not in_qdrant:
        plan.kept.append(f"no Qdrant collection {name!r} at {url}: it may be on another server")
    if machine.missing_profile:
        plan.kept.append(
            f"the recorded profile {machine.missing_profile} is missing: if its disk is not "
            "connected, connect it first, or the files it names stay behind"
        )
    for shared in machine.shared_profiles():
        plan.kept.append(f"{shared.path}: another collection uses this profile")

    _plan_store(plan)
    _plan_imports(plan, machine, own)
    _plan_files(plan, machine, own, machine.without_records(others))
    _plan_records(plan, machine, own)
    _plan_raw_mail(plan, machine, own)
    return plan


def _feeding_message(name: str, accounts: list) -> str:
    """The account entry can be the only pointer to these paths, so spell them out
    before asking for its removal."""
    lines = [f"a sync account still feeds {name!r} and would create it again; nothing was deleted."]
    for a in accounts:
        lines.append(f"  account {a.id}")
        lines.append(f"    profile:    {a.profile or '(none)'}")
        lines.append(f"    spool_root: {a.spool_root or '(none)'} (raw mail, never deleted here)")
    lines.append("Note these paths, then remove the account from accounts.yaml and run again")
    lines[-1] += " with --profile PATH." if any(a.profile for a in accounts) else "."
    return "\n".join(lines)


def _check_profile(path: str, name: str) -> str:
    full = os.path.abspath(os.path.expanduser(path))
    if not os.path.exists(full):
        raise ValueError(
            f"no such profile: {full}. If an earlier run already removed it, leave out "
            "--profile; nothing was deleted"
        )
    if _read_json(full).get("collection") != name:
        raise ValueError(f"{full} does not name collection {name!r}; nothing was deleted")
    return full


def _profile_url(own: List[_Profile]) -> str:
    urls = {str(p.data["qdrant_url"]).rstrip("/") for p in own if p.data.get("qdrant_url")}
    if len(urls) > 1:
        raise ValueError(
            "this collection's profiles name different Qdrant servers; pass --qdrant-url"
        )
    return urls.pop() if urls else DEFAULT_QDRANT_URL


def _ask_qdrant(url: str, name: str) -> Tuple[bool, Set[str]]:
    try:
        names = {c.name for c in _client(url).get_collections().collections}
    except Exception as exc:  # noqa: BLE001 - any failure to look means: do not delete
        raise ValueError(
            f"Qdrant not reachable at {url} ({type(exc).__name__}); nothing was deleted"
        ) from exc
    return name in names, names - {name}


def _plan_store(plan: DeletePlan) -> None:
    root = os.path.abspath(os.path.expanduser(resolve_attach_store()))
    store = os.path.join(root, plan.name)
    if os.path.islink(store):
        plan.kept.append(f"{store}: a symlink, not followed")
    elif _is_file(os.path.join(store, "index.db")):
        plan.store = store
    elif os.path.lexists(store):
        plan.kept.append(f"{store}: has no index.db, so it is not an attachment store")
    if _is_file(os.path.join(root, "index.db")):
        plan.kept.append(
            f"{root}: an old store shared by all collections; it may hold attachments of this one"
        )


def _plan_imports(plan: DeletePlan, machine: _Machine, own: List[_Profile]) -> None:
    candidates = [os.path.dirname(os.path.realpath(p.path)) for p in own]
    candidates += [os.path.dirname(p.data["root"]) for p in own if _absolute(p.data.get("root"))]
    if machine.missing_profile:  # a run that stopped after the profile was gone
        candidates.append(os.path.dirname(machine.missing_profile))
    for directory in dict.fromkeys(os.path.realpath(c) for c in candidates):
        if not os.path.lexists(os.path.join(directory, MARKER)):
            continue
        problem = _marker_problem(directory, plan.name)
        if not problem and machine.shares_folder(os.path.join(directory, EML_DIR)):
            problem = "another collection reads mail in or around this folder"
        if problem:
            plan.kept.append(f"{directory}: {problem}")
            continue
        profile = os.path.join(directory, f"{plan.name}.profile.json")
        mail, foreign = _sweep_mail(os.path.join(directory, EML_DIR), remove=False)
        if foreign:
            plan.kept.append(
                f"{os.path.join(directory, EML_DIR)}: {foreign} file(s) the import did not create"
            )
        removable = _is_file(profile) and not machine.shares_file(profile)
        plan.imports.append(ImportDir(directory, mail, profile if removable else None))


def _plan_files(
    plan: DeletePlan, machine: _Machine, own: List[_Profile], unrecorded: List[str]
) -> None:
    caches = [os.path.join(machine.manifest_dir, f"{plan.name}.pass.db")]
    scans = [_scan_json(p.path) for p in own]
    for prof in own:
        cache = prof.data.get("pass2_cache")
        if isinstance(cache, str) and os.path.isabs(cache):
            caches.append(cache)
        elif cache:
            plan.kept.append(f"pass cache {cache}: a relative path, so its folder is not known")
        if prof.data.get("blacklist"):
            plan.kept.append(f"skip list {prof.data['blacklist']} (file hashes, no mail)")
    for item in plan.imports:
        caches.append(os.path.join(item.directory, f"{plan.name}.pass.db"))
        scans.append(_scan_json(os.path.join(item.directory, f"{plan.name}.profile.json")))
    # Where mailrag itself puts this collection's cache. Anywhere else was chosen
    # by hand, and may have been chosen for a collection we know nothing about.
    default = {_key(os.path.join(machine.manifest_dir, f"{plan.name}.pass.db"))}
    default |= {_key(os.path.join(i.directory, f"{plan.name}.pass.db")) for i in plan.imports}
    for base in dict.fromkeys(caches + scans):
        in_doubt = bool(unrecorded) and base not in scans and _key(base) not in default
        related = [base] if base in scans else [base, *(base + s for s in _SQLITE_SIDECARS)]
        for path in related:
            if not os.path.lexists(path):
                continue
            if machine.shares_file(base) or machine.shares_file(path):
                plan.kept.append(f"{path}: another collection uses it")
            elif in_doubt:
                plan.kept.append(
                    f"{path}: collection {unrecorded[0]!r} has no profile or manifest here, "
                    "so it may use this pass cache too"
                )
            elif not _is_file(path):
                plan.kept.append(f"{path}: not a regular file, not followed")
            else:
                plan.files.append(path)


def _plan_records(plan: DeletePlan, machine: _Machine, own: List[_Profile]) -> None:
    in_imports = {_key(i.profile) for i in plan.imports if i.profile}
    for prof in own:
        if _key(prof.path) in in_imports or _key(prof.path) == _key(machine.manifest):
            continue
        if _is_file(prof.path):
            plan.profiles.append(prof.path)
        else:
            plan.kept.append(f"{prof.path}: a symlinked profile, not followed")
    if not os.path.lexists(machine.manifest):
        return
    if not machine.manifest_data:
        plan.kept.append(f"{machine.manifest}: not this collection's manifest")
    elif machine.shares_file(machine.manifest):
        plan.kept.append(f"{machine.manifest}: another collection uses it")
    elif not _is_file(machine.manifest):
        plan.kept.append(f"{machine.manifest}: a symlink, not followed")
    else:
        plan.manifest = machine.manifest


def _plan_raw_mail(plan: DeletePlan, machine: _Machine, own: List[_Profile]) -> None:
    imported = {_key(os.path.join(i.directory, EML_DIR)) for i in plan.imports}
    roots = [p.data.get("root") for p in own] + [machine.manifest_data.get("source")]
    for root in dict.fromkeys(r for r in roots if isinstance(r, str) and r):
        if _key(root) not in imported and os.path.exists(os.path.expanduser(root)):
            plan.kept.append(f"raw mail in {root}: not created by `mailrag import`")


def always_kept() -> List[str]:
    """What this command can never remove, whatever the collection."""
    from src.mcp_server.usage import resolve_usage_log

    log = resolve_usage_log() or "the MCP usage log"
    return [
        "the original export files (mbox, zip) the mail came from",
        f"past queries in the MCP usage log ({log})",
        "Qdrant snapshots of the collection",
        "sync state rows (~/.mailrag/sync_state.db) of accounts that once fed it",
        "an attachment store built with `attachments build --store PATH`",
        "a scan report written with `scan --json PATH`",
        "backups: Time Machine, cloud backup, copies on other machines",
    ]


# --- deleting ----------------------------------------------------------------


def execute(plan: DeletePlan) -> None:
    """Carry out *plan*. Stops at the first failure and says how to finish.

    Raises:
        ValueError: also when Qdrant does not have the collection and nobody said
            which server to ask: deleting the records would hide where it lives.
    """
    if not plan.in_qdrant and not plan.url_given:
        raise ValueError(
            f"Qdrant at {plan.qdrant_url} has no collection {plan.name!r}; nothing was deleted. "
            "If it is on another server, pass that server with --qdrant-url. If it was never "
            f"indexed or is already gone, confirm with: {plan.rerun()}"
        )
    with _import_locks(plan):
        if plan.in_qdrant:
            _drop_collection(plan)
        try:
            if plan.store:
                _remove_store(plan.store)
            for path in plan.files:
                _unlink(path)
            for item in plan.imports:
                _remove_import(item)
            for path in plan.profiles:
                _unlink(path)
            if plan.manifest:
                _unlink(plan.manifest)
        except OSError as exc:
            raise ValueError(
                f"stopped: could not remove {exc.filename or 'a file'} "
                f"({exc.strerror or type(exc).__name__}). Fix that, then finish with: {plan.rerun()}"
            ) from exc


def _drop_collection(plan: DeletePlan) -> None:
    try:
        client = _client(plan.qdrant_url)
        client.delete_collection(plan.name)
        gone = not client.collection_exists(plan.name)
    except Exception as exc:  # noqa: BLE001 - unconfirmed is treated as not done
        raise ValueError(
            f"Qdrant did not confirm the deletion ({type(exc).__name__}); no file was deleted. "
            f"Try again with: {plan.rerun()}"
        ) from exc
    if not gone:
        raise ValueError(f"Qdrant still has {plan.name!r}; no file was deleted")


def _remove_store(store: str) -> None:
    """Only what AttachmentStore writes. index.db goes last: it identifies a store."""
    blobs = os.path.join(store, "blobs")
    if os.path.lexists(blobs):
        shutil.rmtree(blobs)  # refuses a symlink, and never follows one inside
    index = os.path.join(store, "index.db")
    for suffix in (*_SQLITE_SIDECARS, ""):
        _unlink(index + suffix)
    _rmdir_if_empty(store)


def _remove_import(item: ImportDir) -> None:
    eml = os.path.join(item.directory, EML_DIR)
    _sweep_mail(eml, remove=True)
    if os.path.isdir(eml) and not os.path.islink(eml):
        _rmdir_if_empty(eml)
    if item.profile:
        _unlink(item.profile)
    _unlink(os.path.join(item.directory, f"{MARKER}.tmp"))
    _unlink(os.path.join(item.directory, MARKER))
    # After the marker, so no new import can start in here while it still exists.
    _unlink(os.path.join(item.directory, LOCK))
    _rmdir_if_empty(item.directory)


@contextmanager
def _import_locks(plan: DeletePlan) -> Iterator[None]:
    """Hold the importer's own lock on every directory, before anything is deleted."""
    held: List[int] = []
    try:
        for item in plan.imports:
            flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW
            try:
                held.append(os.open(os.path.join(item.directory, LOCK), flags, 0o600))
                fcntl.flock(held[-1], fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(
                    f"an import is running in {item.directory}; nothing was deleted"
                ) from exc
            except OSError as exc:
                raise ValueError(
                    f"cannot lock {item.directory} ({exc.strerror}); nothing was deleted"
                ) from exc
            problem = _marker_problem(item.directory, plan.name)
            if problem:
                raise ValueError(f"{item.directory}: {problem}; nothing was deleted")
        yield
    finally:
        for fd in held:
            os.close(fd)


# --- files -------------------------------------------------------------------


def _absolute(path: object) -> bool:
    return isinstance(path, str) and os.path.isabs(path)


def _is_file(path: str) -> bool:
    """A regular file, not a link to one."""
    try:
        return stat.S_ISREG(os.lstat(path).st_mode)
    except OSError:
        return False


def _marker_problem(directory: str, name: str) -> Optional[str]:
    """Why *directory* is not a deletable import of *name*, or None when it is."""
    path = os.path.join(directory, MARKER)
    try:
        if not _is_file(path):
            raise ValueError
        with open(path, encoding="utf-8") as fh:
            marker = json.load(fh)
        owner, written_for = marker.get("collection"), marker.get("directory")
    except (OSError, ValueError, AttributeError):
        return "its import marker cannot be read"
    if owner != name:
        return "holds the import of another collection"
    if written_for != os.path.realpath(directory):
        return "its import marker was written for another place (moved or copied?)"
    return None


def _raise(exc: OSError) -> None:
    raise exc


def _sweep_mail(top: str, *, remove: bool) -> Tuple[int, int]:
    """Count (and with *remove*, delete) the messages the importer wrote under *top*.

    Returns ``(messages, other files)``. Anything without the importer's own
    folder and file names is somebody else's and stays, symlinks included.
    """
    if not os.path.lexists(top):
        return 0, 0
    if os.path.islink(top) or not os.path.isdir(top):
        return 0, 1
    mail = foreign = 0
    walk = os.fwalk(top, topdown=False, onerror=_raise, follow_symlinks=False)
    for base, dirs, files, fd in walk:
        rel = "" if base == top else os.path.relpath(base, top)
        for entry in files:
            regular = stat.S_ISREG(os.stat(entry, dir_fd=fd, follow_symlinks=False).st_mode)
            temp = rel == ".tmp" and entry.endswith(".eml")  # left by a killed import
            written = bool(_MAIL_DIR.fullmatch(rel) and _MAIL_FILE.fullmatch(entry))
            if not regular or not (temp or written):
                foreign += 1
                continue
            mail += written
            if remove:
                os.unlink(entry, dir_fd=fd)
        for entry in dirs:
            if stat.S_ISLNK(os.stat(entry, dir_fd=fd, follow_symlinks=False).st_mode):
                foreign += 1
            elif remove and _IMPORT_DIR.fullmatch(f"{rel}/{entry}".lstrip("/")):
                _rmdir_if_empty(entry, dir_fd=fd)
    return mail, foreign


def _unlink(path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass  # removed by an earlier run that stopped half way


def _rmdir_if_empty(path: str, *, dir_fd: Optional[int] = None) -> None:
    try:
        os.rmdir(path, dir_fd=dir_fd)
    except FileNotFoundError:
        pass
    except OSError as exc:
        if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
            raise


def render(plan: DeletePlan, *, dry_run: bool) -> Iterable[str]:
    """The report, one line at a time."""
    yield f"{'would remove' if dry_run else 'removing'}:"
    for line in plan.removals() or ["nothing"]:
        yield f"  {line}"
    yield "not removed, look at these yourself:"
    for line in plan.kept + always_kept():
        yield f"  {line}"
