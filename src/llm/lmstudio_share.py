"""Share one LM Studio server with other projects: one large model at a time.

Several projects on the owner's Mac (mailrag, parley, the IF sessions, ...) use
one LM Studio, and 48 GB of RAM holds one large model. They coordinate through
a one-line claim file (``~/.lmstudio/claim`` there)::

    <project> <model> <until, UTC ISO time>

A project about to cause a load reads the claim and the loaded models first. If
a live claim names a *different* model, or a different large model is already
loaded, it does not load: mailrag defers its judge stage to the next tick.
Otherwise it writes its own claim, keeps it fresh while it works, and deletes it
when done (if it is still its own).

mailrag never runs ``lms load``. Its first request loads the model just-in-time,
so that request is the load this gate guards. Embedding models don't count.

Opt-in: nothing happens unless ``$RAG_LLM_CLAIM_FILE`` names the claim file and
the LLM endpoint is local. Every public function here is best-effort and never
raises: coordination must not be the reason a sync run fails.
"""

from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional

log = logging.getLogger(__name__)

PROJECT = "mailrag"
CLAIM_MINUTES = 15  # a claim outlives a refresh interval with room to spare
_SMALL_TYPES = frozenset({"embeddings"})  # exempt by the shared rule


@dataclass(frozen=True)
class Claim:
    project: str
    model: str
    until: datetime  # aware, UTC


def parse_claim(text: str) -> Optional[Claim]:
    """The claim in ``text``, or ``None`` when it is not exactly three fields."""
    parts = (text or "").split()
    if len(parts) != 3:
        return None
    project, model, until_raw = parts
    try:
        until = datetime.fromisoformat(until_raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if until.tzinfo is None:
        until = until.replace(tzinfo=timezone.utc)
    return Claim(project, model, until.astimezone(timezone.utc))


def read_claim(path: Path, now: datetime) -> Optional[Claim]:
    """The live claim at ``path``: ``None`` if missing, unreadable, malformed or expired."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    claim = parse_claim(text)
    if claim is None or claim.until <= now:
        return None
    return claim


def format_claim(claim: Claim) -> str:
    return f"{claim.project} {claim.model} {claim.until.strftime('%Y-%m-%dT%H:%MZ')}\n"


def write_claim(path: Path, claim: Claim) -> None:
    """Write ``claim`` atomically: a reader never sees half a line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".claim-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(format_claim(claim))
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def loaded_large_models(
    base_url: str, api_key: str, get: Optional[Callable] = None
) -> Optional[list[str]]:
    """Ids of the non-embedding models LM Studio has loaded, or ``None`` if it
    could not be asked or answered in an unexpected shape."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    try:
        if get is None:
            import httpx  # noqa: PLC0415

            get = httpx.get
        resp = get(
            f"{root}/api/v0/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=5.0,
        )
        resp.raise_for_status()
        rows = resp.json().get("data") or []
        return [
            str(r.get("id"))
            for r in rows
            if r.get("state") == "loaded" and r.get("type") not in _SMALL_TYPES
        ]
    except Exception as exc:  # noqa: BLE001 — any failure means "could not ask"
        log.info("could not list LM Studio's loaded models (%s)", type(exc).__name__)
        return None


def _blocking(claim: Optional[Claim], model: str) -> Optional[str]:
    """Why a live claim stops us loading ``model``, or ``None``. A claim on any
    other model blocks, whoever holds it (an interactive mailrag session too)."""
    if claim is not None and claim.model != model:
        return (
            f"LM Studio is claimed by {claim.project} for another model until {claim.until:%H:%MZ}"
        )
    return None


def _stamp(path: Path, model: str, now: datetime) -> None:
    """Write our claim unless a live claim says otherwise. Re-reads first, so a
    claim another project wrote a moment ago is never overwritten."""
    claim = read_claim(path, now)
    if claim is not None and claim.project != PROJECT:
        return  # someone else's: on another model we would not be here; on ours, shared
    if claim is not None and claim.model != model:
        return
    write_claim(path, Claim(PROJECT, model, now + timedelta(minutes=CLAIM_MINUTES)))


def check_and_claim(
    model: str,
    *,
    claim_path: Path,
    base_url: str,
    api_key: str,
    now: Optional[datetime] = None,
    get: Optional[Callable] = None,
) -> Optional[str]:
    """``None`` to go ahead (claiming the server when that is ours to do), or the
    reason to defer."""
    now = now or datetime.now(timezone.utc)
    reason = _blocking(read_claim(claim_path, now), model)
    if reason:
        return reason

    loaded = loaded_large_models(base_url, api_key, get=get)
    if loaded is None:
        return None  # the judge's own probe reports an unreachable server
    others = [m for m in loaded if m != model]
    if others:
        return f"another large model is loaded in LM Studio ({', '.join(sorted(others))})"

    # The model list took a round trip; a claim may have landed meanwhile.
    reason = _blocking(read_claim(claim_path, now), model)
    if reason:
        return reason
    try:
        _stamp(claim_path, model, now)
    except OSError as exc:
        log.warning("could not write the LM Studio claim file (%s)", type(exc).__name__)
    return None


def release_claim(path: Path, model: str, now: Optional[datetime] = None) -> None:
    """Delete the claim if it is still ours for ``model``; leave anything else."""
    now = now or datetime.now(timezone.utc)
    claim = read_claim(path, now)
    if claim is not None and claim.project == PROJECT and claim.model == model:
        path.unlink(missing_ok=True)


# --- The sync's hooks, configured from the environment ----------------------


def _claim_path() -> Optional[Path]:
    """The claim file when the gate is on: opted in and the endpoint is local."""
    raw = (os.environ.get("RAG_LLM_CLAIM_FILE") or "").strip()
    if not raw:
        return None
    from src.llm.client import is_local_endpoint, resolve_llm_api_base  # noqa: PLC0415

    if not is_local_endpoint(resolve_llm_api_base()):
        return None
    return Path(raw).expanduser()


def gate(model: str) -> Optional[str]:
    """Before the judge stage: ``None`` to go ahead, else the reason to defer."""
    try:
        path = _claim_path()
        if path is None:
            return None
        from src.llm.client import _resolve_api_key, resolve_llm_api_base  # noqa: PLC0415

        return check_and_claim(
            model, claim_path=path, base_url=resolve_llm_api_base(), api_key=_resolve_api_key()
        )
    except Exception as exc:  # noqa: BLE001 — never fail a run over coordination
        log.warning("LM Studio claim check failed (%s); going ahead", type(exc).__name__)
        return None


def refresh(model: str) -> None:
    """During a long sweep: push our claim's expiry out again."""
    try:
        path = _claim_path()
        if path is not None:
            _stamp(path, model, datetime.now(timezone.utc))
    except Exception as exc:  # noqa: BLE001
        log.info("LM Studio claim refresh failed (%s)", type(exc).__name__)


def release(model: str) -> None:
    """After the judge stage: give the server back."""
    try:
        path = _claim_path()
        if path is not None:
            release_claim(path, model)
    except Exception as exc:  # noqa: BLE001
        log.info("LM Studio claim release failed (%s)", type(exc).__name__)
