"""Share one LM Studio server with other projects: one large model at a time.

Several projects on the owner's Mac (mailrag, parley, the IF sessions, ...) use
one LM Studio, and 48 GB of RAM holds one large model. They coordinate through
a one-line claim file (``~/.lmstudio/claim`` there)::

    <project> <model> <until, UTC ISO time>

A project about to cause a load reads the claim and the loaded models first. If
another project holds an unexpired claim on a *different* model, or a different
large model is already loaded, it does not load: mailrag defers its judge stage
to the next tick. Otherwise it writes its own claim and goes ahead.

mailrag never runs ``lms load``. Its first request loads the model just-in-time,
so that request is the load this gate guards. Embedding models don't count.

Opt-in: nothing happens unless ``$RAG_LLM_CLAIM_FILE`` names the claim file and
the LLM endpoint is local. Without both, the gate always says go.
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
CLAIM_MINUTES = 15  # a judge sweep takes minutes; the request TTL unloads after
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
    could not be asked (the judge stage then reports the outage itself)."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    if get is None:
        import httpx  # noqa: PLC0415

        get = httpx.get
    try:
        resp = get(
            f"{root}/api/v0/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=5.0,
        )
        resp.raise_for_status()
        rows = resp.json().get("data", [])
    except Exception as exc:  # noqa: BLE001 — any failure means "could not ask"
        log.info("could not list LM Studio's loaded models (%s)", type(exc).__name__)
        return None
    return [
        str(r.get("id"))
        for r in rows
        if r.get("state") == "loaded" and r.get("type") not in _SMALL_TYPES
    ]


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
    reason to defer. Never raises for an unreachable server or a bad claim file."""
    now = now or datetime.now(timezone.utc)
    claim = read_claim(claim_path, now)
    if claim is not None and claim.project != PROJECT and claim.model != model:
        return (
            f"LM Studio is claimed by {claim.project} for another model until {claim.until:%H:%MZ}"
        )

    loaded = loaded_large_models(base_url, api_key, get=get)
    if loaded is None:
        return None
    others = [m for m in loaded if m != model]
    if others:
        return f"another large model is loaded in LM Studio ({', '.join(sorted(others))})"

    # Another project's live claim on this same model is shared use: leave it.
    if claim is None or claim.project == PROJECT:
        try:
            write_claim(claim_path, Claim(PROJECT, model, now + timedelta(minutes=CLAIM_MINUTES)))
        except OSError as exc:
            log.warning("could not write the LM Studio claim file (%s)", type(exc).__name__)
    return None


def gate(model: str) -> Optional[str]:
    """The sync's judge-stage gate, configured from the environment (see module doc)."""
    path = (os.environ.get("RAG_LLM_CLAIM_FILE") or "").strip()
    if not path:
        return None
    from src.llm.client import (  # noqa: PLC0415
        _resolve_api_key,
        is_local_endpoint,
        resolve_llm_api_base,
    )

    base_url = resolve_llm_api_base()
    if not is_local_endpoint(base_url):
        return None
    return check_and_claim(
        model,
        claim_path=Path(path).expanduser(),
        base_url=base_url,
        api_key=_resolve_api_key(),
    )
