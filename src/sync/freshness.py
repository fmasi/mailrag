"""Is the index behind the mailbox? A check against the source, not the ledger.

``health.py`` asks whether runs succeed. A run can end 'ok' while new mail never
arrives in the index (a stuck cursor, a folder left out, a silent deferral), and
only the mailbox itself can show that. This asks it, read-only, for arrival dates
and nothing else: no bodies, no subjects.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

from src.sync.health import STALE_AFTER_HOURS

# A second copy of an indexed message (filed twice) can carry a slightly later
# arrival time than the one the ledger kept.
_SAME_MESSAGE = timedelta(minutes=5)


def source_lag_warning(
    account,
    source,
    newest_indexed: Optional[str],
    now: datetime,
    stale_after_hours: int = STALE_AFTER_HOURS,
) -> Optional[str]:
    """A warning if mail older than the threshold is newer than anything indexed.

    Measured by how long the unindexed mail has been waiting, not by the gap
    between the two newest dates: after a quiet weekend that gap is days wide the
    moment one new message lands, with nothing wrong. It cannot see a hole older
    than the newest indexed message.

    Raises ``ValueError`` when the source cannot answer, so that "could not look"
    is never read as "up to date".
    """
    if not newest_indexed:
        return "nothing has been indexed yet"
    arrivals_since = getattr(source, "arrivals_since", None)
    if arrivals_since is None:
        raise ValueError("this source type cannot be checked")
    indexed = datetime.fromisoformat(newest_indexed)
    if indexed.tzinfo is None:
        indexed = indexed.replace(tzinfo=timezone.utc)
    cutoff = now - timedelta(hours=stale_after_hours)
    waiting = []
    for folder in source.list_folders():
        if not account.wants(folder.role):
            continue
        waiting += [
            when
            for when in arrivals_since(folder, indexed)
            if indexed + _SAME_MESSAGE < when < cutoff
        ]
    if not waiting:
        return None
    return (
        f"index is behind the mailbox — {len(waiting)} message(s) newer than anything "
        f"indexed have waited over {stale_after_hours}h (oldest arrived "
        f"{min(waiting):%Y-%m-%d %H:%M} UTC, newest indexed {indexed:%Y-%m-%d %H:%M} UTC)"
    )
