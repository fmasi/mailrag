"""Is the index behind the mailbox? A check against the source, not the ledger.

``health.py`` asks whether runs succeed. A run can end 'ok' while new mail never
arrives in the index, and only the mailbox itself can show that. This asks it,
read-only, for arrival dates and nothing else: no bodies, no subjects. Two
questions, both about mail that has waited longer than the threshold:

* per folder, is there mail above the sync cursor (never fetched)?
* for the account, is there mail newer than anything indexed (fetched, not indexed)?
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import List

from src.sync.health import STALE_AFTER_HOURS

# A second copy of an indexed message (filed twice) can carry a slightly later
# arrival time than the one the ledger kept. New mail inside this margin is
# missed too, which does not matter against a threshold of hours.
_SAME_MESSAGE = timedelta(minutes=5)


class Uncheckable(ValueError):
    """This kind of source cannot be asked what is waiting. Safe to print."""


def source_lag_warnings(
    account,
    source,
    state,
    now: datetime,
    stale_after_hours: int = STALE_AFTER_HOURS,
) -> List[str]:
    """Warnings about mail that has waited too long; empty means up to date.

    Measured by how long the mail has been waiting, not by the gap between the two
    newest dates: after a quiet weekend that gap is days wide the moment one new
    message lands, with nothing wrong. It cannot see a message that was fetched,
    never indexed, and is older than the newest indexed one.

    Raises ``Uncheckable`` (or the source's own error) when the source cannot answer, so that "could not look"
    is never read as "up to date".
    """
    if not hasattr(source, "arrivals_after"):
        raise Uncheckable("this source type cannot be checked")
    cutoff = now - timedelta(hours=stale_after_hours)
    newest = state.newest_settled(account.id, before=(now + timedelta(days=1)).isoformat())
    warnings = [] if newest else ["nothing has been indexed yet"]
    indexed = datetime.fromisoformat(newest) if newest else None
    if indexed is not None and indexed.tzinfo is None:
        indexed = indexed.replace(tzinfo=timezone.utc)
    unindexed: List[datetime] = []
    for listed in source.list_folders():
        if not account.wants(listed.role):
            continue
        folder = source.open_folder(listed)
        cursor, generation = state.get_cursor(account.id, folder.name)
        # same test as the runner: a blank generation on either side voids nothing
        if cursor is None or (folder.generation and generation and folder.generation != generation):
            cursor = source.initial_cursor(folder)
        unfetched = [when for when in source.arrivals_after(folder, cursor) if when < cutoff]
        if unfetched:
            warnings.append(
                f"folder {folder.name}: {len(unfetched)} message(s) not fetched after "
                f"{stale_after_hours}h (oldest arrived {min(unfetched):%Y-%m-%d %H:%M} UTC)"
            )
        if indexed is not None:
            unindexed += [
                when
                for when in source.arrivals_since(folder, indexed)
                if indexed + _SAME_MESSAGE < when < cutoff
            ]
    if unindexed:
        warnings.append(
            f"index is behind the mailbox — {len(unindexed)} message(s) or copies newer than "
            f"anything indexed have waited over {stale_after_hours}h (oldest arrived "
            f"{min(unindexed):%Y-%m-%d %H:%M} UTC, newest indexed {indexed:%Y-%m-%d %H:%M} UTC)"
        )
    return warnings
