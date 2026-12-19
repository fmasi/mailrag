"""``sync --status --check-source``: mail waiting in the mailbox that the index lacks."""

import contextlib
import io
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest import mock

from src.cli import _check_source
from src.sync.freshness import source_lag_warning
from src.sync.imap_source import ImapSource
from src.sync.sources import Folder
from src.sync.state import SyncState

NOW = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
INDEXED = "2026-12-15T09:00:00+00:00"
ACCOUNT = SimpleNamespace(wants=lambda role: role != "trash")


class _Source:
    def __init__(self, **folders):
        self.folders = folders

    def list_folders(self):
        return [SimpleNamespace(name=n, role=n) for n in self.folders]

    def arrivals_since(self, folder, since):
        return self.folders[folder.name]


def _ago(**kw):
    return NOW - timedelta(**kw)


class TestSourceLag(unittest.TestCase):
    def _warning(self, source, newest=INDEXED):
        return source_lag_warning(ACCOUNT, source, newest, NOW)

    def test_mail_waiting_over_a_day_is_reported(self):
        warning = self._warning(_Source(inbox=[_ago(hours=30), _ago(hours=50), _ago(hours=1)]))
        self.assertIn("2 message(s)", warning)
        self.assertIn("2026-12-17 10:00", warning)  # the oldest one waiting

    def test_new_mail_after_a_quiet_spell_is_not_an_alarm(self):
        self.assertIsNone(self._warning(_Source(inbox=[_ago(minutes=5)])))

    def test_the_indexed_message_itself_and_excluded_folders_do_not_count(self):
        indexed = datetime.fromisoformat(INDEXED)
        source = _Source(inbox=[indexed, indexed + timedelta(minutes=1)], trash=[_ago(days=2)])
        self.assertIsNone(self._warning(source))

    def test_an_empty_index_and_an_uncheckable_source_are_never_up_to_date(self):
        self.assertIn("nothing has been indexed", self._warning(_Source(), newest=None))
        with self.assertRaises(ValueError):
            self._warning(SimpleNamespace(list_folders=lambda: []))


class _Client:
    def __init__(self, fail=False):
        self.searched = None
        self.fail = fail

    def capabilities(self):
        return (b"IMAP4REV1",)

    def select_folder(self, name, readonly=False):
        self.readonly = readonly
        return {b"UIDVALIDITY": 1}

    def search(self, criteria):
        if self.fail:
            raise RuntimeError("SEARCH failed")
        self.searched = criteria
        return [7, 8]

    def fetch(self, uids, parts):
        self.parts = parts
        return {u: {b"INTERNALDATE": NOW - timedelta(hours=u)} for u in uids}


class TestImapArrivals(unittest.TestCase):
    def test_reads_dates_only_read_only_from_a_day_before(self):
        client = _Client()
        source = ImapSource(host="h", login="u", password="p", client=client)
        got = source.arrivals_since(Folder("INBOX"), datetime.fromisoformat(INDEXED))
        self.assertEqual(sorted(got), [NOW - timedelta(hours=8), NOW - timedelta(hours=7)])
        self.assertEqual(client.searched, ["SINCE", "14-Dec-2026"])
        self.assertEqual(client.parts, ["INTERNALDATE"])
        self.assertTrue(client.readonly)

    def test_a_failed_search_raises(self):
        source = ImapSource(host="h", login="u", password="p", client=_Client(fail=True))
        with self.assertRaises(Exception):
            source.arrivals_since(Folder("INBOX"), NOW)


class TestCheckSourceCommand(unittest.TestCase):
    def test_a_mailbox_that_cannot_be_reached_is_a_failure(self):
        state = SimpleNamespace(newest_indexed=lambda _id: INDEXED)
        out = io.StringIO()
        with (
            mock.patch("src.sync.factory.build_source", side_effect=RuntimeError("no secret")),
            contextlib.redirect_stdout(out),
        ):
            behind = _check_source(SimpleNamespace(id="acct"), state)
        self.assertTrue(behind)
        self.assertIn("could not check the mailbox: no secret", out.getvalue())


class TestNewestIndexed(unittest.TestCase):
    def test_counts_only_indexed_messages(self):
        state = SyncState(":memory:")
        for key, day in (("a", "10"), ("b", "12")):
            state.record_fetched(
                "acct", message_key=key, internal_date=f"2026-12-{day}T00:00:00+00:00"
            )
        self.assertIsNone(state.newest_indexed("acct"))
        state.mark_indexed("acct", ["a"])
        self.assertEqual(state.newest_indexed("acct"), "2026-12-10T00:00:00+00:00")


if __name__ == "__main__":
    unittest.main()
