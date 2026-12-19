"""``sync --status --check-source``: mail waiting in the mailbox that the index lacks."""

import contextlib
import io
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest import mock

from src.cli import _check_source, main
from src.sync.freshness import source_lag_warnings
from src.sync.imap_source import ImapSource
from src.sync.sources import Cursor, Folder
from src.sync.state import SyncState

NOW = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
INDEXED = "2026-12-15T09:00:00+00:00"
ACCOUNT = SimpleNamespace(id="acct", wants=lambda role: role != "trash")


class _Source:
    def __init__(self, unfetched=None, **folders):
        self.folders = folders
        self.unfetched = unfetched or {}

    def list_folders(self):
        return [SimpleNamespace(name=n, role=n, generation="1") for n in self.folders]

    def open_folder(self, folder):
        return folder

    def initial_cursor(self, folder):
        return "initial"

    def arrivals_since(self, folder, since):
        return self.folders[folder.name]

    def arrivals_after(self, folder, cursor):
        return self.unfetched.get(folder.name, [])


def _ledger(newest=INDEXED):
    return SimpleNamespace(
        newest_settled=lambda _id, before: newest,
        get_cursor=lambda _id, _folder: ("cursor", "1"),
    )


def _ago(**kw):
    return NOW - timedelta(**kw)


class TestSourceLag(unittest.TestCase):
    def _warnings(self, source, newest=INDEXED):
        return source_lag_warnings(ACCOUNT, source, _ledger(newest), NOW)

    def test_mail_newer_than_the_index_and_waiting_over_a_day_is_reported(self):
        [warning] = self._warnings(_Source(inbox=[_ago(hours=30), _ago(hours=50), _ago(hours=1)]))
        self.assertIn("2 message(s)", warning)
        self.assertIn("2026-12-17 10:00", warning)  # the oldest one waiting

    def test_a_stuck_folder_is_seen_while_another_keeps_indexing(self):
        source = _Source(inbox=[], sent=[], unfetched={"inbox": [_ago(days=9)]})
        [warning] = self._warnings(source, newest=_ago(hours=1).isoformat())
        self.assertIn("folder inbox: 1 message(s) not fetched", warning)

    def test_a_folder_reporting_no_generation_keeps_its_cursor(self):
        source = _Source(inbox=[])
        source.list_folders = lambda: [SimpleNamespace(name="inbox", role="inbox", generation="")]
        source.initial_cursor = lambda folder: self.fail("the cursor was thrown away")
        self.assertEqual(self._warnings(source), [])

    def test_new_mail_after_a_quiet_spell_is_not_an_alarm(self):
        recent = [_ago(minutes=5)]
        self.assertEqual(self._warnings(_Source(inbox=recent, unfetched={"inbox": recent})), [])

    def test_the_indexed_message_itself_and_excluded_folders_do_not_count(self):
        indexed = datetime.fromisoformat(INDEXED)
        source = _Source(inbox=[indexed, indexed + timedelta(minutes=1)], trash=[_ago(days=2)])
        self.assertEqual(self._warnings(source), [])

    def test_an_empty_index_and_an_uncheckable_source_are_never_up_to_date(self):
        self.assertEqual(self._warnings(_Source(), newest=None), ["nothing has been indexed yet"])
        with self.assertRaises(ValueError):
            self._warnings(SimpleNamespace(list_folders=lambda: []))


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

    def test_after_the_cursor_ignores_the_uid_the_server_echoes_back(self):
        source = ImapSource(host="h", login="u", password="p", client=_Client())
        got = source.arrivals_after(Folder("INBOX"), Cursor("uid", {"last_uid": 7}))
        self.assertEqual(got, [NOW - timedelta(hours=8)])

    def test_a_failed_search_raises(self):
        source = ImapSource(host="h", login="u", password="p", client=_Client(fail=True))
        with self.assertRaises(Exception):
            source.arrivals_since(Folder("INBOX"), NOW)


class TestCheckSourceCommand(unittest.TestCase):
    def test_a_mailbox_that_cannot_be_reached_is_a_failure(self):
        state = _ledger()
        out = io.StringIO()
        with (
            mock.patch(
                "src.sync.factory.build_source",
                side_effect=RuntimeError("login as someone@example.com failed"),
            ),
            contextlib.redirect_stdout(out),
        ):
            code = _check_source(SimpleNamespace(id="acct"), state)
        self.assertEqual(code, 2)
        self.assertIn("could not check the mailbox (RuntimeError)", out.getvalue())
        self.assertNotIn("example.com", out.getvalue())

    def test_check_source_without_status_is_refused(self):
        out = io.StringIO()
        with (
            mock.patch("src.cli._sync_accounts", return_value=[]),
            mock.patch("src.cli._sync_state_path"),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(out),
        ):
            code = main(["sync", "--check-source"])
        self.assertNotEqual(code, 0)
        self.assertIn("--check-source goes with --status", out.getvalue())


class TestNewestSettled(unittest.TestCase):
    def test_counts_indexed_mail_and_ignores_dates_from_the_future(self):
        state = SyncState(":memory:")
        for key, date in (("a", "2026-12-10"), ("b", "2026-12-12"), ("c", "2031-01-01")):
            state.record_fetched("acct", message_key=key, internal_date=f"{date}T00:00:00+00:00")
        before = NOW.isoformat()
        self.assertIsNone(state.newest_settled("acct", before=before))
        state.mark_indexed("acct", ["a", "c"])
        self.assertEqual(state.newest_settled("acct", before=before), "2026-12-10T00:00:00+00:00")


if __name__ == "__main__":
    unittest.main()
