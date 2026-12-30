import io
import os
import tempfile
import unittest
import zipfile
from collections import Counter
from unittest import mock

from src.ingest import mbox_import as mi
from src.ingest.local_source import resolve_index_files
from src.profile import CorpusProfile


def message(n, labels="Inbox", body="hello"):
    return (
        f"X-Gmail-Labels: {labels}\n"
        f"Message-ID: <{n}@example.test>\n"
        f"From: a{n}@example.test\n"
        f"Subject: synthetic {n}\n"
        "Date: Mon, 05 Jan 2026 10:00:00 +0000\n"
        "\n"
        f"{body}\n"
    )


def mbox(*messages):
    return "".join(
        f"From {i}@xxx Mon Jan 05 10:00:00 +0000 2026\n{m}\n" for i, m in enumerate(messages)
    ).encode()


class SplitTest(unittest.TestCase):
    def test_splits_and_unquotes(self):
        data = mbox(message(1, body="x\n\nFrom now on\n>From quoted\n>>From twice"), message(2))
        first, second = mi.iter_mbox_messages(io.BytesIO(data))
        self.assertIn(b"\nFrom now on\nFrom quoted\n>From twice\n", first)
        self.assertTrue(second.startswith(b"X-Gmail-Labels"))
        self.assertTrue(second.endswith(b"hello\n"))

    def test_crlf(self):
        data = mbox(message(1), message(2)).replace(b"\n", b"\r\n")
        self.assertEqual(len(list(mi.iter_mbox_messages(io.BytesIO(data)))), 2)

    def test_not_an_mbox_yields_nothing(self):
        self.assertEqual(list(mi.iter_mbox_messages(io.BytesIO(b"just text\n"))), [])

    def test_prose_and_a_separator_shaped_body_line_do_not_split(self):
        forged = "x\nFrom x@y Mon Jan 05 10:00:00 2026\nFrom: boss@example.test\n\nFrom January to March 2024"
        oddities = Counter()
        (only,) = mi.iter_mbox_messages(
            io.BytesIO(b"junk\n\n" + mbox(message(1, body=forged))), oddities
        )
        self.assertIn(b"boss@example.test", only)
        self.assertEqual(dict(oddities), {"unsplit": 1, "leading": 1})

    def test_odd_label_headers_do_not_raise(self):
        self.assertEqual(mi.gmail_labels(b"X-Gmail-Labels: =?UTF-8?Q?a=0Ab?=\n\n"), ["a b"])
        self.assertTrue(mi.gmail_labels(b"X-Gmail-Labels: " + b"a" * 200000 + b"\n\n"))

    def test_labels(self):
        self.assertEqual(
            mi.gmail_labels(b'X-Gmail-Labels: Inbox,"a, b",\n Spam\n\nx'), ["Inbox", "a, b", "Spam"]
        )
        self.assertEqual(
            mi.gmail_labels(b"X-Gmail-Labels: =?UTF-8?Q?Caf=C3=A9?=\n\n"), ["Caf\u00e9"]
        )
        self.assertEqual(mi.gmail_labels(b"Subject: x\n\nX-Gmail-Labels: Spam\n"), [])


class ImportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = os.path.realpath(tmp.name)
        env = {"MAILRAG_HOME": self.path("home"), "MAILRAG_PROFILE_DIR": self.path("profiles")}
        patcher = mock.patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.in_qdrant = self.patch("_in_qdrant", return_value=False)
        self.accounts = self.patch("_sync_accounts", return_value=[])

    def patch(self, name, **kw):
        patcher = mock.patch.object(mi, name, **kw)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def path(self, *parts):
        return os.path.join(self.tmp, *parts)

    def write(self, name, data):
        with open(self.path(name), "wb") as fh:
            fh.write(data)
        return self.path(name)

    def emls(self, directory):
        prof = CorpusProfile.load(self.path(directory, "person.profile.json"))
        return resolve_index_files(prof.resolved_root(), prof.selection_rules)[0]

    def test_zip_import_is_indexable_and_rerunnable(self):
        src = self.path("export-001.zip")
        with zipfile.ZipFile(src, "w") as z:
            z.writestr(
                "Takeout/Mail/all.mbox", mbox(message(1), message(2, "Spam"), message(3, "Chat"))
            )
            z.writestr("Takeout/readme.txt", "x")
        report = mi.import_mbox([src], self.path("out"), "person")
        self.assertEqual((report.written, dict(report.skipped)), (1, {"Spam": 1, "Chat": 1}))
        self.assertEqual(len(self.emls("out")), 1)
        again = mi.import_mbox([src], self.path("out"), "person")
        self.assertEqual((again.written, again.already_present), (0, 1))
        self.assertFalse(os.path.exists(self.path("out", "eml", ".tmp")))
        self.assertEqual(mi.read_marker(self.path("out"))["collection"], "person")

    def test_newer_export_adds_only_new_mail(self):
        mi.import_mbox([self.write("a.mbox", mbox(message(1)))], self.path("out"), "person")
        report = mi.import_mbox(
            [self.write("b.mbox", mbox(message(1), message(2)))], self.path("out"), "person"
        )
        self.assertEqual((report.written, report.already_present), (1, 1))

    def test_keep_all(self):
        src = self.write("a.mbox", mbox(message(1, "Spam")))
        self.assertEqual(
            mi.import_mbox([src], self.path("out"), "person", skip_labels=()).written, 1
        )

    def test_refuses_a_directory_with_other_content(self):
        os.makedirs(self.path("out"))
        self.write("out/keep.txt", b"x")
        with self.assertRaisesRegex(ValueError, "not empty"):
            mi.import_mbox([self.write("a.mbox", mbox(message(1)))], self.path("out"), "person")

    def test_refuses_another_collections_directory_and_name(self):
        src = self.write("a.mbox", mbox(message(1)))
        mi.import_mbox([src], self.path("out"), "person")
        with self.assertRaisesRegex(ValueError, "another collection"):
            mi.import_mbox([src], self.path("out"), "someone")
        with self.assertRaisesRegex(ValueError, "already in use"):
            mi.import_mbox([src], self.path("elsewhere"), "person")

    def test_refuses_bad_names_and_inputs(self):
        src = self.write("a.mbox", mbox(message(1)))
        with self.assertRaisesRegex(ValueError, "letters"):
            mi.import_mbox([src], self.path("out"), "../x")
        with self.assertRaisesRegex(ValueError, "no such file"):
            mi.import_mbox([self.path("nope")], self.path("out"), "person")
        empty = self.path("empty.zip")
        with zipfile.ZipFile(empty, "w") as z:
            z.writestr("a.txt", "x")
        with self.assertRaisesRegex(ValueError, "no mail found"):
            mi.import_mbox([empty], self.path("out"), "person")

    def source(self, *messages):
        return self.write("a.mbox", mbox(*(messages or (message(1),))))

    def refused(self, pattern, into="out", name="person"):
        with self.assertRaisesRegex(ValueError, pattern):
            mi.import_mbox([self.source()], self.path(into), name)

    def test_refuses_a_name_held_by_a_manifest_an_account_or_qdrant(self):
        os.makedirs(self.path("home"))
        self.write("home/onboarded.json", b'{"collection": "onboarded"}')
        self.refused("already in use", name="Onboarded")
        self.accounts.return_value = [mock.Mock(collection="work", spool_root=None)]
        self.refused("already in use", name="work")
        self.in_qdrant.return_value = True
        self.refused("Qdrant already has")

    def test_names_differing_only_by_case_collide(self):
        mi.import_mbox([self.source()], self.path("out"), "person")
        self.refused("already in use", into="other", name="Person")

    def test_refuses_to_nest_inside_another_import_or_corpus(self):
        mi.import_mbox([self.source()], self.path("out"), "person")
        self.refused("inside another import", into="out/eml/n", name="second")
        os.makedirs(self.path("profiles"))
        CorpusProfile(root=self.path("shared"), collection="work").save(
            self.path("profiles", "w.profile.json")
        )
        self.refused("overlaps", into="shared/p", name="third")

    def test_moved_directory_gets_its_paths_updated(self):
        mi.import_mbox([self.source()], self.path("out"), "person")
        os.rename(self.path("out"), self.path("moved"))
        mi.import_mbox([self.source()], self.path("moved"), "person")
        self.assertEqual(
            CorpusProfile.load(self.path("moved", "person.profile.json")).root,
            self.path("moved", "eml"),
        )
        self.assertEqual(mi.read_marker(self.path("moved"))["directory"], self.path("moved"))

    def test_interrupted_run_already_owns_its_name_and_can_resume(self):
        with mock.patch.object(mi, "_take", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                mi.import_mbox([self.source()], self.path("out"), "person")
        self.refused("already in use", into="other")
        self.assertEqual(mi.import_mbox([self.source()], self.path("out"), "person").written, 1)

    def test_second_import_into_the_same_directory_is_refused(self):
        with mi._locked(self.path("out")):
            self.refused("another import is running")

    def test_reports_repeats_and_ignored_members(self):
        src = self.path("e.zip")
        with zipfile.ZipFile(src, "w") as z:
            z.writestr("a.mbox", mbox(message(1), message(1)))
            z.writestr("b.mbox/mbox", "x")
        report = mi.import_mbox([src], self.path("out"), "person")
        self.assertEqual((report.written, report.duplicates, report.ignored_members), (1, 1, 1))

    def test_non_mbox_and_corrupt_zip_are_errors(self):
        for name, data in (("x.tgz", b"\x1f\x8b junk"), ("bad.zip", None)):
            if data is None:
                with zipfile.ZipFile(self.path(name), "w") as z:
                    z.writestr("a.mbox", "x" * 100)
                with open(self.path(name), "r+b") as fh:
                    fh.seek(50)
                    fh.write(b"yy")
            else:
                self.write(name, data)
            with self.assertRaises(ValueError):
                mi.import_mbox([self.path(name)], self.path(name + "-out"), name.split(".")[0])

    def test_cli_prints_counts_only(self):
        from src import cli

        src = self.write("a.mbox", mbox(message(1)))
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            self.assertEqual(
                cli.main(["import", src, "--into", self.path("out"), "--collection", "person"]), 0
            )
        self.assertIn("1 new", out.getvalue())
        self.assertIn("mailrag index --profile", out.getvalue())
        self.assertNotIn("synthetic", out.getvalue())


if __name__ == "__main__":
    unittest.main()
