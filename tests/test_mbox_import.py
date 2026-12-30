import io
import os
import tempfile
import unittest
import zipfile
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
        with self.assertRaisesRegex(ValueError, "another profile"):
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
        with self.assertRaisesRegex(ValueError, "no .mbox"):
            mi.import_mbox([empty], self.path("out"), "person")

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
