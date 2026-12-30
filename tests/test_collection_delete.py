import fcntl
import io
import json
import os
import shlex
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from src import cli
from src import collection_delete as cd
from src.attachments.store import AttachmentStore
from src.profile import CorpusProfile

MAIL = "a_example.test-0123456789ab.eml"


class FakeQdrant:
    def __init__(self, *names):
        self.names = set(names)
        self.fail_delete = False

    def get_collections(self):
        return SimpleNamespace(collections=[SimpleNamespace(name=n) for n in sorted(self.names)])

    def collection_exists(self, name):
        return name in self.names

    def delete_collection(self, name):
        if self.fail_delete:
            raise TimeoutError
        self.names.discard(name)
        return True


class DeleteCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = os.path.realpath(tmp.name)
        env = {
            "HOME": self.path("userhome"),  # ~/.mailrag/accounts.yaml has no override
            "MAILRAG_HOME": self.path("home"),
            "MAILRAG_PROFILE_DIR": self.path("profiles"),
            "RAG_ATTACH_STORE": self.path("stores"),
        }
        self.start(mock.patch.dict(os.environ, env))
        for folder in ("userhome", "home", "profiles", "stores"):
            os.makedirs(self.path(folder))
        self.qdrant = FakeQdrant("person", "work")
        self.client = self.start(mock.patch.object(cd, "_client", return_value=self.qdrant))

    def start(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def path(self, *parts):
        return os.path.join(self.tmp, *parts)

    def write(self, name, text="x"):
        path = self.path(name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return path

    def dump(self, name, data):
        return self.write(name, json.dumps(data))

    def exists(self, *parts):
        return os.path.lexists(self.path(*parts))

    def profile(self, name, collection, **kw):
        os.makedirs(os.path.dirname(self.path(name)), exist_ok=True)
        CorpusProfile(collection=collection, **kw).save(self.path(name))
        return self.path(name)

    def store(self, collection):
        AttachmentStore(self.path("stores", collection)).close()
        self.write(f"stores/{collection}/blobs/ab/abcd")

    def imported(self, name="person", folder="out"):
        """What `mailrag import` followed by `index` and `scan` leaves behind."""
        real = self.path(folder)
        self.write(f"{folder}/eml/2026/01/{MAIL}")
        self.write(f"{folder}/eml/undated/{MAIL}")
        prof = self.profile(
            f"{folder}/{name}.profile.json",
            name,
            root=os.path.join(real, "eml"),
            pass2_cache=os.path.join(real, f"{name}.pass.db"),
        )
        self.write(f"{folder}/{name}.pass.db")
        self.write(f"{folder}/{name}.pass.db-wal")
        self.write(f"{folder}/{name}.profile.scan.json", "{}")
        self.write(f"{folder}/.import.lock", "")
        self.dump(f"{folder}/.mailrag-import.json", {"collection": name, "directory": real})
        self.dump(f"home/{name}.json", {"collection": name, "profile_path": prof})
        self.store(name)

    def accounts(self, **kw):
        entry = {"id": "acct", "collection": "work", **kw}
        self.dump("userhome/.mailrag/accounts.yaml", {"accounts": [entry]})

    def run_cli(self, *args):
        with mock.patch.object(cli, "load_dotenv"):  # never the developer's .env
            with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
                with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
                    code = cli.main(["collection", "delete", *args])
        return code, out.getvalue() + err.getvalue()

    def snapshot(self):
        return sorted(
            os.path.join(base, n) for base, dirs, files in os.walk(self.tmp) for n in dirs + files
        )

    def refused(self, pattern, name="person", args=()):
        before, names = self.snapshot(), set(self.qdrant.names)
        code, text = self.run_cli(name, "--yes", *args)
        self.assertEqual(code, 1)
        self.assertRegex(text, pattern)
        self.assertEqual((self.snapshot(), self.qdrant.names), (before, names))


class DeleteTest(DeleteCase):
    def test_dry_run_lists_and_touches_nothing(self):
        self.imported()
        before = self.snapshot()
        code, text = self.run_cli("person")
        self.assertEqual(code, 0)
        self.assertEqual(self.snapshot(), before)
        self.assertIn("person", self.qdrant.names)
        self.assertIn("would remove:", text)
        self.assertIn("2 message(s)", text)
        self.assertIn("--yes", text)
        for never in ("original export", "usage log", "snapshots", "sync state", "Time Machine"):
            self.assertIn(never, text)
        for never in ("attachments build --store", "scan --json"):
            self.assertIn(never, text)

    def test_yes_removes_an_import_completely_and_nothing_of_the_neighbour(self):
        self.imported()
        self.imported("work", "other")
        code, text = self.run_cli("person", "--yes")
        self.assertEqual((code, self.qdrant.names), (0, {"work"}))
        self.assertIn("removing:", text)
        self.assertIn("done:", text)
        for gone in (("out",), ("home", "person.json"), ("stores", "person")):
            self.assertFalse(self.exists(*gone), gone)
        for stays in (
            ("other", "eml", "2026", "01", MAIL),
            ("other", "work.pass.db"),
            ("other", "work.profile.json"),
            ("home", "work.json"),
            ("stores", "work", "blobs", "ab", "abcd"),
        ):
            self.assertTrue(self.exists(*stays), stays)

    def test_onboarded_collection_keeps_its_raw_mail(self):
        raw = self.write("mail/1.eml")
        self.dump("home/person.json", {"collection": "person", "source": self.path("mail")})
        self.write("home/person.pass.db")
        code, text = self.run_cli("person", "--yes")
        self.assertEqual(code, 0)
        self.assertIn("raw mail in", text)
        self.assertTrue(os.path.exists(raw))
        self.assertEqual(os.listdir(self.path("home")), [])

    def test_profile_found_by_directory_and_sync_style_manifest(self):
        self.qdrant.names = {"person"}
        self.profile("profiles/p.profile.json", "person", pass2_cache=self.write("c.db"))
        # One file as both profile and manifest, the way docs/SYNC.md sets it up.
        both = self.profile("home/person.json", "person")
        data = json.load(open(both))
        self.dump("home/person.json", {**data, "profile_path": both})
        self.assertEqual(self.run_cli("person", "--yes")[0], 0)
        for gone in (("profiles", "p.profile.json"), ("c.db",), ("home", "person.json")):
            self.assertFalse(self.exists(*gone), gone)

    def test_unknown_collection(self):
        code, text = self.run_cli("nobody", "--yes")
        self.assertEqual(code, 1)
        self.assertIn("nothing here belongs", text)

    def test_url_comes_from_flag_then_profile(self):
        self.profile("profiles/p.profile.json", "person", qdrant_url="http://q.test:1")
        self.run_cli("person")
        self.client.assert_called_with("http://q.test:1")
        self.run_cli("person", "--qdrant-url", "http://q.test:2")
        self.client.assert_called_with("http://q.test:2")
        self.profile("profiles/q.profile.json", "person", qdrant_url="http://q.test:3")
        self.refused("different Qdrant servers")

    def test_missing_from_qdrant_is_said(self):
        self.imported()
        self.qdrant.names.discard("person")
        self.assertIn("no Qdrant collection 'person'", self.run_cli("person")[1])


class RefusalTest(DeleteCase):
    def test_unsafe_names(self):
        for name in ("../x", "a b", "", ".hidden", "x/y"):
            self.refused("may only use letters", name=name)

    def test_qdrant_unreachable(self):
        self.imported()
        self.client.side_effect = ConnectionError
        self.refused("not reachable")

    def test_qdrant_delete_unconfirmed(self):
        self.imported()
        self.qdrant.fail_delete = True
        self.refused("did not confirm")
        self.qdrant.fail_delete = False
        with mock.patch.object(self.qdrant, "delete_collection", return_value=False):
            self.refused("still has")

    def test_sync_account_feeds_it(self):
        """The account may be the only pointer to these paths, so they are printed."""
        prof = self.profile("elsewhere/p.json", "person")
        self.accounts(collection="person", profile=prof, spool_root=self.path("spool"))
        self.refused("still feeds")
        text = self.run_cli("person")[1]
        for needed in ("acct", prof, self.path("spool"), "--profile PATH"):
            self.assertIn(needed, text)
        self.accounts()
        self.assertEqual(self.run_cli("person", "--yes", "--profile", prof)[0], 0)
        self.assertFalse(os.path.exists(prof))

    def test_sync_account_without_a_profile(self):
        self.accounts(collection="person")
        self.assertNotIn("--profile PATH", self.run_cli("person")[1])

    def test_given_profile_must_exist_and_name_the_collection(self):
        self.imported()
        self.profile("elsewhere/w.json", "work")
        self.write("elsewhere/none.json", "{}")
        for name, why in (("w", "does not name"), ("none", "does not name"), ("x", "no such")):
            self.refused(why, args=("--profile", self.path("elsewhere", f"{name}.json")))

    def test_not_in_qdrant_needs_an_explicit_url(self):
        self.imported()
        self.qdrant.names.discard("person")
        self.refused("has no collection 'person'")
        code, _ = self.run_cli("person", "--yes", "--qdrant-url", "http://q.test:1")
        self.assertEqual(code, 0)
        self.assertFalse(self.exists("out"))

    def test_broken_accounts_file_does_not_leak(self):
        self.write("userhome/.mailrag/accounts.yaml", "accounts: [login: secret-value\n")
        self.refused("cannot read the sync accounts")
        self.assertNotIn("secret-value", self.run_cli("person")[1])

    def test_case_only_and_punctuation_collisions(self):
        self.qdrant.names.add("Person")
        self.refused("shares files")
        self.qdrant.names = {"a b", "a-b"}
        self.refused("shares files", name="a-b")
        self.qdrant.names = {"person"}
        self.profile("profiles/p.profile.json", "PERSON")
        self.refused("shares files")

    def test_unknown_use_by_another_collection(self):
        self.imported()
        self.dump("home/work.json", {"collection": "work", "profile_path": self.path("gone.json")})
        self.refused("profile of collection 'work' is missing")
        self.write("home/work.json", "{broken")
        self.refused("cannot read")

    def test_import_running(self):
        self.imported()
        with open(self.path("out", ".import.lock")) as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            self.refused("an import is running")


class SharedTest(DeleteCase):
    def test_cache_stays_when_a_collection_has_no_records(self):
        """Its profile was never registered, so it may use the same cache."""
        self.profile("profiles/p.profile.json", "person", pass2_cache=self.write("shared.db"))
        self.write("shared.db-wal")
        self.write("home/person.pass.db")
        # A scan report names a collection but says nothing about its files.
        self.dump("home/w.scan.json", {"collection": "work"})
        text = self.run_cli("person", "--yes")[1]
        self.assertIn("'work' has no profile or manifest", text)
        self.assertTrue(self.exists("shared.db") and self.exists("shared.db-wal"))
        self.assertFalse(self.exists("home", "person.pass.db"))

    def test_hand_placed_cache_goes_when_every_collection_has_records(self):
        self.profile("profiles/p.profile.json", "person", pass2_cache=self.write("own.db"))
        self.dump("home/work.json", {"collection": "work"})
        self.run_cli("person", "--yes")
        self.assertFalse(self.exists("own.db"))

    def test_shared_pass_cache_stays(self):
        cache = self.write("shared.db")
        self.write("shared.db-wal")
        self.profile("profiles/p.profile.json", "person", pass2_cache=cache)
        self.profile("profiles/w.profile.json", "work", pass2_cache=cache)
        code, text = self.run_cli("person", "--yes")
        self.assertEqual(code, 0)
        self.assertIn("another collection uses it", text)
        self.assertTrue(self.exists("shared.db") and self.exists("shared.db-wal"))
        self.assertFalse(self.exists("profiles", "p.profile.json"))
        self.assertTrue(self.exists("profiles", "w.profile.json"))

    def test_relative_cache_of_another_protects_by_name(self):
        self.profile("profiles/p.profile.json", "person", pass2_cache=self.write("shared.db"))
        self.profile("profiles/w.profile.json", "work", pass2_cache="shared.db")
        self.run_cli("person", "--yes")
        self.assertTrue(self.exists("shared.db"))

    def test_another_collections_default_cache_and_manifest_stay(self):
        cache = self.write("home/work.pass.db")
        self.dump("home/work.json", {"collection": "work"})
        self.profile("profiles/p.profile.json", "person", pass2_cache=cache)
        self.run_cli("person", "--yes")
        self.assertTrue(self.exists("home", "work.pass.db") and self.exists("home", "work.json"))

    def test_profile_used_by_an_account_or_manifest_of_another_stays(self):
        self.imported()
        prof = self.path("out", "person.profile.json")
        for use in ("account", "manifest"):
            with self.subTest(use):
                if use == "account":
                    self.accounts(profile=prof)
                else:
                    os.unlink(self.path("userhome", ".mailrag", "accounts.yaml"))
                    self.dump("home/work.json", {"collection": "work", "profile_path": prof})
                text = self.run_cli("person")[1]
                self.assertIn("another collection uses this profile", text)
                plan = cd.plan_delete("person")
                self.assertEqual((plan.imports, plan.files, plan.profiles), ([], [], []))

    def test_imported_mail_another_corpus_reads_stays(self):
        self.imported()
        self.accounts(spool_root=self.path("out", "eml", "incoming"))
        self.assertIn("reads mail in or around", self.run_cli("person", "--yes")[1])
        self.assertTrue(self.exists("out", "eml", "2026", "01", MAIL))
        self.imported()
        self.qdrant.names.add("person")
        self.accounts()
        self.profile("profiles/w.profile.json", "work", root=self.tmp)
        self.run_cli("person", "--yes")
        self.assertTrue(self.exists("out", "eml", "2026", "01", MAIL))


class RawMailTest(DeleteCase):
    def test_marker_must_name_collection_and_place(self):
        for marker in (
            {"collection": "work", "directory": self.path("out")},
            {"collection": "person", "directory": self.path("elsewhere")},
            {"collection": "person"},
            ["person"],
        ):
            with self.subTest(marker):
                self.imported()
                self.dump("out/.mailrag-import.json", marker)
                self.qdrant.names.add("person")
                self.assertEqual(self.run_cli("person", "--yes")[0], 0)
                self.assertTrue(self.exists("out", "eml", "2026", "01", MAIL))
                self.assertTrue(self.exists("out", ".mailrag-import.json"))

    def test_no_marker_or_symlinked_marker(self):
        self.imported()
        os.rename(self.path("out", ".mailrag-import.json"), self.path("marker"))
        self.assertEqual(cd.plan_delete("person").imports, [])
        os.symlink(self.path("marker"), self.path("out", ".mailrag-import.json"))
        self.assertEqual(cd.plan_delete("person").imports, [])

    def test_other_files_stay(self):
        self.imported()
        extras = ["out/notes.txt", "out/eml/2026/01/mine.eml", "out/eml/own/" + MAIL]
        for extra in extras:
            self.write(extra)
        text = self.run_cli("person", "--yes")[1]
        self.assertIn("2 file(s) the import did not create", text)
        for extra in extras:
            self.assertTrue(self.exists(extra), extra)
        self.assertFalse(self.exists("out", "eml", "2026", "01", MAIL))
        self.assertFalse(self.exists("out", ".mailrag-import.json"))

    def test_leftover_temp_file_goes(self):
        self.imported()
        self.write("out/eml/.tmp/tmpabc.eml")
        self.run_cli("person", "--yes")
        self.assertFalse(self.exists("out"))

    def test_symlinks_are_not_followed(self):
        outside = self.write(f"outside/01/{MAIL}")
        self.imported()
        os.symlink(self.path("outside"), self.path("out", "eml", "2025"))
        os.symlink(outside, self.path("out", "eml", "2026", "01", "b-0123456789ab.eml"))
        self.run_cli("person", "--yes")
        self.assertTrue(os.path.exists(outside))

        self.imported("work", "linked")
        os.rename(self.path("linked", "eml"), self.path("moved"))
        os.symlink(self.path("moved"), self.path("linked", "eml"))
        self.run_cli("work", "--yes")
        self.assertTrue(self.exists("moved", "2026", "01", MAIL))

    def test_symlinked_store_cache_and_profile_stay(self):
        self.qdrant.names = {"person"}
        real = self.profile("real/p.json", "person", pass2_cache=self.path("cache.db"))
        os.symlink(real, self.path("profiles", "p.profile.json"))
        os.symlink(self.write("real/cache.db"), self.path("cache.db"))
        AttachmentStore(self.path("real/store")).close()
        os.symlink(self.path("real/store"), self.path("stores", "person"))
        self.assertEqual(self.run_cli("person", "--yes")[0], 0)
        for stays in ("real/p.json", "real/cache.db", "real/store/index.db"):
            self.assertTrue(self.exists(stays), stays)


class StoreTest(DeleteCase):
    def test_folder_that_is_not_a_store_stays(self):
        self.write("stores/person/thesis.txt")
        self.assertIn("not an attachment store", self.run_cli("person", "--yes")[1])
        self.assertTrue(self.exists("stores", "person", "thesis.txt"))

    def test_foreign_file_in_a_store_stays_and_old_shared_store_is_listed(self):
        self.store("person")
        self.write("stores/person/thesis.txt")
        self.write("stores/index.db")
        self.assertIn("old store shared by all", self.run_cli("person", "--yes")[1])
        self.assertEqual(os.listdir(self.path("stores", "person")), ["thesis.txt"])


class RepeatTest(DeleteCase):
    def test_stopping_at_any_file_can_be_finished_by_a_second_run(self):
        """Fail at the 1st, 2nd, ... removal in turn; the printed command must finish."""
        url = "http://q.test:9"
        real = cd._unlink
        failures = 0
        for stop_at in range(1, 100):
            self.imported()
            prof = self.path("out", "person.profile.json")
            self.dump("out/person.profile.json", {**json.load(open(prof)), "qdrant_url": url})
            extra = self.profile("else where/p.json", "person", qdrant_url=url)
            self.qdrant.names.add("person")
            calls = 0

            def flaky(path):
                nonlocal calls
                if os.path.lexists(path):
                    calls += 1
                    if calls == stop_at:
                        raise PermissionError(13, "denied", path)
                real(path)

            with mock.patch.object(cd, "_unlink", flaky):
                code, text = self.run_cli("person", "--yes", "--profile", extra)
            if code == 0:
                break
            failures += 1
            self.assertTrue(self.exists("home", "person.json"))
            command = shlex.split(text.split("finish with: ")[1])
            self.assertEqual(command[:4], ["mailrag", "collection", "delete", "person"])
            self.assertEqual("--profile" in command, os.path.exists(extra))
            self.assertEqual(self.run_cli(*command[3:])[0], 0)
            self.client.assert_called_with(url)
            mail = [p for p in self.snapshot() if p.endswith((".eml", ".db", ".json"))]
            self.assertEqual(mail, [], f"stopped at removal {stop_at}")
        self.assertGreaterEqual(failures, 7)

    def test_plan_is_printed_before_anything_goes(self):
        self.imported()
        with mock.patch.object(cd, "execute", side_effect=KeyboardInterrupt):
            with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
                with mock.patch.object(cli, "load_dotenv"), self.assertRaises(KeyboardInterrupt):
                    cli.main(["collection", "delete", "person", "--yes"])
        self.assertIn("removing:", out.getvalue())
        self.assertIn("2 message(s)", out.getvalue())
        self.assertNotIn("done:", out.getvalue())

    def test_qdrant_goes_first(self):
        self.imported()

        def check(_store):
            self.assertNotIn("person", self.qdrant.names)
            raise OSError(5, "io")

        with mock.patch.object(cd, "_remove_store", check):
            self.assertEqual(self.run_cli("person", "--yes")[0], 1)
        self.assertTrue(self.exists("out", "eml", "2026", "01", MAIL))


if __name__ == "__main__":
    unittest.main()
