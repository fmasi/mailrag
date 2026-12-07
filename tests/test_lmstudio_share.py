"""Tests for the shared-LM-Studio claim gate. No network: the model list is faked."""

import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from src.llm import lmstudio_share as S

NOW = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)
LOCAL = "http://localhost:1234/v1"


class _Resp:
    def __init__(self, data, status=200):
        self._data, self.status_code = data, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return {"data": self._data}


def _models(*rows):
    """A fake ``get`` returning LM Studio /api/v0/models rows, recording the URL."""
    calls = []

    def get(url, **_kw):
        calls.append(url)
        return _Resp([{"id": i, "type": t, "state": st} for i, t, st in rows])

    get.calls = calls
    return get


class _Tmp(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.claim = Path(self.d) / "claim"

    def check(self, model="gemma", get=None):
        return S.check_and_claim(
            model,
            claim_path=self.claim,
            base_url=LOCAL,
            api_key="k",
            now=NOW,
            get=get or _models(),
        )

    def write(self, text):
        self.claim.write_text(text, encoding="utf-8")


class TestParseClaim(unittest.TestCase):
    def test_the_documented_format(self):
        c = S.parse_claim("if-ai-ops gemma-4-26b-a4b-it-mlx 2026-12-06T21:00Z\n")
        self.assertEqual((c.project, c.model), ("if-ai-ops", "gemma-4-26b-a4b-it-mlx"))
        self.assertEqual(c.until, datetime(2026, 12, 6, 21, 0, tzinfo=timezone.utc))

    def test_a_naive_time_is_read_as_utc(self):
        c = S.parse_claim("p m 2026-12-06T21:00")
        self.assertEqual(c.until.tzinfo, timezone.utc)

    def test_malformed_claims_are_void(self):
        for text in ("", "p m", "p m t extra", "p m not-a-time"):
            with self.subTest(text=text):
                self.assertIsNone(S.parse_claim(text))

    def test_round_trip(self):
        c = S.Claim("mailrag", "gemma", datetime(2026, 12, 7, 12, 15, tzinfo=timezone.utc))
        self.assertEqual(S.parse_claim(S.format_claim(c)), c)


class TestReadClaim(_Tmp):
    def test_missing_file_is_no_claim(self):
        self.assertIsNone(S.read_claim(self.claim, NOW))

    def test_an_expired_claim_is_void(self):
        self.write("parley qwen 2026-12-07T11:59Z")
        self.assertIsNone(S.read_claim(self.claim, NOW))

    def test_a_live_claim_is_returned(self):
        self.write("parley qwen 2026-12-07T12:30Z")
        self.assertEqual(S.read_claim(self.claim, NOW).project, "parley")


class TestCheckAndClaim(_Tmp):
    def test_another_projects_live_claim_on_another_model_defers(self):
        self.write("parley qwen 2026-12-07T12:30Z")
        get = _models()
        reason = self.check(get=get)
        self.assertIn("parley", reason)
        self.assertEqual(get.calls, [], "a claim alone is enough; no need to ask LM Studio")
        self.assertIn("parley", self.claim.read_text(), "never overwrite someone else's claim")

    def test_another_large_model_loaded_defers(self):
        reason = self.check(get=_models(("qwen", "llm", "loaded"), ("gemma", "vlm", "not-loaded")))
        self.assertIn("qwen", reason)
        self.assertFalse(self.claim.exists())

    def test_an_embedding_model_is_exempt(self):
        get = _models(("nomic", "embeddings", "loaded"))
        self.assertIsNone(self.check(get=get))

    def test_our_model_already_loaded_is_shared(self):
        self.assertIsNone(self.check(get=_models(("gemma", "vlm", "loaded"))))

    def test_a_clear_server_is_claimed_for_fifteen_minutes(self):
        self.assertIsNone(self.check())
        c = S.parse_claim(self.claim.read_text())
        self.assertEqual((c.project, c.model), ("mailrag", "gemma"))
        self.assertEqual(c.until, NOW + timedelta(minutes=15))

    def test_an_expired_foreign_claim_is_replaced(self):
        self.write("parley qwen 2026-12-07T11:00Z")
        self.assertIsNone(self.check())
        self.assertTrue(self.claim.read_text().startswith("mailrag gemma "))

    def test_our_own_claim_is_extended(self):
        self.write("mailrag gemma 2026-12-07T12:05Z")
        self.assertIsNone(self.check())
        self.assertEqual(S.parse_claim(self.claim.read_text()).until, NOW + timedelta(minutes=15))

    def test_a_foreign_claim_on_the_same_model_is_shared_and_kept(self):
        self.write("if-ai-ops gemma 2026-12-07T12:30Z")
        self.assertIsNone(self.check())
        self.assertTrue(self.claim.read_text().startswith("if-ai-ops gemma "))

    def test_an_unreachable_server_goes_ahead_without_claiming(self):
        def down(url, **_kw):
            raise ConnectionError("refused")

        self.assertIsNone(self.check(get=down))
        self.assertFalse(self.claim.exists())

    def test_an_http_error_counts_as_unreachable(self):
        self.assertIsNone(self.check(get=lambda url, **_kw: _Resp([], status=401)))
        self.assertFalse(self.claim.exists(), "unreachable: go ahead, but claim nothing")

    def test_an_unexpected_body_never_raises(self):
        # Rows that aren't objects: treated as "could not ask", nothing claimed.
        self.assertIsNone(self.check(get=lambda url, **_kw: _Resp(["not-a-dict"])))
        self.assertFalse(self.claim.exists())
        # "data": null reads as nothing loaded, so the server is free to claim.
        self.assertIsNone(self.check(get=lambda url, **_kw: _Resp(None)))
        self.assertTrue(self.claim.exists())

    def test_our_own_claim_on_another_model_blocks_too(self):
        # An interactive mailrag session may claim a different model.
        self.write("mailrag qwen 2026-12-07T12:30Z")
        self.assertIn("another model", self.check())
        self.assertTrue(self.claim.read_text().startswith("mailrag qwen "))

    def test_a_claim_written_while_listing_models_is_respected(self):
        def get(url, **_kw):
            self.write("parley qwen 2026-12-07T12:30Z")
            return _Resp([])

        self.assertIn("parley", self.check(get=get))
        self.assertTrue(self.claim.read_text().startswith("parley qwen "))

    def test_a_same_model_claim_written_while_listing_is_kept(self):
        def get(url, **_kw):
            self.write("if-ai-ops gemma 2026-12-07T12:30Z")
            return _Resp([])

        self.assertIsNone(self.check(get=get))
        self.assertTrue(self.claim.read_text().startswith("if-ai-ops gemma "))

    def test_the_model_list_comes_from_the_rest_api_root(self):
        get = _models()
        self.check(get=get)
        self.assertEqual(get.calls, ["http://localhost:1234/api/v0/models"])

    def test_an_unwritable_claim_file_does_not_block_the_judge(self):
        with mock.patch.object(S, "write_claim", side_effect=PermissionError("ro")):
            self.assertIsNone(self.check())


class TestReleaseClaim(_Tmp):
    def test_our_claim_is_deleted(self):
        self.write("mailrag gemma 2026-12-07T12:10Z")
        S.release_claim(self.claim, "gemma", now=NOW)
        self.assertFalse(self.claim.exists())

    def test_anything_else_is_left(self):
        for text in (
            "parley gemma 2026-12-07T12:10Z",
            "mailrag qwen 2026-12-07T12:10Z",
            "parley qwen 2026-12-07T12:10Z",
        ):
            with self.subTest(text=text):
                self.write(text)
                S.release_claim(self.claim, "gemma", now=NOW)
                self.assertEqual(self.claim.read_text(), text)

    def test_no_claim_file_is_fine(self):
        S.release_claim(self.claim, "gemma", now=NOW)
        self.assertFalse(self.claim.exists())


class TestWriteClaimIsAtomic(_Tmp):
    def test_no_temp_file_is_left_behind(self):
        S.write_claim(self.claim, S.Claim("mailrag", "gemma", NOW))
        self.assertEqual(os.listdir(self.d), ["claim"])

    def test_a_failed_write_leaves_the_old_claim_and_no_temp(self):
        self.write("parley qwen 2026-12-07T12:30Z")
        with mock.patch.object(S.os, "replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                S.write_claim(self.claim, S.Claim("mailrag", "gemma", NOW))
        self.assertEqual(os.listdir(self.d), ["claim"])
        self.assertIn("parley", self.claim.read_text())


class TestGateIsOptIn(_Tmp):
    def test_without_a_claim_file_it_never_asks(self):
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(S, "check_and_claim", side_effect=AssertionError("must not run")),
        ):
            self.assertIsNone(S.gate("gemma"))

    def test_a_hosted_endpoint_is_never_gated(self):
        env = {
            "RAG_LLM_CLAIM_FILE": str(self.claim),
            "RAG_LLM_API_BASE": "https://api.deepinfra.com/v1/openai",
        }
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(S, "check_and_claim", side_effect=AssertionError("must not run")),
        ):
            self.assertIsNone(S.gate("gemma"))

    def test_local_endpoint_with_claim_file_is_gated(self):
        env = {"RAG_LLM_CLAIM_FILE": str(self.claim), "RAG_LLM_API_BASE": LOCAL}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(S, "check_and_claim", return_value="busy") as chk,
        ):
            self.assertEqual(S.gate("gemma"), "busy")
        self.assertEqual(chk.call_args.kwargs["claim_path"], self.claim)


class TestHooksNeverRaise(_Tmp):
    """Coordination must never be why a sync run fails."""

    def _env(self):
        return mock.patch.dict(
            os.environ,
            {"RAG_LLM_CLAIM_FILE": str(self.claim), "RAG_LLM_API_BASE": LOCAL},
            clear=True,
        )

    def test_an_unresolvable_api_key_goes_ahead(self):
        with (
            self._env(),
            mock.patch(
                "src.llm.client._resolve_api_key", side_effect=RuntimeError("keychain locked")
            ),
        ):
            self.assertIsNone(S.gate("gemma"))

    def test_refresh_and_release_swallow_errors(self):
        with (
            self._env(),
            mock.patch.object(S, "_stamp", side_effect=OSError("ro")),
            mock.patch.object(S, "release_claim", side_effect=OSError("ro")),
        ):
            S.refresh("gemma")
            S.release("gemma")

    def test_refresh_stamps_ours_and_release_removes_it(self):
        with self._env():
            S.refresh("gemma")
            self.assertTrue(self.claim.read_text().startswith("mailrag gemma "))
            S.release("gemma")
        self.assertFalse(self.claim.exists())

    def test_refresh_never_takes_a_foreign_live_claim(self):
        until = (datetime.now(timezone.utc) + timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%MZ")
        self.write(f"parley gemma {until}")
        with self._env():
            S.refresh("gemma")
            S.release("gemma")
        self.assertTrue(self.claim.read_text().startswith("parley gemma "))

    def test_without_opt_in_the_hooks_touch_nothing(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            S.refresh("gemma")
            S.release("gemma")
        self.assertFalse(self.claim.exists())


if __name__ == "__main__":
    unittest.main()
