"""Tests for src/ingest/numeric.py — exact-figure normalisation (issue #82)."""

import datetime as dt
import time
import unittest

from llama_index.core.schema import MetadataMode

from src.data.models import NormalizedEmail
from src.ingest.numeric import augment_numeric, normalized_numeric_tokens


class TestNormalizedNumericTokens(unittest.TestCase):
    def test_currency_with_commas(self):
        self.assertIn("210000000", normalized_numeric_tokens("Team Target FY2025 $210,000,000"))

    def test_magnitude_suffix_glued(self):
        self.assertIn("210000000", normalized_numeric_tokens("we booked 210M this quarter"))

    def test_magnitude_word_spaced(self):
        self.assertIn("210000000", normalized_numeric_tokens("about 210 million in bookings"))

    def test_finance_mm_shorthand(self):
        # "MM" is finance shorthand for million.
        self.assertIn("5000000", normalized_numeric_tokens("EBITDA of $5MM"))

    def test_billion_and_thousand(self):
        toks = normalized_numeric_tokens("1.5B pipeline, 12k seats")
        self.assertIn("1500000000", toks)
        self.assertIn("12000", toks)

    def test_bare_small_integer_is_ignored(self):
        # No comma, no decimal, no suffix -> not normalised (avoid vocab flooding).
        self.assertEqual(normalized_numeric_tokens("we have 42 people"), [])

    def test_plain_grouped_number_normalised(self):
        # A comma-grouped number normalises to its comma-free canonical form.
        self.assertEqual(normalized_numeric_tokens("cost 1,234,567"), ["1234567"])

    def test_already_canonical_is_skipped(self):
        # A bare, marker-free integer produces nothing (no-op).
        self.assertEqual(normalized_numeric_tokens("210000000"), [])

    def test_non_magnitude_word_after_number(self):
        # "210 people" -> "people" is not a magnitude; the number has no marker.
        self.assertEqual(normalized_numeric_tokens("210 people"), [])

    def test_decimal_currency(self):
        self.assertIn("1250", normalized_numeric_tokens("$1,250.00 due"))

    def test_dedup_preserves_order(self):
        toks = normalized_numeric_tokens("$210,000,000 and again 210M and 5k")
        self.assertEqual(toks, ["210000000", "5000"])

    def test_version_string_not_treated_as_number(self):
        # "v1.2" style: preceded by a dot guard avoids mangling; 1.2 has a decimal
        # but no magnitude -> fractional non-integer -> dropped.
        self.assertEqual(normalized_numeric_tokens("version 1.2 release"), [])


class TestDatesAndTimesAreNotAmounts(unittest.TestCase):
    """The ``T`` of ``2026-12-15T09:30`` is a separator, not "trillion"."""

    def assert_no_tokens(self, cases):
        for text in cases:
            with self.subTest(text=text):
                self.assertEqual(normalized_numeric_tokens(text), [])
                self.assertEqual(augment_numeric(text), text)

    def test_iso_timestamps(self):
        self.assert_no_tokens(
            [
                "2026-12-15T09:30",
                "2026-12-15T09:30:00+00:00",
                "2026-12-15T09:30:00.000Z",
                "date: 2026-12-05T09:30:00-08:00",
                "2026-12-15T09",
                "2026-12-15T",
                "scan_2026-12-15T0930.pdf",
                "2026-W51-2T09:30",
                "2026-349T09:30",
            ]
        )

    def test_compact_calendar_timestamps(self):
        self.assert_no_tokens(["DTSTART:20261215T093000Z", "20261215T0930", "20261215 B. Smith"])

    def test_clock_times(self):
        self.assert_no_tokens(
            [
                "2026-12-15 09:30:15,123 INFO started",
                "2026-12-15 09:30:15.000 INFO started",
                "12:30:15.000",
                "at 9:30 B. Smith wrote",
                "09:30T",
                "09:30:00 +0000 M. Smith",
                "9.00 am",
                "15.00 Uhr",
                "the call ran 1h 30m",
                "2 h 15 mn",
            ]
        )

    def test_a_date_followed_by_a_letter(self):
        self.assert_no_tokens(
            [
                "12/15/2026 B. Smith",
                "15.12.2026\nM. Smith",
                "15-12-2026 T",
                "12/15/26 T",
                "2026/12/15 M",
                "2026-12 T",
                "M 12/14 T 12/15 W",
                "Dec 15 T",
                "December 15th, 2026 M",
                "Tue, 15 Dec 2026 T",
                "Sept. 2026 B. Smith",
            ]
        )

    def test_a_suffix_glued_to_a_digit_is_not_a_magnitude(self):
        # The guard that catches timestamp shapes no date pattern lists.
        self.assert_no_tokens(["15T09", "part 12B7", "15mm3"])

    def test_dated_email_embeds_without_a_numeric_token(self):
        # The real path: to_document() puts date.isoformat() in every body chunk.
        email = NormalizedEmail(
            sender="a@example.com",
            subject="Lunch",
            date=dt.datetime(2026, 12, 15, 9, 30, tzinfo=dt.timezone.utc),
            body="See you there.",
            source="email",
            source_id="1",
        )
        text = email.to_document().get_content(metadata_mode=MetadataMode.EMBED)
        self.assertIn("2026-12-15T09:30", text)
        self.assertEqual(augment_numeric(text), text)


class TestAmountsStillWork(unittest.TestCase):
    def test_amounts(self):
        cases = {
            "15T": ["15000000000000"],
            "$15T debt": ["15000000000000"],
            "$3.5bn": ["3500000000"],
            "10k": ["10000"],
            "10k, 5M.": ["10000", "5000000"],
            "210 M EUR": ["210000000"],
            "210\nmillion": ["210000000"],
            "€5M/year": ["5000000"],
            "$3-5M": ["5000000"],
            "$10/15M": ["15000000"],
            "$10/15 M": ["15000000"],
            "tiers of 10/20/30M": ["30000000"],
            "Q3:50M": ["50000000"],
            "scale 1:50,000": ["50000"],
            "2025: 1,234,567": ["1234567"],
            "2,026k": ["2026000"],
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(normalized_numeric_tokens(text), expected)

    def test_amounts_next_to_dates(self):
        cases = {
            "2026-12-15T09:30 paid 15T": ["15000000000000"],
            "on 12/15/2026 $3.5bn": ["3500000000"],
            "Dec 15, 2026: 10k seats": ["10000"],
            "at 09:30 5M shares": ["5000000"],
            "in December 15 million units": ["15000000"],
            "in December 15,000 units": ["15000"],
            "Dec 5M revenue": ["5000000"],
            "May 1.5M": ["1500000"],
            "December 2026 1,250.00": ["1250"],
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(normalized_numeric_tokens(text), expected)

    def test_hostile_input_stays_linear(self):
        # Mail is attacker-controlled: no pattern may backtrack its way to a hang.
        start = time.monotonic()
        for unit in ("1", "1 ", "12/", "12:", "Dec 1 ", "2026-", "1h", "1" + " " * 50):
            normalized_numeric_tokens(unit * 20_000)
        normalized_numeric_tokens("Dec 15" + " " * 200_000 + "x")
        self.assertLess(time.monotonic() - start, 10)


class TestAugmentNumeric(unittest.TestCase):
    def test_appends_canonical_token(self):
        out = augment_numeric("Team Target FY2025 $210,000,000")
        self.assertTrue(out.startswith("Team Target FY2025 $210,000,000"))
        self.assertIn("210000000", out)

    def test_no_number_unchanged(self):
        self.assertEqual(augment_numeric("hello world"), "hello world")

    def test_empty_string(self):
        self.assertEqual(augment_numeric(""), "")

    def test_surface_form_preserved(self):
        # The original surface form must survive so ordinary lexical matches work.
        out = augment_numeric("we booked 210M")
        self.assertIn("210M", out)
        self.assertIn("210000000", out)


if __name__ == "__main__":
    unittest.main()
