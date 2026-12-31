"""Normalise exact numeric surface forms so the sparse/dense legs can match them.

Motivation (issue #82). bge-m3's learned-sparse tokeniser carries almost no signal
for bare numbers, and the many *surface forms* of one figure never collide:
``$210,000,000``, ``210,000,000``, ``210M`` and ``210 million`` all tokenise
differently, so a query for one form does not retrieve a document that spells the
figure another way.

The tractable fix applied here is **surface-form normalisation**: for any currency
amount or magnitude-suffixed number in a piece of text we append a canonical
integer token (``210000000``) to the text *before* it is embedded. Because the same
augmentation runs at index time (on the chunk) and query time (on the query
string), the canonical token lands in the same token-id vocabulary on both sides
and gives the sparse leg a near-exact hit, while the original surface form is left
untouched so ordinary lexical matches still work.

Dates and times are not amounts. They are blanked out before the scan, because a
timestamp reads exactly like a figure: every body chunk carries its email's ISO date,
and the ``15T`` of ``2026-12-15T09:30`` used to be taken for 15 trillion. Changing
what this module emits changes the vectors, so bump ``PREPROCESS_VERSION``
(``src/indexing/policy.py``) with it.

What this does NOT do (documented on #82): it does not teach the tokeniser that
``200M`` is *close to* ``210M`` — only exact-figure recall is improved. Fuzzy /
range numeric matching and a raw-corpus ``grep_email`` escape hatch remain open on
#82.
"""

from __future__ import annotations

import re
from typing import List

# A number with optional thousands separators and an optional decimal part,
# optionally followed by a magnitude word/suffix. Currency symbols are matched
# separately so a bare "210M" is normalised too.
_MAGNITUDES = {
    "k": 1_000,
    "thousand": 1_000,
    "m": 1_000_000,
    "mm": 1_000_000,  # finance shorthand for "million"
    "mn": 1_000_000,
    "million": 1_000_000,
    "b": 1_000_000_000,
    "bn": 1_000_000_000,
    "billion": 1_000_000_000,
    "t": 1_000_000_000_000,
    "tn": 1_000_000_000_000,
    "trillion": 1_000_000_000_000,
}

# Group 1: the numeric core (digits, optional thousands commas, optional decimal).
# Group 2: an optional magnitude suffix (letters) — a space between the number and
# a word suffix ("210 million") is allowed; a glued suffix ("210M") is also allowed.
_NUMBER_RE = re.compile(
    r"(?<![\w.])"  # not preceded by a word char or a dot (avoid version strings)
    r"(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?"  # 1,234,567 or 1234567, optional .dd
    r"(?:\s*([A-Za-z]{1,8}))?",  # optional magnitude suffix / word
)

_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
    r"|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b\.?"
)
_YEAR = r"(?:19|20)\d{2}"
# The number ends here: "1:50,000" and "December 15,000" are not a time and a date.
_END = r"(?!\d|[.,]\d)"
# For shapes that amounts share ("10/20/30M", "December 15 million"): a glued letter or
# a magnitude word makes it an amount. A lone spaced letter ("Dec 15 T") does not.
_NOT_AMOUNT = (
    _END + r"(?![A-Za-z])(?!\s*(?:thousand|million|billion|trillion|mm|mn|bn|tn)(?![A-Za-z]))"
)

# Dates and times, removed before amounts are looked for. Tried in order at each position.
_DATE_TIME_RE = re.compile(
    "|".join(
        (
            # 2026-12-15, 2026/12/15, 2026.12.15 (any time part is matched on its own below)
            rf"(?<!\d){_YEAR}([-/.])\d{{1,2}}\1\d{{1,2}}(?!\d)",
            # ISO week and ordinal dates: 2026-W51-2, 2026-349T09:30
            rf"(?<!\d){_YEAR}-W\d{{2}}(?:-\d)?(?!\d)",
            rf"(?<!\d){_YEAR}-\d{{3}}(?=T\d)",
            # 20261215, 20261215T093000Z (calendar invites)
            rf"(?<!\d){_YEAR}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01]){_END}",
            # 2026-12
            rf"(?<!\d){_YEAR}-(?:0[1-9]|1[0-2]){_NOT_AMOUNT}",
            # 12/15/2026, 15.12.2026, 15-12-2026
            rf"(?<![\w.])\d{{1,2}}([-/.])\d{{1,2}}\2{_YEAR}(?!\d)",
            # 12/15/26
            rf"(?<![\w.$€£])\d{{1,2}}([-/.])\d{{1,2}}\3\d{{2}}{_NOT_AMOUNT}",
            # "M 12/14 T 12/15": a year-less date, only when a weekday initial follows
            r"(?<![\w.$€£])(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])(?=[ \t]+[MT](?![\w€$£]))",
            # Dec 15, December 15th, 2026
            rf"\b{_MONTH}\s*\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+{_YEAR})?{_NOT_AMOUNT}",
            # 15 Dec, 15 December 2026
            rf"(?<![\w.])\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH}(?:,?\s+{_YEAR}{_NOT_AMOUNT})?",
            # Dec 2026
            rf"\b{_MONTH},?\s+{_YEAR}{_NOT_AMOUNT}",
            # 09:30, 09:30:15.000, 09:30:15,123, each with an optional +00:00 / -0800
            r"(?:(?<![\w.])|(?<=\dT))(?:[01]?\d|2[0-4]):[0-5]\d"
            rf"(?::[0-6]\d(?:[.,]\d{{1,9}})?)?{_END}"
            r"(?!\s*(?:thousand|million|billion|trillion)\b)"
            r"(?:\s?[+-](?:0\d|1[0-4]):?[0-5]\d(?![\w.,]))?",
            # 9.00 am, 15.00 Uhr
            r"(?<![\w.])\d{1,2}\.\d{2}(?=\s?(?:[ap]\.?m|uhr)\b)",
            # Durations: 1h 30m, 2 h 15 mn
            r"(?<![\w.])\d{1,3}\s?h(?:rs?)?\s?\d{1,2}\s?mn?\b",
        )
    ),
    re.IGNORECASE,
)


def _canonical_int(core: str, frac: str | None, suffix: str | None) -> str | None:
    """Return the canonical integer string for one matched number, or None.

    ``core`` is the integer part with any thousands commas; ``frac`` is the
    fractional digits (without the dot) or None; ``suffix`` is a trailing
    magnitude word/letter or None. Returns None when the value is not an exact
    integer (e.g. a decimal with no magnitude to scale it up).
    """
    digits = core.replace(",", "")
    if not digits.isdigit():
        return None
    value = float(digits)
    if frac:
        value += float(f"0.{frac}")
    mult = 1
    if suffix is not None:
        key = suffix.strip().lower()
        # A trailing word that is not a magnitude (e.g. "people") is not part of
        # the figure — ignore it and normalise the number on its own merits.
        if key in _MAGNITUDES:
            mult = _MAGNITUDES[key]
        else:
            suffix = None  # treat as a plain number followed by an unrelated word
    scaled = value * mult
    if scaled != int(scaled):
        return None
    return str(int(scaled))


def normalized_numeric_tokens(text: str) -> List[str]:
    """Return the de-duplicated canonical integer tokens found in *text*.

    Preserves first-seen order. Only produces a token for numbers with either a
    thousands separator, a decimal, or a magnitude suffix (a bare ``42`` is left
    alone so we do not flood the vocabulary with every stray integer). Dates and
    times never produce one."""
    seen: dict[str, None] = {}
    # "|" rather than a space, so the numbers and words either side of a date never join.
    text = _DATE_TIME_RE.sub("|", text)
    for m in _NUMBER_RE.finditer(text):
        core, frac, suffix = m.group(1), m.group(2), m.group(3)
        # A suffix running straight into a digit ("15T09", "12B7") is a timestamp or an
        # id, never a magnitude.
        if suffix is not None and text[m.end() : m.end() + 1].isdigit():
            suffix = None
        is_magnitude = suffix is not None and suffix.strip().lower() in _MAGNITUDES
        # Only normalise numbers that carry a *marker*: a thousands separator, a
        # decimal, or a real magnitude suffix. A bare "42" (even followed by an
        # unrelated word like "people") is left alone to avoid vocab flooding.
        has_marker = ("," in core) or bool(frac) or is_magnitude
        if not has_marker:
            continue
        canon = _canonical_int(core, frac, suffix)
        if canon is None:
            continue
        # Skip the no-op case where the canonical form already equals the surface
        # form (a plain comma-free integer with no scaling) — nothing to add.
        if canon == core.replace(",", "") and "," not in core and not frac and not is_magnitude:
            continue
        seen.setdefault(canon, None)
    return list(seen.keys())


def augment_numeric(text: str) -> str:
    """Append canonical numeric tokens to *text* for embedding.

    Idempotent-ish: appends a single space-joined block of canonical integers so
    the sparse/dense legs gain an exact-figure token without disturbing the
    original surface text. Returns *text* unchanged when no normalisable number is
    present.
    """
    tokens = normalized_numeric_tokens(text)
    if not tokens:
        return text
    return f"{text} {' '.join(tokens)}"
