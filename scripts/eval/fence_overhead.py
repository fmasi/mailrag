"""Measure how many characters the MCP untrusted-content fence adds to tool results.

Synthetic rows only (example.com). ``python -m scripts.eval.fence_overhead``.
Tokens are estimated as characters / 4.
"""

import copy
import json

from src.mcp_server.server import (
    _VERBATIM,
    CANDIDATE_CHUNKS,
    SEARCH_NOTE,
    TOOL_SPECS,
)
from src.untrusted import seal


def _row(i, body=300):
    return {
        "thread_id": f"t{i:06d}@example.com",
        "message_id": f"<m{i}@example.com>",
        "subject": "Re: Q3 invoice 4411 and the delivery schedule",
        "from": "Alice Example <alice@example.com>",
        "to": "bob@example.com",
        "date": f"2024-05-0{i % 9 + 1}",
        "last_date": f"2024-06-0{i % 9 + 1}",
        "attachment_names": ["invoice-4411.pdf"],
        "score": 0.42,
        "snippet": "x" * body,
    }


def _envelope(rows):
    """The search_email wire shape around ``rows``."""
    return {
        "results": rows,
        "returned": len(rows),
        "threads_in_sample": len(rows),
        "candidate_chunks": CANDIDATE_CHUNKS,
        "offset": 0,
        "next_offset": len(rows),
        "exhaustive": False,
        "oldest_date": "2026-01-01",
        "newest_date": "2026-12-01",
        "note": SEARCH_NOTE,
    }


CASES = [
    ("search k=10, 300-char snippets", "search_email", _envelope([_row(i) for i in range(10)])),
    (
        "search k=10, 1500-char snippets",
        "search_email",
        _envelope([_row(i, 1500) for i in range(10)]),
    ),
    (
        "search k=10, full 6k bodies",
        "search_email",
        _envelope([{**_row(i, 0), "text": "y" * 6000} for i in range(10)]),
    ),
    ("get_thread, one 24k thread", "get_thread", {**_row(1, 0), "text": "z" * 24000}),
    (
        "grep 50 matches",
        "grep_email",
        {"matches": [{**_row(i, 0), "matches": ["found invoice 4411 here"]} for i in range(50)]},
    ),
]


def main():
    for name, tool, res in CASES:
        raw = len(json.dumps(res))
        sealed = len(json.dumps(seal(copy.deepcopy(res), TOOL_SPECS[tool], verbatim=_VERBATIM)))
        add = sealed - raw
        print(
            f"{name:34s} raw {raw:7d} sealed {sealed:7d} +{add:6d} chars "
            f"({add / raw * 100:5.1f}%) ~+{add // 4} tok"
        )


if __name__ == "__main__":
    main()
