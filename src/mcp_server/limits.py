"""Concurrency limits for the scarce things a shared MCP server's sessions contend for.

One process serving several sessions (``MAILRAG_MCP_SHARED=1``) means tool calls
from different sessions can overlap for the first time. Three of them are heavy
enough that an unbounded pile-up hurts everyone:

* ``grep_email``: a pure-Python scan of the raw mail, bounded by wall clock
  (default 60 s). Two scans share the GIL, so each covers about half the files
  before its deadline. The slots keep that to a few at a time; a deadline starts
  once a slot is held, so waiting never eats a scan's budget.
* ``answer_question``: one LLM call. A local LM Studio serves one request at a
  time, so more than one in flight only queues inside it.
* ``get_attachment``: OCR and extraction, CPU and sometimes the vision model.

Each limit reads ``$MAILRAG_MCP_MAX_GREP`` (default 2), ``$MAILRAG_MCP_MAX_LLM``
(default 1) and ``$MAILRAG_MCP_MAX_OCR`` (default 2) once, at import. Raise
``MAX_LLM`` for a remote endpoint that serves requests in parallel.
"""

from __future__ import annotations

import functools
import os
import threading
from typing import Any, Callable


def slots_from_env(name: str, default: int) -> int:
    """A positive integer from the environment; anything else is the default."""
    raw = os.environ.get(name, "").strip()
    try:
        value = int(raw) if raw else default
    except ValueError:
        return default
    return value if value >= 1 else default


GREP_SLOTS = threading.BoundedSemaphore(slots_from_env("MAILRAG_MCP_MAX_GREP", 2))
LLM_SLOTS = threading.BoundedSemaphore(slots_from_env("MAILRAG_MCP_MAX_LLM", 1))
OCR_SLOTS = threading.BoundedSemaphore(slots_from_env("MAILRAG_MCP_MAX_OCR", 2))


def limited(slots: threading.BoundedSemaphore) -> Callable:
    """Decorator: hold one of ``slots`` for the duration of the call.

    ``functools.wraps`` keeps the signature, so the SDK still builds the same tool
    schema. The slot is released on any exit, an exception included.
    """

    def decorate(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with slots:
                return fn(*args, **kwargs)

        return wrapper

    return decorate
