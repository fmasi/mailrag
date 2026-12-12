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

A call that cannot get a slot within ``$MAILRAG_MCP_SLOT_WAIT_S`` seconds
(default 60) fails with :class:`Busy` instead of queueing without bound.

Each limit reads ``$MAILRAG_MCP_MAX_GREP`` (default 2), ``$MAILRAG_MCP_MAX_LLM``
(default 1) and ``$MAILRAG_MCP_MAX_OCR`` (default 2) once, at import. Raise
``MAX_LLM`` for a remote endpoint that serves requests in parallel.
"""

from __future__ import annotations

import functools
import os
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional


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

DEFAULT_WAIT_SECONDS = 60.0


class Busy(RuntimeError):
    """Every slot stayed taken for the whole wait. The caller should retry later."""


def wait_seconds() -> float:
    """``$MAILRAG_MCP_SLOT_WAIT_S`` (default 60): how long a call queues for a slot."""
    raw = os.environ.get("MAILRAG_MCP_SLOT_WAIT_S", "").strip()
    try:
        value = float(raw) if raw else DEFAULT_WAIT_SECONDS
    except ValueError:
        return DEFAULT_WAIT_SECONDS
    return value if value > 0 else DEFAULT_WAIT_SECONDS


@contextmanager
def hold(*slots: threading.BoundedSemaphore, wait: Optional[float] = None) -> Iterator[None]:
    """Hold one of each of ``slots``, taken in the order given, or raise :class:`Busy`.

    A call queued here occupies one of the SDK's 40 worker threads, so an unbounded
    queue would starve the cheap tools (``list_collections``, ``get_thread``) behind
    a burst of slow ones, and a client that gave up would still have its call run
    later. Waiting a bounded time pushes back instead. Callers that need several
    slots must always ask for them in the same order (OCR before LLM), so two of
    them cannot each hold what the other wants.
    """
    limit = wait_seconds() if wait is None else wait
    deadline = time.monotonic() + limit  # one budget for all the slots, not one each
    taken: list = []
    try:
        for sem in slots:
            if not sem.acquire(timeout=max(0.0, deadline - time.monotonic())):
                raise Busy(
                    "mailrag is busy: too many heavy calls are already running. Try again in a minute."
                )
            taken.append(sem)
        yield
    finally:
        for sem in reversed(taken):
            sem.release()


def limited(*slots: threading.BoundedSemaphore) -> Callable:
    """Decorator: run the call while holding ``slots`` (see :func:`hold`).

    ``functools.wraps`` keeps the signature, so the SDK still builds the same tool
    schema. The slots are released on any exit, an exception included.
    """

    def decorate(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with hold(*slots):
                return fn(*args, **kwargs)

        return wrapper

    return decorate
