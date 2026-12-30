"""A thread pool for LLM sweeps that Ctrl-C can stop.

``with ThreadPoolExecutor() as ex`` is the wrong shape for hours of queued model
calls: on Ctrl-C its ``__exit__`` waits for the WHOLE queue to run, and whatever
finishes during that wait is thrown away. Its threads are also joined when the
interpreter exits, so a stuck call holds the terminal after that.

Here :meth:`SweepPool.stop` keeps queued items from starting, finished results
stay readable until the caller has dealt with them, and the threads are daemons,
so the caller chooses whether to wait for the calls already in flight.
"""

from __future__ import annotations

import queue
import threading
from collections import deque
from typing import Any, Callable, Iterable, Iterator, List, NamedTuple, Optional

# How long a waiting reader sleeps before it checks again that the threads are
# still alive. A finished result wakes it at once; this only bounds the tail.
_POLL_S = 0.05


class NotStarted(Exception):
    """The pool was stopped before this item reached the model; it is still to do."""


class Landed(NamedTuple):
    """One finished item: its result, or the exception the work raised."""

    item: Any
    value: Any = None
    error: Optional[BaseException] = None


_SETTLED = Landed(None)  # takes the place of a result the caller is done with


class SweepPool:
    """Run ``work(item)`` over *items* on *workers* daemon threads.

    Results are read on the calling thread, in completion order, with
    :meth:`results`. An interrupt can hit that thread between any two
    instructions, so nothing is handed over destructively: a result leaves the
    pool only when the caller has called :meth:`settle` for it, and a new
    ``results()`` loop starts at the first unsettled one.
    """

    def __init__(self, work: Callable[[Any], Any], items: Iterable[Any], workers: int):
        self._work = work
        self._todo = deque(items)
        self._landed: List[Landed] = []  # append-only, in completion order
        self._settled = 0
        self._stop = threading.Event()
        self._wake: queue.SimpleQueue = queue.SimpleQueue()
        self._threads = [
            threading.Thread(target=self._run, name=f"sweep-{i}", daemon=True)
            for i in range(min(workers, len(self._todo)))
        ]

    def start(self) -> None:
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        """Start no further item. Calls already in flight run on."""
        self._stop.set()

    def check(self) -> None:
        """For *work* to call right before it spends money: raises once stopped."""
        if self._stop.is_set():
            raise NotStarted

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._todo.popleft()
            except IndexError:
                break
            try:
                landed = Landed(item, value=self._work(item))
            except NotStarted:
                break
            except BaseException as exc:  # handed to the reader, like a Future does
                landed = Landed(item, error=exc)
            self._landed.append(landed)
            self._wake.put(None)

    def results(self, wait: bool = True) -> Iterator[Landed]:
        """Yield unsettled results; with *wait*, until every thread has finished."""
        while True:
            # Read before the list: a thread seen dead here has already appended.
            running = any(thread.is_alive() for thread in self._threads)
            while self._settled < len(self._landed):
                yield self._landed[self._settled]
            if not (wait and running):
                return
            try:
                self._wake.get(timeout=_POLL_S)
            except queue.Empty:
                pass

    def settle(self) -> None:
        """The result last yielded by :meth:`results` has been dealt with."""
        self._settled += 1  # first, so an interrupt here never re-yields a blank
        self._landed[self._settled - 1] = _SETTLED  # a long sweep: free it
