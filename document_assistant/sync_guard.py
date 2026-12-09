"""Run a sync of the business data only when something was written since it last ran.

The invoices, the deadlines, and the contracts are read from the documents
when a document is added, and synced again whenever a page needs them
(sync_invoices, sync_business_events, sync_contracts), to catch documents
added or corrected in other ways. The dashboard alone asked for each sync
twice on every click, and the chat's tools ask again for every question.

A sync reads the database and writes only what changed. So it is skipped
when the database had no write since the same sync last ran with the same
inputs (shared_connections.write_count). A sync that wrote something runs
once more next time and then finds nothing to do. Writes from another server
process are not counted, so a sync also runs again once MAX_AGE_SECONDS have
passed.
"""

import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable
from pathlib import Path

from document_assistant.shared_connections import write_count

MAX_AGE_SECONDS = 60
# Databases times syncs remembered; the oldest are forgotten first.
MOST_REMEMBERED = 1024

_last_runs: OrderedDict[tuple, tuple[int, float]] = OrderedDict()
_lock = threading.Lock()


def run_when_changed(name: str, path: Path, run: Callable[[], int], *inputs: Hashable) -> int:
    """run() unless nothing was written to path since run last did, with the same inputs; 0 when skipped."""
    entry = (path, name, *inputs)
    writes = write_count(path)
    now = time.monotonic()
    with _lock:
        last = _last_runs.get(entry)
    if last is not None and last[0] == writes and now - last[1] < MAX_AGE_SECONDS:
        return 0
    result = run()
    with _lock:
        # The count from before the run: if the run wrote, it runs once more.
        _last_runs[entry] = (writes, now)
        _last_runs.move_to_end(entry)
        while len(_last_runs) > MOST_REMEMBERED:
            _last_runs.popitem(last=False)
    return result


def forget_syncs() -> None:
    """Forget every run, so the next sync of each kind runs (for tests and after a restore)."""
    with _lock:
        _last_runs.clear()
