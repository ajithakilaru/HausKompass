"""One connection per database for a page run, and a count of the writes to each.

Every function of the stores opens the database, does its work, and closes
it again (document_store._connect). That keeps them independent, but a page
that calls dozens of them opened the encrypted database dozens of times on
every click: the key, the encryption, and the settings each time.

While page_connections() is open, as it is around one run of the app's
script (ui.py), _connect hands out one connection per database instead, and
closing it does nothing until the run ends. A connection that is in the
middle of a transaction is not shared: a function called inside it gets a
connection of its own, as before, so no transaction ends early.

Each connection also counts the changes it commits, per database file
(write_count). A sync that reads the documents and writes what follows from
them (sync_guard.py) uses the count to skip itself when nothing was written
since it last ran. Writes of another server process are not counted; the
sync guard runs again after a while for them.
"""

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from document_assistant import database

_scope = threading.local()
_writes: dict[Path, int] = {}
_writes_lock = threading.Lock()


def _note_write(path: Path) -> None:
    with _writes_lock:
        _writes[path] = _writes.get(path, 0) + 1


def write_count(path: Path) -> int:
    """How many transactions that changed something were committed to the database at path, in this process."""
    with _writes_lock:
        return _writes.get(path, 0)


class TrackedConnection:
    """A database connection that notes its writes, and may be shared for a page run."""

    __slots__ = ("_changes", "_connection", "_depth", "_path", "_shared")

    def __init__(self, connection: database.Connection, path: Path, shared: bool) -> None:
        object.__setattr__(self, "_connection", connection)
        object.__setattr__(self, "_path", path)
        object.__setattr__(self, "_shared", shared)
        object.__setattr__(self, "_depth", 0)
        object.__setattr__(self, "_changes", 0)

    def __getattr__(self, name: str):
        return getattr(self._connection, name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self._connection, name, value)

    def __enter__(self) -> "TrackedConnection":
        object.__setattr__(self, "_depth", self._depth + 1)
        object.__setattr__(self, "_changes", self._connection.total_changes)
        self._connection.__enter__()
        return self

    def __exit__(self, kind, value, traceback) -> bool | None:
        try:
            return self._connection.__exit__(kind, value, traceback)
        finally:
            object.__setattr__(self, "_depth", self._depth - 1)
            if kind is None and self._connection.total_changes != self._changes:
                _note_write(self._path)

    @property
    def busy(self) -> bool:
        """In a transaction: not to be handed to another function now."""
        return self._depth > 0 or self._connection.in_transaction

    def close(self) -> None:
        # A shared connection is closed when the page run ends.
        if not self._shared:
            self._connection.close()


def tracked_connection(path: Path, open_connection: Callable[[], database.Connection]) -> TrackedConnection:
    """The connection to path: the page run's shared one, if there is one and it is free."""
    shared = getattr(_scope, "connections", None)
    if shared is not None:
        current = shared.get(path)
        if current is None:
            current = TrackedConnection(open_connection(), path, shared=True)
            shared[path] = current
            return current
        if not current.busy:
            return current
    return TrackedConnection(open_connection(), path, shared=False)


def close_page_connections() -> None:
    """Close the shared connections now, for example before a database file is deleted."""
    connections = getattr(_scope, "connections", None) or {}
    for connection in connections.values():
        with suppress(database.Error):
            connection._connection.close()
    connections.clear()


@contextmanager
def page_connections() -> Iterator[None]:
    """Within this block, one connection per database on this thread."""
    if getattr(_scope, "connections", None) is not None:
        yield
        return
    _scope.connections = {}
    try:
        yield
    finally:
        close_page_connections()
        _scope.connections = None
