"""Where a paused answer waits: a LangGraph checkpointer in the account's encrypted database.

When the model suggests a calendar entry or something to remember, the
answer graph pauses until the user decides (chat_graph.py). The checkpoints
of the paused graph hold the masked question, the letter excerpts and the
suggestions. AccountCheckpointer keeps them in the database the run names
in its configuration (configurable["database_path"]): the account's own
encrypted database, so the paused answer survives a restart, and any server
process can resume it. A run that names no database (tests, the evaluation)
keeps its checkpoints in the memory of the process, as before.

The graph runs with durability "exit" (chat_graph.answer_question), so a
checkpoint is written once, when the run pauses or ends, and not after every
step. A thread that finished is deleted at once; a thread whose user never
decided is deleted after KEPT_HOURS, when the next answer is saved.

Like LangGraph's own savers, the checkpoint is stored as the serializer
writes it, whole: a paused thread has only a few checkpoints.
"""

import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    PendingWrite,
    get_checkpoint_id,
    get_checkpoint_metadata,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.base import SerializerProtocol

from document_assistant import database
from document_assistant.document_store import _connect, initialize_database

# The key of the run's configuration that names the database.
DATABASE_KEY = "database_path"
# A paused answer older than this is not brought back (paused_answers.py),
# and its checkpoints are deleted.
KEPT_HOURS = 24


def _database_of(config: RunnableConfig | None) -> Path | None:
    path = (config or {}).get("configurable", {}).get(DATABASE_KEY)
    return Path(path) if path else None


def _config(thread_id: str, namespace: str, checkpoint_id: str, path: Path) -> RunnableConfig:
    return {
        "configurable": {
            "thread_id": thread_id,
            "checkpoint_ns": namespace,
            "checkpoint_id": checkpoint_id,
            DATABASE_KEY: path,
        }
    }


class AccountCheckpointer(BaseCheckpointSaver[str]):
    """Checkpoints in the database the run names, or in memory when it names none."""

    def __init__(self, *, serde: SerializerProtocol | None = None) -> None:
        super().__init__(serde=serde)
        self._memory = InMemorySaver(serde=self.serde)
        # When each thread in memory was last saved, to forget abandoned ones.
        self._memory_saved: dict[str, float] = {}
        # The database of each thread seen, for delete_thread(thread_id).
        self._databases: dict[str, Path] = {}
        self._lock = threading.Lock()

    # The versions of a channel: the same kind as the in-memory saver's.
    def get_next_version(self, current: str | None, channel: None) -> str:
        return self._memory.get_next_version(current, channel)

    def _remember(self, thread_id: str, path: Path | None) -> None:
        with self._lock:
            if path is None:
                self._memory_saved[thread_id] = time.monotonic()
            else:
                self._databases[thread_id] = path

    def _forget_abandoned_in_memory(self) -> None:
        cutoff = time.monotonic() - KEPT_HOURS * 3600
        with self._lock:
            old = [thread for thread, saved in self._memory_saved.items() if saved < cutoff]
            for thread in old:
                del self._memory_saved[thread]
        for thread in old:
            self._memory.delete_thread(thread)

    # Reading.

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        path = _database_of(config)
        if path is None:
            return self._memory.get_tuple(config)
        settings = config["configurable"]
        thread_id = settings["thread_id"]
        namespace = settings.get("checkpoint_ns", "")
        checkpoint_id = get_checkpoint_id(config)
        initialize_database(path)
        with closing(_connect(path)) as connection:
            if checkpoint_id:
                row = connection.execute(
                    """
                    SELECT * FROM graph_checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                    """,
                    (thread_id, namespace, checkpoint_id),
                ).fetchone()
            else:
                row = connection.execute(
                    """
                    SELECT * FROM graph_checkpoints WHERE thread_id = ? AND checkpoint_ns = ?
                    ORDER BY checkpoint_id DESC LIMIT 1
                    """,
                    (thread_id, namespace),
                ).fetchone()
            if row is None:
                return None
            self._remember(thread_id, path)
            return self._tuple(connection, row, path)

    def _tuple(self, connection: database.Connection, row: Any, path: Path) -> CheckpointTuple:
        thread_id, namespace = row["thread_id"], row["checkpoint_ns"]
        writes = connection.execute(
            """
            SELECT task_id, channel, value_type, value FROM graph_writes
            WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
            ORDER BY task_path, task_id, idx
            """,
            (thread_id, namespace, row["checkpoint_id"]),
        ).fetchall()
        pending: list[PendingWrite] = [
            (write["task_id"], write["channel"], self.serde.loads_typed((write["value_type"], write["value"])))
            for write in writes
        ]
        parent = row["parent_checkpoint_id"]
        return CheckpointTuple(
            config=_config(thread_id, namespace, row["checkpoint_id"], path),
            checkpoint=self.serde.loads_typed((row["checkpoint_type"], row["checkpoint"])),
            metadata=self.serde.loads_typed((row["metadata_type"], row["metadata"])),
            parent_config=_config(thread_id, namespace, parent, path) if parent else None,
            pending_writes=pending,
        )

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        path = _database_of(config)
        if config is None or path is None:
            yield from self._memory.list(config, filter=filter, before=before, limit=limit)
            return
        settings = config["configurable"]
        query = "SELECT * FROM graph_checkpoints WHERE thread_id = ?"
        parameters: list[Any] = [settings["thread_id"]]
        if "checkpoint_ns" in settings:
            query += " AND checkpoint_ns = ?"
            parameters.append(settings["checkpoint_ns"])
        if checkpoint_id := get_checkpoint_id(config):
            query += " AND checkpoint_id = ?"
            parameters.append(checkpoint_id)
        if before is not None and (before_id := get_checkpoint_id(before)):
            query += " AND checkpoint_id < ?"
            parameters.append(before_id)
        query += " ORDER BY checkpoint_id DESC"
        initialize_database(path)
        with closing(_connect(path)) as connection:
            found = []
            for row in connection.execute(query, parameters).fetchall():
                item = self._tuple(connection, row, path)
                if filter and any(item.metadata.get(key) != value for key, value in filter.items()):
                    continue
                found.append(item)
                if limit is not None and len(found) >= limit:
                    break
        yield from found

    # Writing.

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        path = _database_of(config)
        thread_id = config["configurable"]["thread_id"]
        self._remember(thread_id, path)
        if path is None:
            self._forget_abandoned_in_memory()
            return self._memory.put(config, checkpoint, metadata, new_versions)
        namespace = config["configurable"].get("checkpoint_ns", "")
        checkpoint_type, checkpoint_data = self.serde.dumps_typed(checkpoint)
        metadata_type, metadata_data = self.serde.dumps_typed(get_checkpoint_metadata(config, metadata))
        now = datetime.now(UTC)
        initialize_database(path)
        with closing(_connect(path)) as connection, connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO graph_checkpoints (
                    thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                    checkpoint_type, checkpoint, metadata_type, metadata, saved_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    thread_id,
                    namespace,
                    checkpoint["id"],
                    config["configurable"].get("checkpoint_id"),
                    checkpoint_type,
                    checkpoint_data,
                    metadata_type,
                    metadata_data,
                    now.isoformat(),
                ),
            )
            _delete_abandoned(connection, now - timedelta(hours=KEPT_HOURS))
        return _config(thread_id, namespace, checkpoint["id"], path)

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        path = _database_of(config)
        if path is None:
            self._memory.put_writes(config, writes, task_id, task_path)
            return
        settings = config["configurable"]
        rows = []
        for index, (channel, value) in enumerate(writes):
            value_type, value_data = self.serde.dumps_typed(value)
            rows.append(
                (
                    # Special writes (errors, interrupts) replace their earlier
                    # one; a task's regular writes are kept as first written.
                    "REPLACE" if channel in WRITES_IDX_MAP else "IGNORE",
                    (
                        settings["thread_id"],
                        settings.get("checkpoint_ns", ""),
                        settings["checkpoint_id"],
                        task_id,
                        WRITES_IDX_MAP.get(channel, index),
                        channel,
                        value_type,
                        value_data,
                        task_path,
                    ),
                )
            )
        initialize_database(path)
        with closing(_connect(path)) as connection, connection:
            for conflict, row in rows:
                connection.execute(
                    f"""
                    INSERT OR {conflict} INTO graph_writes (
                        thread_id, checkpoint_ns, checkpoint_id, task_id, idx,
                        channel, value_type, value, task_path
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    row,
                )

    def delete_thread(self, thread_id: str) -> None:
        with self._lock:
            path = self._databases.pop(thread_id, None)
            self._memory_saved.pop(thread_id, None)
        self._memory.delete_thread(thread_id)
        if path is not None:
            self.delete_thread_in(thread_id, path)

    def delete_thread_in(self, thread_id: str, path: Path) -> None:
        """Delete a thread from the database at path, also one this process has not seen."""
        with self._lock:
            self._databases.pop(thread_id, None)
        initialize_database(path)
        with closing(_connect(path)) as connection, connection:
            connection.execute("DELETE FROM graph_writes WHERE thread_id = ?", (thread_id,))
            connection.execute("DELETE FROM graph_checkpoints WHERE thread_id = ?", (thread_id,))


def _delete_abandoned(connection: database.Connection, cutoff: datetime) -> None:
    old = """
        SELECT thread_id FROM graph_checkpoints
        GROUP BY thread_id HAVING max(saved_at) < ?
    """
    connection.execute(f"DELETE FROM graph_writes WHERE thread_id IN ({old})", (cutoff.isoformat(),))
    connection.execute(f"DELETE FROM graph_checkpoints WHERE thread_id IN ({old})", (cutoff.isoformat(),))
