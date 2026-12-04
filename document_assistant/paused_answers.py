"""An answer waiting for the user's decision, kept across a restart.

When the model suggests a calendar entry or something to remember, the
answer graph pauses (chat_graph.py). The paused graph is held by the
checkpointer in the memory of one server process, and the chat around it
(the messages, the placeholders for personal data) in the browser session.
Both are lost when the app restarts, and neither is known to a second
server process.

So a paused chat is also written to the account's encrypted database: one
row per chat, with the checkpoints of the paused graph and what the chat
needs to go on. A new session finds it there, puts the checkpoints back
into the checkpointer, and the user decides as if nothing had happened.
The row is deleted when the answer is finished or given up, and ignored
once it is older than PAUSED_HOURS.

The row holds letter text and personal data, as the saved conversations
do, and like them it exists only inside the encrypted database.
"""

import base64
import json
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

from document_assistant.chat_graph import CHECKPOINTER, PendingConfirmation
from document_assistant.conversation_store import (
    _message_from_record,
    _message_record,
)
from document_assistant.document_store import (
    DATABASE_PATH,
    DEMO_USER_ID,
    _connect,
    account_of,
    initialize_database,
    resolve_database_path,
    user_database_path,
)

# A question that has waited longer is not brought back: the user has moved
# on, and "today" in the paused answer is no longer today.
PAUSED_HOURS = 24


@dataclass(frozen=True)
class PausedChat:
    """A chat whose last question waits for the user's decision."""

    pending: PendingConfirmation
    conversation_id: str
    # The chat's messages as chat_ui keeps them, ending with the question.
    messages: list[dict]
    # PiiMasker.state(): the placeholders the paused answer was written with.
    masker_state: dict
    # The graph nodes the answer passed before it paused.
    path: list[str]


def _packed(item: tuple[str, bytes]) -> list[str]:
    kind, data = item
    return [kind, base64.b64encode(data).decode("ascii")]


def _unpacked(item: list[str]) -> tuple[str, bytes]:
    return item[0], base64.b64decode(item[1])


def thread_snapshot(saver: InMemorySaver, thread_id: str) -> dict:
    """Everything the checkpointer holds for one thread, as JSON data.

    The checkpointer keeps serialized values in three tables (storage,
    writes, blobs); they are copied as they are.
    """
    return {
        "checkpoints": [
            [namespace, checkpoint_id, _packed(checkpoint), _packed(metadata), parent]
            for namespace, checkpoints in list(saver.storage.get(thread_id, {}).items())
            for checkpoint_id, (checkpoint, metadata, parent) in list(checkpoints.items())
        ],
        "writes": [
            [namespace, checkpoint_id, task_id, index, channel, _packed(value), task_path]
            for (thread, namespace, checkpoint_id), writes in list(saver.writes.items())
            if thread == thread_id
            for (task_id, index), (_, channel, value, task_path) in list(writes.items())
        ],
        "blobs": [
            [namespace, channel, version, _packed(value)]
            for (thread, namespace, channel, version), value in list(saver.blobs.items())
            if thread == thread_id
        ],
    }


def restore_thread(saver: InMemorySaver, thread_id: str, snapshot: dict) -> None:
    """Put a thread_snapshot() back into the checkpointer."""
    for namespace, checkpoint_id, checkpoint, metadata, parent in snapshot["checkpoints"]:
        saver.storage[thread_id][namespace][checkpoint_id] = (
            _unpacked(checkpoint),
            _unpacked(metadata),
            parent,
        )
    for namespace, checkpoint_id, task_id, index, channel, value, task_path in snapshot["writes"]:
        saver.writes[(thread_id, namespace, checkpoint_id)][(task_id, index)] = (
            task_id,
            channel,
            _unpacked(value),
            task_path,
        )
    for namespace, channel, version, value in snapshot["blobs"]:
        saver.blobs[(thread_id, namespace, channel, version)] = _unpacked(value)


def _shared_account(database_path: Path) -> bool:
    # Everybody who tries the demo uses one account. A question paused by
    # one visitor must not appear in the chat of the next.
    # Its business workspaces are shared just the same.
    return account_of(resolve_database_path(database_path)) == account_of(
        user_database_path(DEMO_USER_ID)
    )


def save_paused_chat(
    chat: str,
    paused: PausedChat,
    database_path: Path = DATABASE_PATH,
    now: datetime | None = None,
    saver: InMemorySaver = CHECKPOINTER,
) -> None:
    """Keep a paused chat; chat names it (one may wait per chat)."""
    if _shared_account(database_path):
        return
    record = {
        "thread_id": paused.pending.thread_id,
        "suggestions": paused.pending.suggestions,
        "conversation_id": paused.conversation_id,
        "messages": [_message_record(message) for message in paused.messages],
        "masker": paused.masker_state,
        "path": paused.path,
        "checkpoint": thread_snapshot(saver, paused.pending.thread_id),
    }
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO paused_answers (chat, saved_at, paused_json)
            VALUES (?, ?, ?)
            ON CONFLICT (chat) DO UPDATE SET
                saved_at = excluded.saved_at, paused_json = excluded.paused_json
            """,
            (
                chat,
                (now or datetime.now(UTC)).isoformat(),
                json.dumps(record, ensure_ascii=False),
            ),
        )


def load_paused_chat(
    chat: str,
    database_path: Path = DATABASE_PATH,
    now: datetime | None = None,
    saver: InMemorySaver = CHECKPOINTER,
) -> PausedChat | None:
    """The chat that waits for a decision, with its graph ready to resume.

    None if nothing waits. A row that is too old, or that this version of
    the app cannot read, is deleted.
    """
    if _shared_account(database_path):
        return None
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        row = connection.execute(
            "SELECT saved_at, paused_json FROM paused_answers WHERE chat = ?", (chat,)
        ).fetchone()
    if row is None:
        return None
    try:
        age = (now or datetime.now(UTC)) - datetime.fromisoformat(row["saved_at"])
        if age > timedelta(hours=PAUSED_HOURS):
            raise ValueError("too old")
        record = json.loads(row["paused_json"])
        thread_id = record["thread_id"]
        paused = PausedChat(
            PendingConfirmation(thread_id, list(record["suggestions"])),
            record["conversation_id"],
            [_message_from_record(message) for message in record["messages"]],
            record["masker"],
            list(record["path"]),
        )
        # In the process that paused the answer, it is still in memory.
        # (A lookup of an unknown thread leaves an empty entry behind.)
        if not any(saver.storage.get(thread_id, {}).values()):
            restore_thread(saver, thread_id, record["checkpoint"])
    except (ValueError, KeyError, TypeError):
        delete_paused_chat(chat, database_path)
        return None
    return paused


def delete_paused_chat(chat: str, database_path: Path = DATABASE_PATH) -> None:
    """Forget the paused chat: it was answered or given up."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        connection.execute("DELETE FROM paused_answers WHERE chat = ?", (chat,))
