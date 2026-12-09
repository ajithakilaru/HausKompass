"""An answer waiting for the user's decision, kept across a restart.

When the model suggests a calendar entry or something to remember, the
answer graph pauses (chat_graph.py). The checkpointer keeps the paused graph
in the account's encrypted database (checkpoint_store.py). The chat around
it (the messages, the placeholders for personal data) is held in the
browser session, which is lost when the app restarts and is not known to a
second server process.

So the chat is also written to the account's encrypted database: one row
per chat, with what the chat needs to go on and the thread of the paused
graph. A new session finds it there, and the user decides as if nothing had
happened. The row is deleted when the answer is finished or given up, and
ignored once it is older than PAUSED_HOURS, when the checkpoints of the
thread are deleted too.

The row holds letter text and personal data, as the saved conversations
do, and like them it exists only inside the encrypted database.
"""

import json
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from document_assistant.chat_graph import CHECKPOINTER, PendingConfirmation
from document_assistant.checkpoint_store import DATABASE_KEY, KEPT_HOURS, AccountCheckpointer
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
PAUSED_HOURS = KEPT_HOURS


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
    saver: AccountCheckpointer = CHECKPOINTER,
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
        # The checkpointer keeps the paused graph in the same database.
        checkpoints = resolve_database_path(database_path)
        paused = PausedChat(
            PendingConfirmation(thread_id, list(record["suggestions"]), checkpoints),
            record["conversation_id"],
            [_message_from_record(message) for message in record["messages"]],
            record["masker"],
            list(record["path"]),
        )
        # A chat whose graph is gone cannot go on, for example one paused
        # by an earlier version of the app, which kept the graph in memory.
        if saver.get_tuple({"configurable": {"thread_id": thread_id, DATABASE_KEY: checkpoints}}) is None:
            raise ValueError("the paused graph is gone")
    except (ValueError, KeyError, TypeError):
        delete_paused_chat(chat, database_path)
        return None
    return paused


def delete_paused_chat(chat: str, database_path: Path = DATABASE_PATH) -> None:
    """Forget the paused chat: it was answered or given up."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        connection.execute("DELETE FROM paused_answers WHERE chat = ?", (chat,))
