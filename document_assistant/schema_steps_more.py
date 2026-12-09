"""The steps of the database schema from version 15 on.

schema_steps.py holds the steps up to version 14 and has reached the size
a module may have, so later steps are added here. Like those, a step that
has been released is never edited or reordered (document_store._MIGRATIONS).
"""

from document_assistant import database


def add_chunk_hashes(connection: database.Connection) -> None:
    """Version 15: each stored vector remembers the passage it was made from.

    text_hash is the SHA-256 of the passage (prepared_text.chunk_hashes).
    Vectors stored before have an empty hash and are embedded again once,
    because they may have been made from a text prepared differently.
    """
    columns = {row[1] for row in connection.execute("PRAGMA table_info(document_chunks)")}
    # A database from before version numbers runs every step again.
    if "text_hash" not in columns:
        connection.execute("ALTER TABLE document_chunks ADD COLUMN text_hash TEXT NOT NULL DEFAULT ''")


def add_graph_checkpoints(connection: database.Connection) -> None:
    """Version 16: the checkpoints of an answer that waits for the user's decision.

    checkpoint_store.AccountCheckpointer keeps them here, so a paused
    answer survives a restart. A thread is deleted when its answer is
    finished or KEPT_HOURS after it paused.
    """
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS graph_checkpoints (
            thread_id TEXT NOT NULL,
            checkpoint_ns TEXT NOT NULL DEFAULT '',
            checkpoint_id TEXT NOT NULL,
            parent_checkpoint_id TEXT,
            checkpoint_type TEXT NOT NULL,
            checkpoint BLOB NOT NULL,
            metadata_type TEXT NOT NULL,
            metadata BLOB NOT NULL,
            saved_at TEXT NOT NULL,
            PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS graph_writes (
            thread_id TEXT NOT NULL,
            checkpoint_ns TEXT NOT NULL DEFAULT '',
            checkpoint_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            idx INTEGER NOT NULL,
            channel TEXT NOT NULL,
            value_type TEXT NOT NULL,
            value BLOB NOT NULL,
            task_path TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
        )
        """
    )


def add_keyword_index(connection: database.Connection) -> None:
    """Version 17: the passages of the saved documents in a full-text index.

    keyword_index.py searches them by their words, next to the search by
    meaning. The passages of documents embedded before are added at the
    next search (document_search.embed_saved_documents), without new vectors.
    """
    connection.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS chunk_search USING fts5(
            text,
            document_id UNINDEXED,
            chunk_index UNINDEXED,
            tokenize = 'unicode61 remove_diacritics 2'
        )
        """
    )


def add_calendar_done_times(connection: database.Connection) -> None:
    """Version 18: when a deadline of the calendar was marked done (UTC), shown with it.

    Of a repeating deadline, when its latest date was marked done.
    Deadlines marked done before have none.
    """
    # Also on a database that lost its version number but has the column.
    columns = {row["name"] for row in connection.execute("PRAGMA table_info(calendar_events)")}
    if "done_at" not in columns:
        connection.execute("ALTER TABLE calendar_events ADD COLUMN done_at TEXT")
