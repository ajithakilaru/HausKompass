import hashlib
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from document_assistant import database

# The default location. In the web app it is not opened itself: every account
# gets its own database file, found with resolve_database_path().
DATABASE_PATH = Path(__file__).resolve().parent.parent / "data" / "documents.db"
USERS_DIRECTORY = DATABASE_PATH.parent / "users"
# The one account everybody who uses the demo shares.
DEMO_USER_ID = "local-demo|demo"

# Tells which account is signed in. The web app registers one; scripts such as
# the evaluation CLI register none and keep using DATABASE_PATH directly.
_user_id_provider: Callable[[], str | None] | None = None


class NotSignedInError(RuntimeError):
    """Raised when account data is requested without a signed-in account."""


def set_user_id_provider(provider: Callable[[], str | None] | None) -> None:
    global _user_id_provider
    _user_id_provider = provider


def user_database_path(user_id: str) -> Path:
    """The database file of one account, named by a hash of its identity."""
    digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:32]
    return USERS_DIRECTORY / digest / "documents.db"


def resolve_database_path(database_path: Path) -> Path:
    """Map the default database to the signed-in account's own database.

    Any other path (tests, the evaluation library) is used as given. Once a
    provider is registered, the shared default is never opened: without a
    signed-in account this raises instead of falling back to shared data.
    """
    if database_path != DATABASE_PATH or _user_id_provider is None:
        return database_path
    user_id = _user_id_provider()
    if not user_id:
        raise NotSignedInError("Sign in to access your documents.")
    return user_database_path(user_id)


@dataclass(frozen=True)
class StoredDocument:
    document_id: str
    filename: str
    category: str
    summary: str
    saved_at: str
    pdf_bytes: bytes
    # DocumentExtraction as JSON; None for documents saved before extraction.
    extraction_json: str | None


@dataclass(frozen=True)
class DocumentRecord:
    document_id: str
    filename: str
    category: str
    summary: str
    saved_at: str


def account_of(database_path: Path) -> str | None:
    """The account folder a database file belongs to; None for any other file."""
    if database_path.parent.parent == USERS_DIRECTORY:
        return database_path.parent.name
    return None


def _connect(database_path: Path) -> database.Connection:
    database_path = resolve_database_path(database_path)
    database_path.parent.mkdir(parents=True, exist_ok=True)
    # Encrypted at rest, an account's database with the account's own key.
    # Databases from earlier versions are converted on first open.
    return database.connect(database_path, account_of(database_path))


def initialize_database(database_path: Path = DATABASE_PATH) -> None:
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                document_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                category TEXT NOT NULL,
                summary TEXT NOT NULL,
                saved_at TEXT NOT NULL,
                pdf_bytes BLOB NOT NULL,
                extraction_json TEXT
            )
            """
        )
        # Databases created before structured extraction lack this column.
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(documents)")
        }
        if "extraction_json" not in columns:
            connection.execute("ALTER TABLE documents ADD COLUMN extraction_json TEXT")
        # Embeddings of masked document chunks, used for library search.
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS document_chunks (
                document_id TEXT NOT NULL,
                embedding_model TEXT NOT NULL,
                embedding BLOB NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS document_chunks_document_id
            ON document_chunks (document_id)
            """
        )
        # Deadlines the user confirmed for the calendar. They are kept when
        # the document itself is deleted from the library.
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS calendar_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                due_date TEXT NOT NULL,
                title TEXT NOT NULL,
                page INTEGER,
                remind_days_before INTEGER NOT NULL,
                done INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                UNIQUE (document_id, due_date, title)
            )
            """
        )
        # Chat conversations for history and export. Messages are stored
        # with personal data restored, like the saved documents themselves.
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                conversation_id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                title TEXT NOT NULL,
                context TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                messages_json TEXT NOT NULL
            )
            """
        )
        # Embeddings of the curated reference notes, keyed by a hash of the
        # section text so edited sections are embedded again.
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS knowledge_embeddings (
                text_hash TEXT NOT NULL,
                embedding_model TEXT NOT NULL,
                embedding BLOB NOT NULL,
                PRIMARY KEY (text_hash, embedding_model)
            )
            """
        )
        # Possible tax deductions found in saved documents. status is
        # 'suggested' until the user accepts or rejects one. Like calendar
        # events, they are kept when the document is deleted.
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS tax_claims (
                claim_id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                category TEXT NOT NULL,
                description TEXT NOT NULL,
                amount REAL NOT NULL,
                labour_cost REAL,
                tax_year INTEGER,
                year_source TEXT,
                page INTEGER,
                quote TEXT NOT NULL,
                payments_per_year INTEGER NOT NULL DEFAULT 1,
                status TEXT NOT NULL DEFAULT 'suggested',
                created_at TEXT NOT NULL,
                UNIQUE (document_id, category, amount, quote)
            )
            """
        )
        # Which saved documents were scanned for tax items, and the
        # categories each one concerns without stating a usable amount.
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS tax_scans (
                document_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                scanned_at TEXT NOT NULL,
                unstated_json TEXT NOT NULL,
                removed_items INTEGER NOT NULL
            )
            """
        )
        # Results of RAG evaluation runs over the synthetic test documents.
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS rag_evaluation_runs (
                run_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                chat_model TEXT NOT NULL,
                judge_model TEXT NOT NULL,
                embedding_model TEXT NOT NULL,
                results_json TEXT NOT NULL
            )
            """
        )
        # AI requests made per day, for the daily limit of an account.
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS ai_usage (
                day TEXT NOT NULL,
                kind TEXT NOT NULL,
                requests INTEGER NOT NULL,
                PRIMARY KEY (day, kind)
            )
            """
        )
        # The items of the LangGraph store: what the user asked the
        # assistant to remember across conversations.
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                namespace TEXT NOT NULL,
                key TEXT NOT NULL,
                value_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (namespace, key)
            )
            """
        )
        # Tools and plugins the account has switched off (or on again).
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS tool_settings (
                name TEXT PRIMARY KEY,
                enabled INTEGER NOT NULL
            )
            """
        )
        # Tokens and cost of the calls to the AI model, added up per day.
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS token_usage (
                day TEXT NOT NULL,
                kind TEXT NOT NULL,
                model TEXT NOT NULL,
                calls INTEGER NOT NULL,
                input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                cost REAL NOT NULL,
                calls_without_cost INTEGER NOT NULL,
                PRIMARY KEY (day, kind, model)
            )
            """
        )


def list_documents(
    database_path: Path = DATABASE_PATH,
) -> list[DocumentRecord]:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            """
            SELECT document_id, filename, category, summary, saved_at
            FROM documents
            ORDER BY saved_at DESC
            """
        ).fetchall()
    return [DocumentRecord(**dict(row)) for row in rows]


def get_document(
    document_id: str,
    database_path: Path = DATABASE_PATH,
) -> StoredDocument | None:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        row = connection.execute(
            """
            SELECT document_id, filename, category, summary, saved_at, pdf_bytes,
                extraction_json
            FROM documents
            WHERE document_id = ?
            """,
            (document_id,),
        ).fetchone()
    return StoredDocument(**dict(row)) if row is not None else None


def save_document(
    document_id: str,
    filename: str,
    category: str,
    summary: str,
    pdf_bytes: bytes,
    database_path: Path = DATABASE_PATH,
    *,
    extraction_json: str | None = None,
) -> bool:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        cursor = connection.execute(
            """
            INSERT OR IGNORE INTO documents (
                document_id, filename, category, summary, saved_at, pdf_bytes,
                extraction_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                document_id,
                filename,
                category,
                summary,
                datetime.now(UTC).isoformat(),
                database.Binary(pdf_bytes),
                extraction_json,
            ),
        )
    return cursor.rowcount == 1


def update_document_extraction(
    document_id: str,
    extraction_json: str,
    database_path: Path = DATABASE_PATH,
) -> bool:
    """Replace the saved details of a document, for example after reading it again."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        cursor = connection.execute(
            "UPDATE documents SET extraction_json = ? WHERE document_id = ?",
            (extraction_json, document_id),
        )
    return cursor.rowcount == 1


def list_saved_extractions(
    database_path: Path = DATABASE_PATH,
) -> list[tuple[str, str, str]]:
    """Return (document_id, filename, extraction_json) of documents with details."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            """
            SELECT document_id, filename, extraction_json FROM documents
            WHERE extraction_json IS NOT NULL
            """
        ).fetchall()
    return [tuple(row) for row in rows]


def delete_document(
    document_id: str,
    database_path: Path = DATABASE_PATH,
) -> bool:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            "DELETE FROM document_chunks WHERE document_id = ?",
            (document_id,),
        )
        cursor = connection.execute(
            "DELETE FROM documents WHERE document_id = ?",
            (document_id,),
        )
    return cursor.rowcount == 1


def save_document_embeddings(
    document_id: str,
    embedding_model: str,
    vectors: np.ndarray,
    database_path: Path = DATABASE_PATH,
) -> None:
    """Replace a document's chunk embeddings with ones from embedding_model."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            "DELETE FROM document_chunks WHERE document_id = ?",
            (document_id,),
        )
        connection.executemany(
            """
            INSERT INTO document_chunks (document_id, embedding_model, embedding)
            VALUES (?, ?, ?)
            """,
            [
                (document_id, embedding_model, vector.astype(np.float32).tobytes())
                for vector in vectors
            ],
        )


def list_unembedded_document_ids(
    embedding_model: str,
    database_path: Path = DATABASE_PATH,
) -> list[str]:
    """Saved documents that have no embeddings from embedding_model yet."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            """
            SELECT document_id FROM documents
            WHERE document_id NOT IN (
                SELECT document_id FROM document_chunks
                WHERE embedding_model = ?
            )
            """,
            (embedding_model,),
        ).fetchall()
    return [row["document_id"] for row in rows]


def load_document_chunk_vectors(
    document_id: str,
    embedding_model: str,
    database_path: Path = DATABASE_PATH,
) -> np.ndarray:
    """Return one document's chunk embeddings in chunk order."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            """
            SELECT embedding FROM document_chunks
            WHERE document_id = ? AND embedding_model = ?
            ORDER BY rowid
            """,
            (document_id, embedding_model),
        ).fetchall()
    if not rows:
        return np.empty((0, 0), dtype=np.float32)
    return np.stack([np.frombuffer(row["embedding"], dtype=np.float32) for row in rows])


def load_document_embeddings(
    embedding_model: str,
    database_path: Path = DATABASE_PATH,
) -> tuple[list[str], np.ndarray]:
    """Return each chunk's document ID and the matrix of chunk embeddings."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            """
            SELECT document_id, embedding FROM document_chunks
            WHERE embedding_model = ?
            """,
            (embedding_model,),
        ).fetchall()
    if not rows:
        return [], np.empty((0, 0), dtype=np.float32)
    return (
        [row["document_id"] for row in rows],
        np.stack([np.frombuffer(row["embedding"], dtype=np.float32) for row in rows]),
    )


def load_knowledge_embeddings(
    embedding_model: str,
    database_path: Path = DATABASE_PATH,
) -> dict[str, np.ndarray]:
    """Return the stored reference-note embeddings by text hash."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            """
            SELECT text_hash, embedding FROM knowledge_embeddings
            WHERE embedding_model = ?
            """,
            (embedding_model,),
        ).fetchall()
    return {
        row["text_hash"]: np.frombuffer(row["embedding"], dtype=np.float32)
        for row in rows
    }


def save_knowledge_embeddings(
    embedding_model: str,
    vectors_by_hash: dict[str, np.ndarray],
    database_path: Path = DATABASE_PATH,
) -> None:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        connection.executemany(
            """
            INSERT OR REPLACE INTO knowledge_embeddings
                (text_hash, embedding_model, embedding)
            VALUES (?, ?, ?)
            """,
            [
                (text_hash, embedding_model, vector.astype(np.float32).tobytes())
                for text_hash, vector in vectors_by_hash.items()
            ],
        )
