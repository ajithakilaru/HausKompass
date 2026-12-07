import hashlib
import re
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from document_assistant import database
from document_assistant.schema_steps import (
    add_business_documents as _add_business_documents,
)
from document_assistant.schema_steps import (
    add_business_events as _add_business_events,
)
from document_assistant.schema_steps import (
    add_business_profile as _add_business_profile,
)
from document_assistant.schema_steps import (
    add_calendar_repeats as _add_calendar_repeats,
)
from document_assistant.schema_steps import (
    add_cash_flow as _add_cash_flow,
)
from document_assistant.schema_steps import (
    add_cash_flow_accounts as _add_cash_flow_accounts,
)
from document_assistant.schema_steps import (
    add_cash_flow_imports as _add_cash_flow_imports,
)
from document_assistant.schema_steps import (
    add_cash_flow_planning as _add_cash_flow_planning,
)
from document_assistant.schema_steps import (
    add_contracts as _add_contracts,
)
from document_assistant.schema_steps import (
    add_document_texts as _add_document_texts,
)
from document_assistant.schema_steps import (
    add_invoice_settlements as _add_invoice_settlements,
)
from document_assistant.schema_steps import (
    add_invoices as _add_invoices,
)
from document_assistant.schema_steps import (
    add_workspace_settings as _add_workspace_settings,
)
from document_assistant.schema_steps import (
    create_tables as _create_tables,
)

# The default location. In the web app it is not opened itself: every account
# gets its own database file, and every business workspace of an account
# another one, found with resolve_database_path().
DATABASE_PATH = Path(__file__).resolve().parent.parent / "data" / "documents.db"
USERS_DIRECTORY = DATABASE_PATH.parent / "users"
# The one account everybody who uses the demo shares.
DEMO_USER_ID = "local-demo|demo"

# Tells which account is signed in. The web app registers one; scripts such as
# the evaluation CLI register none and keep using DATABASE_PATH directly.
_user_id_provider: Callable[[], str | None] | None = None
# The folder inside an account's folder that holds its business workspaces,
# each in a folder named by its ID with a database of its own.
WORKSPACES_FOLDER = "workspaces"
# IDs are made by the app (workspaces.py). Anything else is refused, so an
# ID can never name a path outside the account's folder.
_WORKSPACE_ID = re.compile(r"[0-9a-f]{16}")
# Tells which workspace of the signed-in account is open; None, or no
# provider, is the Personal workspace.
_workspace_provider: Callable[[], str | None] | None = None


class NotSignedInError(RuntimeError):
    """Raised when account data is requested without a signed-in account."""


class WorkspaceAccessError(RuntimeError):
    """Raised when a workspace is asked for that is not the signed-in account's."""


def set_user_id_provider(provider: Callable[[], str | None] | None) -> None:
    global _user_id_provider
    _user_id_provider = provider


def set_workspace_provider(provider: Callable[[], str | None] | None) -> None:
    global _workspace_provider
    _workspace_provider = provider


def open_workspace_id() -> str | None:
    """The business workspace this session has open; None for Personal."""
    return _workspace_provider() if _workspace_provider is not None else None


def user_database_path(user_id: str) -> Path:
    """The database file of one account, named by a hash of its identity."""
    digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:32]
    return USERS_DIRECTORY / digest / "documents.db"


def workspace_database_path(user_id: str, workspace_id: str | None) -> Path:
    """The database file of one workspace of an account; None is Personal.

    The file is always inside the folder of the account given, whatever
    the ID says: an ID can open nothing of another account.
    """
    personal = user_database_path(user_id)
    if workspace_id is None:
        return personal
    if not isinstance(workspace_id, str) or not _WORKSPACE_ID.fullmatch(workspace_id):
        raise WorkspaceAccessError("This is not a workspace of your account.")
    return personal.parent / WORKSPACES_FOLDER / workspace_id / "documents.db"


def resolve_database_path(database_path: Path) -> Path:
    """Map the default database to the open workspace of the signed-in account.

    Any other path (tests, the evaluation library) is used as given. Once a
    provider is registered, the shared default is never opened: without a
    signed-in account this raises instead of falling back to shared data.
    A workspace the account does not have raises too; it is never created
    here and never replaced by another one.
    """
    if database_path != DATABASE_PATH or _user_id_provider is None:
        return database_path
    user_id = _user_id_provider()
    if not user_id:
        raise NotSignedInError("Sign in to access your documents.")
    workspace_id = _workspace_provider() if _workspace_provider is not None else None
    path = workspace_database_path(user_id, workspace_id)
    # A workspace exists once the app made its folder (workspaces.py).
    if workspace_id is not None and not path.parent.is_dir():
        raise WorkspaceAccessError("This is not a workspace of your account.")
    return path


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


def _workspace_of(database_path: Path) -> tuple[str, str] | None:
    """The account folder and the ID of a business workspace's database file."""
    folder = database_path.parent
    if (
        folder.parent.name == WORKSPACES_FOLDER
        and folder.parent.parent.parent == USERS_DIRECTORY
        and _WORKSPACE_ID.fullmatch(folder.name)
    ):
        return folder.parent.parent.name, folder.name
    return None


def account_of(database_path: Path) -> str | None:
    """The account folder a database file belongs to; None for any other file.

    The databases of an account's business workspaces belong to it too.
    """
    if database_path.parent.parent == USERS_DIRECTORY:
        return database_path.parent.name
    workspace = _workspace_of(database_path)
    return workspace[0] if workspace else None


def key_name_of(database_path: Path) -> str | None:
    """What the key of a database file is derived from; None for the master key.

    A business workspace has a key of its own, so the key of one
    workspace opens neither Personal nor another workspace.
    """
    workspace = _workspace_of(database_path)
    if workspace:
        return f"{workspace[0]}/{workspace[1]}"
    return account_of(database_path)


def account_databases(database_path: Path) -> list[Path]:
    """Every database file of the account a file belongs to, Personal first.

    A file that belongs to no account is the only one of its kind.
    """
    account = account_of(database_path)
    if account is None:
        return [database_path]
    folder = USERS_DIRECTORY / account
    workspaces = sorted(path for path in (folder / WORKSPACES_FOLDER).glob("*/documents.db") if _workspace_of(path))
    return [folder / "documents.db", *workspaces]


def _connect(database_path: Path) -> database.Connection:
    database_path = resolve_database_path(database_path)
    database_path.parent.mkdir(parents=True, exist_ok=True)
    # Encrypted at rest, an account's database with the account's own key.
    # Databases from earlier versions are converted on first open.
    return database.connect(database_path, key_name_of(database_path))


class SchemaVersionError(database.Error):
    """The database was written by a newer version of the app."""


# The steps that bring a database up to date, in order. A database stores
# how many of them it has had (SQLite's user_version); only the later ones
# are run on it.
#
# To change the schema, append a function here that takes the connection
# and makes the change (ALTER TABLE, a new table, moving data). Never edit
# or reorder a step that has been released: databases that have had it
# will not run it again. A step runs in one transaction together with the
# new version number, so a step that fails leaves the database as it was.
_MIGRATIONS: tuple[Callable[[database.Connection], None], ...] = (
    _create_tables,
    _add_workspace_settings,
    _add_business_profile,
    _add_business_documents,
    _add_invoices,
    _add_business_events,
    _add_contracts,
    _add_cash_flow,
    _add_cash_flow_planning,
    _add_invoice_settlements,
    _add_cash_flow_imports,
    _add_document_texts,
    _add_calendar_repeats,
    _add_cash_flow_accounts,
)
SCHEMA_VERSION = len(_MIGRATIONS)


def _schema_version(connection: database.Connection) -> int:
    return connection.execute("PRAGMA user_version").fetchone()[0]


def initialize_database(database_path: Path = DATABASE_PATH) -> None:
    """Bring the database's tables up to this version of the app.

    Called before every use; on a database that is up to date it only
    reads the version number.
    """
    with closing(_connect(database_path)) as connection:
        migrate(connection, _MIGRATIONS)


def migrate(
    connection: database.Connection,
    migrations: Sequence[Callable[[database.Connection], None]],
) -> None:
    """Run the migrations the database has not had yet."""
    latest = len(migrations)
    version = _schema_version(connection)
    if version == latest:
        return
    if version > latest:
        # Its tables may have changed in ways this version does not know.
        raise SchemaVersionError(
            f"This database has schema version {version}, but this version of "
            f"the app knows only version {latest}. Update the app; the data "
            "was not changed."
        )
    while True:
        # One writer at a time: a second session waits here and then finds
        # the step already done.
        connection.execute("BEGIN IMMEDIATE")
        try:
            version = _schema_version(connection)
            if version >= latest:
                connection.execute("COMMIT")
                return
            migrations[version](connection)
            connection.execute(f"PRAGMA user_version = {version + 1}")
            connection.execute("COMMIT")
        except BaseException:
            connection.execute("ROLLBACK")
            raise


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
        for derived in ("document_chunks", "document_texts"):
            connection.execute(f"DELETE FROM {derived} WHERE document_id = ?", (document_id,))
        cursor = connection.execute(
            "DELETE FROM documents WHERE document_id = ?",
            (document_id,),
        )
    return cursor.rowcount == 1


def load_document_text(document_id: str, database_path: Path = DATABASE_PATH) -> tuple[str, bool] | None:
    """The text read from a saved document and whether it was unreadable.

    None when it was not read yet. Reads no PDF.
    """
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        row = connection.execute(
            "SELECT text, unreadable FROM document_texts WHERE document_id = ?", (document_id,)
        ).fetchone()
    return None if row is None else (row["text"], bool(row["unreadable"]))


def save_document_text(
    document_id: str, text: str, unreadable: bool = False, database_path: Path = DATABASE_PATH
) -> None:
    """Keep the text read from a saved document, or that none could be read."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        # Only for a document that is still there: it may have been deleted
        # while its text was being read.
        connection.execute(
            """
            INSERT OR REPLACE INTO document_texts (document_id, text, unreadable)
            SELECT document_id, ?, ? FROM documents WHERE document_id = ?
            """,
            (text, int(unreadable), document_id),
        )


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


def document_chunk_counts(
    embedding_model: str,
    database_path: Path = DATABASE_PATH,
) -> tuple[tuple[str, int], ...]:
    """Which documents have embeddings from embedding_model, and how many.

    Read from an index alone, so it is cheap. A document's ID is a hash of
    its content, so two libraries with the same counts hold the same
    vectors: this tells whether vectors loaded earlier are still current.
    """
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            """
            SELECT document_id, count(*) FROM document_chunks
            WHERE embedding_model = ?
            GROUP BY document_id ORDER BY document_id
            """,
            (embedding_model,),
        ).fetchall()
    return tuple((row[0], row[1]) for row in rows)


def load_document_embeddings(
    embedding_model: str,
    database_path: Path = DATABASE_PATH,
) -> tuple[list[str], np.ndarray]:
    """Return each chunk's document ID and the matrix of chunk embeddings.

    The chunks of a document follow each other in chunk order.
    """
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            """
            SELECT document_id, embedding FROM document_chunks
            WHERE embedding_model = ?
            ORDER BY rowid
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
