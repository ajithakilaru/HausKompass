"""The workspaces of an account: Personal, and the business workspaces it added.

Every account has one Personal workspace: the account's database as it
always was. A business workspace is a folder inside the account's folder
with an encrypted database of its own, so nothing saved in one workspace
(letters, their search vectors, deadlines, conversations, memories) can be
read from another: there is no query that spans two files.

Which workspaces an account has is not a list that could disagree with the
files: it is the folders themselves. A workspace keeps its own name in its
own database. The Personal database keeps whether the account has chosen
how to use the app and which workspace it had open last.

Who may open a workspace is decided here and in document_store.py, never by
what a browser sends: a workspace is looked for only inside the folder of
the signed-in account.
"""

import secrets
import shutil
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from document_assistant.document_store import (
    WorkspaceAccessError,
    _connect,
    initialize_database,
    user_database_path,
    workspace_database_path,
)

PERSONAL = "personal"
BUSINESS = "business"
# Each one is a database on the server's disk.
MOST_BUSINESS_WORKSPACES = 5
LONGEST_NAME = 60

_ONBOARDED = "onboarded"
_OPEN_WORKSPACE = "open_workspace"
_KIND = "kind"
_NAME = "name"
_CREATED_AT = "created_at"


# Why a workspace could not be added.
NO_NAME = "no name"
LONG_NAME = "long name"
SAME_NAME = "same name"
TOO_MANY = "too many"


class WorkspaceError(ValueError):
    """A workspace could not be added; reason is one of the constants above."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class Workspace:
    # None is the Personal workspace.
    workspace_id: str | None
    kind: str
    # The name the account gave a business workspace; empty for Personal.
    name: str
    created_at: str = ""

    @property
    def is_business(self) -> bool:
        return self.kind == BUSINESS


PERSONAL_WORKSPACE = Workspace(None, PERSONAL, "")


def _settings(database_path: Path) -> dict[str, str]:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute("SELECT name, value FROM workspace_settings").fetchall()
    return {row["name"]: row["value"] for row in rows}


def _save_settings(database_path: Path, settings: dict[str, str]) -> None:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        connection.executemany(
            """
            INSERT INTO workspace_settings (name, value) VALUES (?, ?)
            ON CONFLICT (name) DO UPDATE SET value = excluded.value
            """,
            list(settings.items()),
        )


def _business_folder(user_id: str) -> Path:
    # The parent of any business workspace's folder.
    return workspace_database_path(user_id, "0" * 16).parent.parent


def _read_workspace(user_id: str, workspace_id: str) -> Workspace | None:
    """A business workspace of the account, or None when it has none with this ID."""
    path = workspace_database_path(user_id, workspace_id)
    if not path.is_file():
        return None
    settings = _settings(path)
    # A folder whose creation was interrupted has no name and is no workspace.
    if settings.get(_KIND) != BUSINESS or not settings.get(_NAME):
        return None
    return Workspace(workspace_id, BUSINESS, settings[_NAME], settings.get(_CREATED_AT, ""))


def list_business_workspaces(user_id: str) -> list[Workspace]:
    """The account's business workspaces, the oldest first."""
    folder = _business_folder(user_id)
    if not folder.is_dir():
        return []
    workspaces = []
    for entry in folder.iterdir():
        try:
            workspace = _read_workspace(user_id, entry.name)
        except WorkspaceAccessError:
            # Not a folder the app made.
            continue
        if workspace:
            workspaces.append(workspace)
    return sorted(workspaces, key=lambda workspace: (workspace.created_at, workspace.workspace_id))


def list_workspaces(user_id: str) -> list[Workspace]:
    """Personal, which every account has, and then its business workspaces."""
    return [PERSONAL_WORKSPACE, *list_business_workspaces(user_id)]


def workspace_of_account(user_id: str, workspace_id: str | None) -> Workspace:
    """The account's workspace with this ID; raises unless the account has it.

    This is the check before a workspace is opened. The ID may come from
    anywhere; only a workspace inside this account's own folder is found.
    """
    if workspace_id is None:
        return PERSONAL_WORKSPACE
    workspace = _read_workspace(user_id, workspace_id)
    if workspace is None:
        raise WorkspaceAccessError("This is not a workspace of your account.")
    return workspace


def clean_name(name: str) -> str:
    """A workspace name as it is stored: one line, without spaces around it."""
    cleaned = " ".join(name.split())
    if not cleaned:
        raise WorkspaceError(NO_NAME, "Give the workspace a name.")
    if len(cleaned) > LONGEST_NAME:
        raise WorkspaceError(LONG_NAME, f"The name can have at most {LONGEST_NAME} characters.")
    return cleaned


def create_business_workspace(
    user_id: str, name: str, now: datetime | None = None
) -> Workspace:
    """Add an empty business workspace to the account."""
    cleaned = clean_name(name)
    existing = list_business_workspaces(user_id)
    if len(existing) >= MOST_BUSINESS_WORKSPACES:
        raise WorkspaceError(
            TOO_MANY,
            f"An account can have at most {MOST_BUSINESS_WORKSPACES} business workspaces."
        )
    if any(workspace.name.casefold() == cleaned.casefold() for workspace in existing):
        raise WorkspaceError(SAME_NAME, "You already have a workspace with this name.")
    workspace_id = secrets.token_hex(8)
    path = workspace_database_path(user_id, workspace_id)
    created_at = (now or datetime.now(UTC)).isoformat(timespec="seconds")
    try:
        path.parent.mkdir(parents=True)
        _save_settings(path, {_KIND: BUSINESS, _NAME: cleaned, _CREATED_AT: created_at})
    except BaseException:
        # Nothing half-made is left behind.
        shutil.rmtree(path.parent, ignore_errors=True)
        raise
    return Workspace(workspace_id, BUSINESS, cleaned, created_at)


def is_onboarded(user_id: str) -> bool:
    """Whether the account has chosen how to use the app, or used it before."""
    return _settings(user_database_path(user_id)).get(_ONBOARDED) == "1"


def complete_onboarding(user_id: str) -> None:
    _save_settings(user_database_path(user_id), {_ONBOARDED: "1"})


def remember_open_workspace(user_id: str, workspace_id: str | None) -> None:
    """Keep which workspace the account has open, for its next visit.

    Kept in the account's encrypted Personal database, not in the browser.
    """
    workspace_of_account(user_id, workspace_id)
    _save_settings(user_database_path(user_id), {_OPEN_WORKSPACE: workspace_id or ""})


def remembered_workspace(user_id: str) -> Workspace:
    """The workspace the account had open last; Personal when it is gone."""
    workspace_id = _settings(user_database_path(user_id)).get(_OPEN_WORKSPACE) or None
    try:
        return workspace_of_account(user_id, workspace_id)
    except WorkspaceAccessError:
        return PERSONAL_WORKSPACE


def workspace_name(database_path: Path) -> str:
    """The name a business workspace's database carries; empty for any other."""
    return _settings(database_path).get(_NAME, "")
