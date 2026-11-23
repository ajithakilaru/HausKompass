"""All of an account's data: download it, or delete the account.

Everything HausKompass keeps about an account is in one folder: its
encrypted database (documents, details, conversations, calendar, tax
items, memories, usage, tool settings). The download is a zip of all of it
in readable form; deleting the account removes the folder.

Two things are kept on purpose, and say so on the page:
- today's number of AI requests, under the account's anonymous folder name,
  until the day is over, so deleting an account cannot reset the daily
  limit (usage_limit.py);
- traces in Langfuse, if whoever runs the app switched tracing on: they hold
  masked text under a hash of the account and are deleted there.
"""

import io
import json
import shutil
import time
import zipfile
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

from document_assistant import document_store
from document_assistant.calendar_store import calendar_ics, list_calendar_events
from document_assistant.conversation_store import (
    conversation_json,
    conversation_markdown,
    list_conversations,
)
from document_assistant.document_search import _cached_saved_document_text
from document_assistant.document_store import (
    DATABASE_PATH,
    _connect,
    get_document,
    initialize_database,
    list_documents,
    resolve_database_path,
)
from document_assistant.tax_deductions import claims_csv
from document_assistant.tax_store import ACCEPTED, list_tax_claims

# Search data computed from the letters; it holds no fact the letters do not.
_DERIVED_TABLES = {"document_chunks", "knowledge_embeddings"}
# Where today's AI requests of deleted accounts are kept until the day ends.
CARRYOVER_NAME = "deleted_accounts_usage.json"

README = """HausKompass – all data of your account

Exported on {exported}.

documents/        Your saved letters as PDF files, and for each the summary,
                  category, and the details the app read from it (.json).
conversations/    Every saved conversation, as Markdown to read and as JSON.
calendar.ics      Your deadlines and reminders, for any calendar app.
tax-deductions-<year>.csv   The cost items you accepted, per tax year.
memories.txt      What the assistant remembers about you.
database/         Every table of your account's database as JSON, so nothing
                  is left out. The search index (vectors computed from your
                  letters) is not included: it is rebuilt from the letters.

These files contain your real names, addresses, and numbers, and they are
not encrypted. Keep them somewhere safe.
"""


@dataclass(frozen=True)
class AccountSummary:
    documents: int
    conversations: int
    deadlines: int
    tax_items: int
    memories: int


def _safe_name(name: str) -> str:
    """A file name that works on every system."""
    cleaned = "".join(character if character.isalnum() or character in "._- " else "_" for character in name)
    return cleaned.strip() or "file"


def _table_rows(database_path: Path) -> dict[str, list[dict]]:
    """Every row of every table, with bytes replaced by a note."""
    initialize_database(database_path)
    tables: dict[str, list[dict]] = {}
    with closing(_connect(database_path)) as connection:
        names = [
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
            ).fetchall()
            if not row[0].startswith("sqlite_")
        ]
        for name in names:
            if name in _DERIVED_TABLES:
                continue
            rows = []
            for row in connection.execute(f'SELECT * FROM "{name}"').fetchall():
                record = {}
                # A database row yields its values, not its column names.
                for key in row.keys():  # noqa: SIM118
                    value = row[key]
                    if isinstance(value, bytes | memoryview):
                        value = (
                            "see the file in documents/"
                            if key == "pdf_bytes"
                            else f"({len(value)} bytes of binary data)"
                        )
                    record[key] = value
                rows.append(record)
            tables[name] = rows
    return tables


def account_summary(database_path: Path = DATABASE_PATH) -> AccountSummary:
    """How much the account holds, for the page."""
    tables = _table_rows(database_path)
    return AccountSummary(
        documents=len(tables.get("documents", [])),
        conversations=len(tables.get("conversations", [])),
        deadlines=len(tables.get("calendar_events", [])),
        tax_items=len(tables.get("tax_claims", [])),
        memories=len(tables.get("memories", [])),
    )


def export_account(database_path: Path = DATABASE_PATH, now: datetime | None = None) -> bytes:
    """All of the account's data as a zip, in readable files."""
    now = now or datetime.now(UTC)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("README.txt", README.format(exported=now.strftime("%Y-%m-%d %H:%M UTC")))

        used_names: set[str] = set()
        for record in list_documents(database_path):
            document = get_document(record.document_id, database_path)
            if document is None:
                continue
            name = _safe_name(Path(document.filename).stem)
            # Two letters may share a name.
            while name in used_names:
                name += "_"
            used_names.add(name)
            archive.writestr(f"documents/{name}.pdf", document.pdf_bytes)
            archive.writestr(
                f"documents/{name}.details.json",
                json.dumps(
                    {
                        "filename": document.filename,
                        "category": document.category,
                        "saved_at": document.saved_at,
                        "summary": document.summary,
                        "details": json.loads(document.extraction_json)
                        if document.extraction_json
                        else None,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
            )

        for number, conversation in enumerate(list_conversations(database_path), start=1):
            base = f"conversations/{conversation.created_at[:10]}-{number:03d}-{_safe_name(conversation.title)[:40]}"
            archive.writestr(f"{base}.md", conversation_markdown(conversation))
            archive.writestr(f"{base}.json", conversation_json(conversation))

        events = list_calendar_events(database_path)
        if events:
            archive.writestr("calendar.ics", calendar_ics(events))

        # The accepted items per tax year, as on the Tax deductions page. Every
        # item, also an undated, suggested, or rejected one, is in database/.
        claims_by_year = defaultdict(list)
        for claim in list_tax_claims(database_path):
            if claim.tax_year is not None and claim.status == ACCEPTED:
                claims_by_year[claim.tax_year].append(claim)
        for year, claims in sorted(claims_by_year.items()):
            archive.writestr(f"tax-deductions-{year}.csv", claims_csv(claims, year).encode("utf-8-sig"))

        tables = _table_rows(database_path)
        memories = [json.loads(row["value_json"]).get("text", "") for row in tables.get("memories", [])]
        if memories:
            archive.writestr("memories.txt", "\n".join(f"- {text}" for text in memories) + "\n")
        for name, rows in tables.items():
            archive.writestr(
                f"database/{name}.json", json.dumps(rows, ensure_ascii=False, indent=2, default=str)
            )
    return buffer.getvalue()


def _carryover_path() -> Path:
    return document_store.USERS_DIRECTORY.parent / CARRYOVER_NAME


def carried_over_requests(account: str | None, today: date | None = None) -> int:
    """Today's AI requests of a deleted account with this folder name."""
    if not account:
        return 0
    try:
        saved = json.loads(_carryover_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    entry = saved.get(account) if isinstance(saved, dict) else None
    day = (today or date.today()).isoformat()
    if not isinstance(entry, dict) or entry.get("day") != day:
        return 0
    return int(entry.get("requests", 0))


def _carry_over(account: str, requests: int, today: date) -> None:
    """Keep today's count of a deleted account until the day is over."""
    path = _carryover_path()
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            saved = {}
    except (OSError, ValueError):
        saved = {}
    day = today.isoformat()
    # Older days are no longer needed.
    saved = {key: value for key, value in saved.items() if isinstance(value, dict) and value.get("day") == day}
    previous = saved.get(account, {}).get("requests", 0)
    saved[account] = {"day": day, "requests": previous + requests}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, indent=2), encoding="utf-8")


class AccountDeletionError(RuntimeError):
    """The account's data could not be removed."""


def delete_account(database_path: Path = DATABASE_PATH, today: date | None = None) -> None:
    """Delete the signed-in account's folder, with every piece of its data.

    Only a folder directly inside the accounts' directory can be deleted, so
    no other data can be removed by mistake.
    """
    today = today or date.today()
    database_file = resolve_database_path(database_path)
    folder = database_file.parent
    users = document_store.USERS_DIRECTORY.resolve()
    if folder.resolve().parent != users or not folder.name:
        raise AccountDeletionError("Only an account's own folder can be deleted.")
    if not folder.exists():
        return
    from document_assistant.usage_limit import requests_today

    # Kept, so deleting the account does not reset the daily limit.
    used = requests_today(database_file, today)
    if used:
        _carry_over(folder.name, used, today)
    # Letter texts read from this account stay in memory otherwise.
    _cached_saved_document_text.cache_clear()
    for attempt in range(5):
        try:
            shutil.rmtree(folder)
            return
        except PermissionError as error:
            # On Windows a file may still be open for a moment.
            if attempt == 4:
                raise AccountDeletionError(f"The account's files could not be removed: {error}") from error
            time.sleep(0.5)
