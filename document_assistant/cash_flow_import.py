"""Import transactions of the cash flow from a CSV file: read, map, check, preview, confirm, and roll back.

The steps, as the Import tab of the Cash flow page takes a person through them:

1. read_csv (cash_flow_csv.py) reads the uploaded bytes and refuses a
   malicious, malformed, or oversized file as a whole.
2. suggest_mapping (cash_flow_csv.py) proposes which column holds the
   date, the amount, the type, the description, the category, the
   counterparty, and the currency, from German and English column names.
   The person can change every choice.
3. preview_import interprets every row: German dates (17.11.2026,
   17.11.26) and ISO dates, German amounts (1.234,56, -1.234,56, 123,45-)
   or English ones (1,234.56), types in German or English, or the sign of
   the amount when there is no type column. Each row is then checked with
   the same rules as an entry by hand (cash_flow.cleaned_entries), and
   compared with the transactions already saved and with the rows before
   it, to find possible duplicates. Nothing is written.
4. The person corrects rows in the preview, leaves rows out, and decides
   for each possible duplicate. commit_import saves only after the person
   confirmed, and only if the file, the choices, and the saved data are
   still those of the preview (its token). Everything is saved in one
   database transaction, or nothing.
5. Every import is a batch with an ID; the batch keeps the file's name,
   size, and SHA-256, the mapping, and the counts, and each transaction is
   linked to its batch and to the line of the file it came from. Its
   history says the same.
6. rollback_import takes a whole batch back: its transactions are deleted
   the way a person deletes one, so each keeps its row and history and can
   be restored. A batch with a transaction that pays an invoice is
   refused until that payment is reversed.

Text cells that start like a spreadsheet formula (=, +, @, or - before a
letter) are refused, so an imported text cannot become a formula in an
export. Amounts are decimal numbers, never floats.
"""

import json
import uuid
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from pathlib import Path

from document_assistant import database
from document_assistant.app_log import log_event
from document_assistant.cash_flow import (
    BANK_ACCOUNT,
    DEFAULT_CURRENCY,
    DELETED,
    IMPORTED,
    INCOME,
    INTERNAL_TRANSFER,
    KIND_OF,
    LONGEST_NOTE,
    OPERATING_EXPENSE,
    OPERATING_INCOME,
    SIGNS,
    TEXT_TOO_LONG,
    TRANSFER_IN,
    TRANSFER_OUT,
    CashFlowError,
    Change,
    Transaction,
    business_workspace_id,
    cleaned_entries,
    insert_transaction,
    settled_by,
)
from document_assistant.cash_flow import _log as log_transaction
from document_assistant.cash_flow import _now as now_text
from document_assistant.cash_flow_assistant import CATEGORY_ALIASES, former_names, match_categories
from document_assistant.cash_flow_categories import Category, add_category, list_categories
from document_assistant.cash_flow_csv import (
    ACCOUNT,
    AMBIGUOUS_CATEGORY,
    AMOUNT,
    BAD_DECIMAL,
    BAD_HEADER_LINE,
    BAD_IMPORT_ACCOUNT,
    BAD_IMPORT_AMOUNT,
    BAD_IMPORT_DATE,
    BAD_IMPORT_TYPE,
    BOOKING_STATUS,
    CATEGORY,
    COUNTERPARTY,
    CURRENCY,
    DATE,
    DESCRIPTION,
    FORMULA,
    FUTURE_DATE,
    MAPPED_FIELDS,
    PLANNED_ROW,
    ROW_CELLS,
    SIGN_MISMATCH,
    TYPE,
    UNKNOWN_CATEGORY,
    ZERO_AMOUNT,
    CsvFile,
    check_headers,
    check_mapping,
    is_planned,
    looks_like_formula,
    name_key,
    parse_account,
    parse_import_amount,
    parse_import_date,
    parse_type,
    sha256_of,
)
from document_assistant.cash_flow_queries import Filter, find_transactions
from document_assistant.document_store import DATABASE_PATH, _connect, initialize_database, write_transaction

# A saved transaction this many days apart, with the same type, amount, and counterparty, may be the same one.
DUPLICATE_DAYS = 3
# Notes on a row that can be imported.
DEFAULT_CATEGORY_USED = "No category: {category} is used."
CATEGORY_LEFT_OUT = "Only income and expenses have a category; it is left out."
DUPLICATE_OF_SAVED = "Possibly already saved: transaction {id} of {date}, {amount}."
DUPLICATE_OF_ROW = "Same as line {line} of this file."
SAME_FILE = "This file was imported before, on {date} (import {batch}). Its rows are likely duplicates."
# Committing and rolling back.
CONFIRMATION_NEEDED = "Confirm that these rows are to be imported."
NOTHING_TO_IMPORT = "No row can be imported."
CHANGED_SINCE_PREVIEW = "The file, the choices, or the saved data changed since the preview. Check the preview again."
NO_SUCH_IMPORT = "This import is not in this workspace."
ALREADY_ROLLED_BACK = "This import was already rolled back."
IMPORT_PAYS_INVOICE = "A transaction of this import pays an invoice. Reverse that payment on the invoice first."
REASON_NEEDED = "Say why the import is rolled back."
IMPORT_PROBLEMS = (
    CONFIRMATION_NEEDED,
    NOTHING_TO_IMPORT,
    CHANGED_SINCE_PREVIEW,
    NO_SUCH_IMPORT,
    ALREADY_ROLLED_BACK,
    IMPORT_PAYS_INVOICE,
    REASON_NEEDED,
)
IMPORT_NOTES = (DEFAULT_CATEGORY_USED, CATEGORY_LEFT_OUT, DUPLICATE_OF_SAVED, DUPLICATE_OF_ROW, SAME_FILE)

# Row states of the preview.
READY = "ready"
PROBLEM = "problem"
DUPLICATE = "duplicate"
STATUS_LABELS = {READY: "Ready", PROBLEM: "Needs a correction", DUPLICATE: "Possible duplicate"}


@dataclass(frozen=True)
class ImportOptions:
    # "," for 1.234,56 (German), "." for 1,234.56.
    decimal: str = ","
    currency: str = DEFAULT_CURRENCY
    # Which non-empty line names the columns; lines above it (a bank's notes) are left out.
    header_line: int = 1
    # Rows dated after this day are not imported; None for the day of the preview.
    today: date | None = None
    # The account of the rows that name none (BANK_ACCOUNT, CASH_BOX); empty: the bank account.
    account: str = ""


@dataclass(frozen=True)
class Note:
    """A message of IMPORT_NOTES and its values, to be translated where it is shown."""

    message: str
    values: tuple[tuple[str, str], ...] = ()

    def text(self) -> str:
        return self.message.format(**dict(self.values))


@dataclass(frozen=True)
class PreviewRow:
    # The line of the file, counted as an editor counts it.
    line: int
    # The cells of the mapped columns, after the person's corrections.
    cells: dict[str, str]
    # What would be saved, by field name; empty where a problem stops it.
    entries: dict[str, str]
    # What is wrong, by field name ("" for the row): messages of ROW_PROBLEMS or cash_flow.PROBLEMS.
    problems: dict[str, str]
    notes: tuple[Note, ...] = ()
    duplicates: tuple[Note, ...] = ()
    corrected: bool = False
    sha256: str = ""

    @property
    def status(self) -> str:
        if self.problems:
            return PROBLEM
        return DUPLICATE if self.duplicates else READY


@dataclass(frozen=True)
class ImportPreview:
    file: CsvFile
    mapping: dict[str, str]
    options: ImportOptions
    rows: tuple[PreviewRow, ...]
    file_notes: tuple[Note, ...]
    # Stands for the file, the choices, the corrections, and the saved data: commit_import checks it.
    token: str

    def of_status(self, status: str) -> list[PreviewRow]:
        return [row for row in self.rows if row.status == status]


@dataclass(frozen=True)
class ImportBatch:
    batch_id: str
    filename: str
    sha256: str
    size_bytes: int
    encoding: str
    delimiter: str
    mapping: dict[str, str]
    rows_in_file: int
    imported: int
    left_out: int
    imported_at: str
    rolled_back_at: str | None = None
    rollback_note: str = ""

    @property
    def active(self) -> bool:
        return self.rolled_back_at is None


@dataclass(frozen=True)
class Choices:
    """What the person decided in the preview, by line of the file."""

    corrections: Mapping[int, Mapping[str, str]] = field(default_factory=dict)
    skipped: frozenset[int] = frozenset()
    # Possible duplicates the person wants imported all the same.
    keep_duplicates: frozenset[int] = frozenset()


def resolve_category(text: str, kind: str, database_path: Path = DATABASE_PATH) -> tuple[str, str]:
    """(category ID, "") for the category a cell names, or ("", the problem)."""
    wanted = name_key(text)
    categories = list_categories(kind, include_archived=True, database_path=database_path)
    earlier = former_names(database_path)
    exact = [
        category
        for category in categories
        if wanted
        in (
            name_key(category.category_id),
            name_key(category.name),
            *(name_key(name) for name in earlier.get(category.category_id, [])),
            *(CATEGORY_ALIASES.get(category.category_id, ()) if category.is_default else ()),
        )
    ]
    if len(exact) == 1:
        return exact[0].category_id, ""
    loose = exact or match_categories(text, kind, database_path)
    if len(loose) == 1:
        return loose[0].category_id, ""
    return "", AMBIGUOUS_CATEGORY if loose else UNKNOWN_CATEGORY


def _interpret(
    cells: dict[str, str],
    options: ImportOptions,
    connection: database.Connection,
    database_path: Path,
    signed: bool = True,
) -> tuple[dict[str, object], dict[str, str], list[Note]]:
    """What a row means: the entries to check, the problems found so far, and notes.

    signed says that the amounts of the file have a sign: then an internal
    transfer below 0 went out of its account and one above 0 came in.
    """
    problems: dict[str, str] = {}
    notes: list[Note] = []
    entries: dict[str, object] = {
        "description": cells.get(DESCRIPTION, ""),
        "counterparty": cells.get(COUNTERPARTY, ""),
        "currency": cells.get(CURRENCY, "") or options.currency,
    }
    for name in (DESCRIPTION, COUNTERPARTY, CATEGORY):
        if looks_like_formula(cells.get(name, "")):
            problems[name] = FORMULA
    day = parse_import_date(cells.get(DATE, ""))
    if day is None:
        problems[DATE] = BAD_IMPORT_DATE
    elif day > (options.today or date.today()):
        problems[DATE] = FUTURE_DATE
    if is_planned(cells.get(BOOKING_STATUS, "")):
        problems[BOOKING_STATUS] = PLANNED_ROW
    entries[DATE] = day or ""
    amount = parse_import_amount(cells.get(AMOUNT, ""), options.decimal)
    if amount is None:
        problems[AMOUNT] = BAD_IMPORT_AMOUNT
    elif amount == 0:
        problems[AMOUNT] = ZERO_AMOUNT
    written_type = cells.get(TYPE, "")
    kind = parse_type(written_type) if written_type else None
    if written_type and kind is None:
        problems[TYPE] = BAD_IMPORT_TYPE
    elif kind is None and amount:
        # No type: the sign says whether money came in or went out.
        kind = OPERATING_INCOME if amount > 0 else OPERATING_EXPENSE
    elif kind is not None and amount is not None and amount < 0 and SIGNS[kind] > 0:
        problems[AMOUNT] = SIGN_MISMATCH
    entries[TYPE] = kind or ""
    entries[AMOUNT] = abs(amount) if amount else ""
    written_account = cells.get(ACCOUNT, "")
    account = parse_account(written_account) if written_account else options.account
    if account is None:
        problems[ACCOUNT] = BAD_IMPORT_ACCOUNT
    entries["account"] = account or ""
    if kind == INTERNAL_TRANSFER and signed and amount:
        entries["transfer_direction"] = TRANSFER_IN if amount > 0 else TRANSFER_OUT
    category_kind = KIND_OF.get(kind or "")
    written_category = cells.get(CATEGORY, "")
    entries[CATEGORY] = ""
    if category_kind is None:
        if written_category:
            notes.append(Note(CATEGORY_LEFT_OUT))
    elif written_category and CATEGORY not in problems:
        found, problem = resolve_category(written_category, category_kind, database_path)
        if problem:
            problems[CATEGORY] = problem
        entries[CATEGORY] = found
    elif not written_category:
        default = "other_income" if category_kind == INCOME else "other_expense"
        entries[CATEGORY] = default
        name = next(
            (
                found.name
                for found in list_categories(category_kind, True, database_path)
                if found.category_id == default
            ),
            default,
        )
        notes.append(Note(DEFAULT_CATEGORY_USED, (("category", name),)))
    if not problems:
        try:
            cleaned = cleaned_entries(entries, connection)
            entries = dict(cleaned)
        except CashFlowError as error:
            problems.update(error.problems)
    return entries, problems, notes


def _same_party(first: str, second: str) -> bool:
    return bool(first.strip()) and name_key(first) == name_key(second)


def _duplicates(
    entries: dict[str, str], saved: Sequence[Transaction], earlier: dict[tuple, int]
) -> tuple[tuple[Note, ...], tuple]:
    day = date.fromisoformat(entries[DATE])
    amount = Decimal(entries[AMOUNT])
    # The same amount on the bank account and in the cash box is two movements: a transfer has both.
    # An imported row has no payment method: without an account it is on the bank account.
    account = entries.get("account") or BANK_ACCOUNT
    key = (
        entries[DATE],
        entries[TYPE],
        entries[AMOUNT],
        entries[CURRENCY],
        name_key(entries[COUNTERPARTY]),
        name_key(entries[DESCRIPTION]),
        account,
    )
    found: list[Note] = []
    if key in earlier:
        found.append(Note(DUPLICATE_OF_ROW, (("line", str(earlier[key])),)))
    for transaction in saved:
        if (
            transaction.transaction_type == entries[TYPE]
            and transaction.account_of == account
            and transaction.amount == amount
            and transaction.currency == entries[CURRENCY]
            and abs((transaction.transaction_date - day).days) <= DUPLICATE_DAYS
            and (
                transaction.transaction_date == day
                or _same_party(transaction.counterparty, entries[COUNTERPARTY])
                or _same_party(transaction.description, entries[DESCRIPTION])
            )
        ):
            found.append(
                Note(
                    DUPLICATE_OF_SAVED,
                    (
                        ("id", str(transaction.transaction_id)),
                        ("date", f"{transaction.transaction_date:%d.%m.%Y}"),
                        ("amount", f"{transaction.amount} {transaction.currency}"),
                    ),
                )
            )
    return tuple(found), key


def _data_state(connection: database.Connection) -> str:
    """What the saved data is now, as far as a preview depends on it."""
    parts = [
        connection.execute(
            "SELECT COUNT(*), COALESCE(MAX(updated_at), ''), COALESCE(MAX(transaction_id), 0) "
            "FROM cash_flow_transactions"
        ).fetchone(),
        connection.execute("SELECT COUNT(*), COALESCE(MAX(updated_at), '') FROM cash_flow_categories").fetchone(),
        connection.execute("SELECT COUNT(*), COALESCE(MAX(rolled_back_at), '') FROM cash_flow_imports").fetchone(),
    ]
    return json.dumps([list(part) for part in parts])


def _token(file: CsvFile, mapping: dict[str, str], options: ImportOptions, choices: Choices, state: str) -> str:
    chosen = {
        "corrections": {str(line): dict(values) for line, values in sorted(choices.corrections.items())},
        "skipped": sorted(choices.skipped),
        "keep": sorted(choices.keep_duplicates),
    }
    text = json.dumps([file.sha256, mapping, options.__dict__, chosen, state], sort_keys=True, default=str)
    return sha256_of(text.encode("utf-8"))[:24]


def preview_import(
    file: CsvFile,
    mapping: Mapping[str, str],
    options: ImportOptions | None = None,
    choices: Choices | None = None,
    database_path: Path = DATABASE_PATH,
) -> ImportPreview:
    """Every row as it would be imported, with its problems and possible duplicates. Writes nothing."""
    business_workspace_id(database_path)
    options = options or ImportOptions()
    choices = choices or Choices()
    if options.decimal not in (",", "."):
        raise CashFlowError({"decimal": BAD_DECIMAL})
    headers = file.headers(options.header_line)
    if not headers:
        raise CashFlowError({"header_line": BAD_HEADER_LINE})
    check_headers(headers)
    chosen = check_mapping(mapping, headers)
    positions = {name: headers.index(column) for name, column in chosen.items()}
    initialize_database(database_path)
    saved = find_transactions(Filter(), database_path)
    file_notes: list[Note] = []
    rows: list[PreviewRow] = []
    earlier: dict[tuple, int] = {}
    amounts = [
        parse_import_amount(cells[positions[AMOUNT]], options.decimal) if positions[AMOUNT] < len(cells) else None
        for _, cells in file.rows(options.header_line)
    ]
    # A file with no amount below 0 does not show which way its transfers went.
    signed = any(amount is not None and amount < 0 for amount in amounts)
    with closing(_connect(database_path)) as connection:
        state = _data_state(connection)
        before = connection.execute(
            "SELECT batch_id, imported_at FROM cash_flow_imports WHERE sha256 = ? AND rolled_back_at IS NULL",
            (file.sha256,),
        ).fetchone()
        if before:
            file_notes.append(Note(SAME_FILE, (("date", before[1][:10]), ("batch", before[0]))))
        for line, cells in file.rows(options.header_line):
            mapped = {name: cells[index] if index < len(cells) else "" for name, index in positions.items()}
            corrected = {name: str(value).strip() for name, value in choices.corrections.get(line, {}).items()}
            mapped |= {name: value for name, value in corrected.items() if name in MAPPED_FIELDS}
            row_hash = sha256_of("\x1f".join(cells).encode("utf-8"))
            problems: dict[str, str] = {}
            if len(cells) != len(headers) and not corrected:
                problems[""] = ROW_CELLS
            entries, found, notes = _interpret(mapped, options, connection, database_path, signed)
            problems |= found
            duplicates: tuple[Note, ...] = ()
            if not problems:
                duplicates, key = _duplicates({name: str(value) for name, value in entries.items()}, saved, earlier)
                earlier.setdefault(key, line)
            rows.append(
                PreviewRow(
                    line,
                    mapped,
                    {name: str(value) for name, value in entries.items()} if not problems else {},
                    problems,
                    tuple(notes),
                    duplicates,
                    bool(corrected),
                    row_hash,
                )
            )
    return ImportPreview(
        file, chosen, options, tuple(rows), tuple(file_notes), _token(file, chosen, options, choices, state)
    )


def _category_kind(cells: Mapping[str, str], options: ImportOptions) -> str:
    """INCOME or EXPENSE for the category of a row, by its type or else its sign; "" if it takes none."""
    written = cells.get(TYPE, "")
    kind = parse_type(written) if written else None
    if not written:
        amount = parse_import_amount(cells.get(AMOUNT, ""), options.decimal)
        if amount:
            kind = OPERATING_INCOME if amount > 0 else OPERATING_EXPENSE
    return KIND_OF.get(kind or "", "")


def missing_categories(preview: ImportPreview) -> list[tuple[str, str]]:
    """(kind, name) of each category the rows name that the workspace does not have, once each, in file order."""
    found: dict[tuple[str, str], tuple[str, str]] = {}
    for row in preview.rows:
        if row.problems.get(CATEGORY) != UNKNOWN_CATEGORY:
            continue
        kind, name = _category_kind(row.cells, preview.options), " ".join(row.cells.get(CATEGORY, "").split())
        if kind and name:
            found.setdefault((kind, name_key(name)), (kind, name))
    return list(found.values())


def add_missing_categories(preview: ImportPreview, database_path: Path = DATABASE_PATH) -> list[Category]:
    """Add the categories the file names and the workspace lacks (missing_categories), as the person asked.

    Raises CashFlowError for a name that cannot be a category; those added before it stay.
    """
    return [add_category(kind, name, database_path) for kind, name in missing_categories(preview)]


def rows_to_import(preview: ImportPreview, choices: Choices) -> list[PreviewRow]:
    """The rows that would be saved: without problems, not left out, and duplicates only if kept."""
    return [
        row
        for row in preview.rows
        if row.line not in choices.skipped
        and row.status != PROBLEM
        and (row.status == READY or row.line in choices.keep_duplicates)
    ]


def _batch(row: database.Row | tuple) -> ImportBatch:
    return ImportBatch(
        batch_id=row[0],
        filename=row[1],
        sha256=row[2],
        size_bytes=row[3],
        encoding=row[4],
        delimiter=row[5],
        mapping=json.loads(row[6]),
        rows_in_file=row[7],
        imported=row[8],
        left_out=row[9],
        imported_at=row[10],
        rolled_back_at=row[11],
        rollback_note=row[12],
    )


_BATCH_COLUMNS = (
    "batch_id, filename, sha256, size_bytes, encoding, delimiter, mapping, rows_in_file, imported, left_out, "
    "imported_at, rolled_back_at, rollback_note"
)


def commit_import(
    file: CsvFile,
    mapping: Mapping[str, str],
    options: ImportOptions,
    choices: Choices,
    token: str,
    confirmed: bool,
    database_path: Path = DATABASE_PATH,
) -> ImportBatch:
    """Save the rows of a preview the person confirmed, as one batch. Raises CashFlowError and saves nothing if
    it was not confirmed, if nothing can be imported, or if anything changed since the preview."""
    workspace_id = business_workspace_id(database_path)
    if not confirmed:
        raise CashFlowError({"": CONFIRMATION_NEEDED})
    preview = preview_import(file, mapping, options, choices, database_path)
    if preview.token != token:
        raise CashFlowError({"": CHANGED_SINCE_PREVIEW})
    chosen = rows_to_import(preview, choices)
    if not chosen:
        raise CashFlowError({"": NOTHING_TO_IMPORT})
    batch_id = f"imp-{uuid.uuid4().hex[:12]}"
    now = now_text()
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            f"INSERT INTO cash_flow_imports ({_BATCH_COLUMNS}) VALUES ({', '.join('?' for _ in range(13))})",
            (
                batch_id,
                file.filename,
                file.sha256,
                file.size_bytes,
                file.encoding,
                file.delimiter,
                json.dumps(preview.mapping, ensure_ascii=False, sort_keys=True),
                len(preview.rows),
                len(chosen),
                len(preview.rows) - len(chosen),
                now,
                None,
                "",
            ),
        )
        for row in chosen:
            note = f"Import {batch_id}: {file.filename}, line {row.line}"[:LONGEST_NOTE]
            transaction_id = insert_transaction(connection, workspace_id, dict(row.entries), note, IMPORTED)
            connection.execute(
                "INSERT INTO cash_flow_import_rows (batch_id, row_number, transaction_id, row_sha256) "
                "VALUES (?, ?, ?, ?)",
                (batch_id, row.line, transaction_id, row.sha256),
            )
    # The audit log names the batch and the counts only: no file name, cell, or amount.
    log_event("cash_flow_import", batch_id=batch_id, imported=len(chosen), left_out=len(preview.rows) - len(chosen))
    found = get_import(batch_id, database_path)
    assert found is not None
    return found


def list_imports(database_path: Path = DATABASE_PATH) -> list[ImportBatch]:
    """Every import of the open workspace, the latest first."""
    business_workspace_id(database_path)
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            f"SELECT {_BATCH_COLUMNS} FROM cash_flow_imports ORDER BY imported_at DESC, batch_id"
        ).fetchall()
    return [_batch(row) for row in rows]


def get_import(batch_id: str, database_path: Path = DATABASE_PATH) -> ImportBatch | None:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        row = connection.execute(
            f"SELECT {_BATCH_COLUMNS} FROM cash_flow_imports WHERE batch_id = ?", (batch_id,)
        ).fetchone()
    return _batch(row) if row else None


def imported_rows(batch_id: str, database_path: Path = DATABASE_PATH) -> list[tuple[int, int]]:
    """(line of the file, transaction ID) of every transaction of an import."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            "SELECT row_number, transaction_id FROM cash_flow_import_rows WHERE batch_id = ? ORDER BY row_number",
            (batch_id,),
        ).fetchall()
    return [(int(line), int(transaction_id)) for line, transaction_id in rows]


def import_sources(database_path: Path = DATABASE_PATH) -> dict[int, tuple[str, str, int]]:
    """Where each imported transaction came from: (batch ID, file name, line), by transaction ID."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            """
            SELECT link.transaction_id, link.batch_id, imports.filename, link.row_number
            FROM cash_flow_import_rows AS link JOIN cash_flow_imports AS imports ON imports.batch_id = link.batch_id
            """
        ).fetchall()
    return {int(row[0]): (row[1], row[2], int(row[3])) for row in rows}


def rollback_import(batch_id: str, note: str, database_path: Path = DATABASE_PATH) -> int:
    """Take back an import: delete its transactions that still count; return how many. Raises CashFlowError."""
    business_workspace_id(database_path)
    reason = " ".join(str(note).split())
    if not reason:
        raise CashFlowError({"note": REASON_NEEDED})
    if len(reason) > LONGEST_NOTE - 40:
        raise CashFlowError({"note": TEXT_TOO_LONG})
    batch = get_import(batch_id, database_path)
    if batch is None:
        raise CashFlowError({"": NO_SUCH_IMPORT})
    if not batch.active:
        raise CashFlowError({"": ALREADY_ROLLED_BACK})
    now = now_text()
    taken_back = 0
    linked = [transaction_id for _, transaction_id in imported_rows(batch_id, database_path)]
    with write_transaction(database_path) as connection:
        # Checked again under the write lock: another tab may have rolled it back,
        # or linked one of its transactions to an invoice, since the checks above.
        rolled_back = connection.execute("SELECT rolled_back_at FROM cash_flow_imports WHERE batch_id = ?", (batch_id,))
        if rolled_back.fetchone()[0]:
            raise CashFlowError({"": ALREADY_ROLLED_BACK})
        if any(settled_by(connection, transaction_id) for transaction_id in linked):
            raise CashFlowError({"": IMPORT_PAYS_INVOICE})
        for transaction_id in linked:
            changed = connection.execute(
                """
                UPDATE cash_flow_transactions SET deleted_at = ?, updated_at = ?
                WHERE transaction_id = ? AND deleted_at IS NULL
                """,
                (now, now, transaction_id),
            ).rowcount
            if changed:
                taken_back += 1
                log_transaction(
                    connection,
                    transaction_id,
                    [Change(now, DELETED, "", "", f"Import {batch_id} rolled back: {reason}")],
                )
        connection.execute(
            "UPDATE cash_flow_imports SET rolled_back_at = ?, rollback_note = ? WHERE batch_id = ?",
            (now, reason, batch_id),
        )
    # Without the reason: it is the person's own text.
    log_event("cash_flow_import_rolled_back", batch_id=batch_id, deleted=taken_back)
    return taken_back
