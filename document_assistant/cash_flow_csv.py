"""Read a CSV file of transactions and interpret its cells: the first half of an import (cash_flow_import.py).

read_csv refuses a file as a whole if it is not a CSV text file (wrong
extension, binary content, HTML or XML, control characters), too large,
or malformed: more than MAX_FILE_BYTES, MAX_ROWS rows, MAX_COLUMNS
columns, or a cell longer than MAX_CELL; quoting that does not close.
The encoding is UTF-8 (with or without BOM) or Windows-1252, as German
banking and spreadsheet programs write it; the separator is found in the
first line (semicolon, comma, tab, or bar).

suggest_mapping proposes which column holds which field from German and
English column names. parse_import_date, parse_import_amount, and
parse_type read German and English dates, amounts, and types. Nothing
here reads or writes the database.
"""

import csv
import hashlib
import io
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

from document_assistant.cash_flow import (
    ACCOUNT_LABELS,
    BANK_ACCOUNT,
    CASH_BOX,
    OPERATING_EXPENSE,
    OPERATING_INCOME,
    TYPE_LABELS,
    CashFlowError,
)

MAX_FILE_BYTES = 2_000_000
MAX_ROWS = 5_000
MAX_COLUMNS = 40
MAX_CELL = 500
SUFFIXES = (".csv", ".txt")
DELIMITERS = (";", ",", "\t", "|")
# What starts a file that is not text: PDF, ZIP (also XLSX), old Office files, executables, images.
_BINARY_STARTS = (b"%PDF", b"PK\x03\x04", b"\xd0\xcf\x11\xe0", b"MZ", b"\x7fELF", b"\x89PNG", b"\xff\xd8\xff", b"GIF8")

# The fields a column can be mapped to, in the order offered. In English; translated where they are shown.
DATE, AMOUNT, TYPE, DESCRIPTION, CATEGORY, COUNTERPARTY, CURRENCY, BOOKING_STATUS, ACCOUNT = (
    "transaction_date",
    "amount",
    "transaction_type",
    "description",
    "category",
    "counterparty",
    "currency",
    # Whether the row was paid or is only planned ("actual", "planned", "vorgemerkt"); optional.
    "booking_status",
    # Which account the money moved on: the bank account or the cash box; optional.
    "account",
)
MAPPED_FIELDS = {
    DATE: "Date",
    AMOUNT: "Amount",
    TYPE: "Type",
    DESCRIPTION: "Description",
    CATEGORY: "Category",
    COUNTERPARTY: "Counterparty",
    CURRENCY: "Currency",
    BOOKING_STATUS: "Status",
    ACCOUNT: "Account",
}
REQUIRED = (DATE, AMOUNT)
# Column names that hold a field, in German and English, the likeliest first.
_COLUMN_NAMES = {
    DATE: ("datum", "buchungstag", "buchungsdatum", "date", "transaction date", "valuta", "wertstellung"),
    # A column with the sign first: it tells which way an internal transfer went.
    AMOUNT: (
        "signed amount",
        "signed amount eur",
        "betrag",
        "amount",
        "betrag (eur)",
        "betrag eur",
        "umsatz",
        "summe",
        "wert",
    ),
    TYPE: ("typ", "type", "art", "buchungsart", "transaction type"),
    DESCRIPTION: ("verwendungszweck", "beschreibung", "description", "zweck", "memo", "text", "buchungstext"),
    CATEGORY: ("kategorie", "category"),
    COUNTERPARTY: (
        "gegenpartei",
        "counterparty",
        "empfänger",
        "zahlungsempfänger",
        "auftraggeber",
        "begünstigter",
        "auftraggeber / begünstigter",
        "payee",
        "name",
    ),
    CURRENCY: ("währung", "waehrung", "currency"),
    BOOKING_STATUS: ("status", "buchungsstatus", "state", "zustand"),
    ACCOUNT: ("account", "kontoart", "konto art", "account type", "kasse oder bank"),
}
# Fields whose column is only suggested by its whole name: "Account number" or "Konto" holds an IBAN.
_WHOLE_NAME_ONLY = (ACCOUNT,)
# Accounts written in German or English.
_ACCOUNT_WORDS = {
    BANK_ACCOUNT: ("bank", "bankkonto", "girokonto", "geschäftskonto", "geschaeftskonto", "bank account", "checking"),
    CASH_BOX: ("cash", "kasse", "bar", "barkasse", "handkasse", "kassenbuch", "cash box", "petty cash"),
}
# Words of a status cell that say the row is not paid yet.
PLANNED_WORDS = (
    "planned",
    "plan",
    "geplant",
    "forecast",
    "prognose",
    "budget",
    "scheduled",
    "pending",
    "vorgemerkt",
    "umsatz vorgemerkt",
    "offen",
)
# Types written in German or English.
_TYPE_WORDS = {
    OPERATING_INCOME: ("income", "einnahme", "einnahmen", "erlös", "erlöse", "revenue", "eingang"),
    OPERATING_EXPENSE: ("expense", "expenses", "ausgabe", "ausgaben", "aufwand", "kosten", "ausgang"),
    "owner_contribution": ("einlage", "privateinlage", "owner contribution", "contribution"),
    "private_withdrawal": (
        "entnahme",
        "privatentnahme",
        "withdrawal",
        "private withdrawal",
        "owner withdrawal",
        "owner draw",
        "drawings",
    ),
    "loan_receipt": ("darlehen", "kredit", "darlehensauszahlung", "loan", "loan receipt"),
    "loan_repayment": ("tilgung", "darlehenstilgung", "rückzahlung", "loan repayment", "repayment"),
    "internal_transfer": ("umbuchung", "übertrag", "transfer", "internal transfer"),
    "security_deposit": ("kaution", "mietkaution", "kautionszahlung", "deposit", "security deposit", "rent deposit"),
    "deposit_refund": (
        "kautionsrückzahlung",
        "kautionsrueckzahlung",
        "kaution zurück",
        "deposit refund",
        "deposit returned",
    ),
}

# A whole file that is refused. In English with placeholders; translated where shown.
NOT_CSV = "Choose a CSV file (.csv or .txt)."
FILE_EMPTY = "The file is empty."
FILE_TOO_LARGE = "The file is larger than 2 MB. Split it into smaller files."
NOT_TEXT = "This file is not a CSV text file."
BAD_ENCODING = "The file is not UTF-8 or Windows-1252 text."
TOO_MANY_ROWS = "The file has more than 5000 rows. Split it into smaller files."
TOO_MANY_COLUMNS = "The file has more than 40 columns."
CELL_TOO_LONG = "A cell in line {line} is longer than 500 characters."
NO_SEPARATOR = "No column separator was found. Use a semicolon or a comma between the columns."
NO_HEADER = "The header line must name every column; column {column} has no name."
DUPLICATE_HEADER = "Two columns are named {name}."
NO_ROWS = "The file has no rows below its header."
MALFORMED = "The file is not well-formed CSV near line {line}."
FILE_PROBLEMS = (
    NOT_CSV,
    FILE_EMPTY,
    FILE_TOO_LARGE,
    NOT_TEXT,
    BAD_ENCODING,
    TOO_MANY_ROWS,
    TOO_MANY_COLUMNS,
    CELL_TOO_LONG,
    NO_SEPARATOR,
    NO_HEADER,
    DUPLICATE_HEADER,
    NO_ROWS,
    MALFORMED,
)
# A mapping that cannot be used.
MAPPING_NEEDED = "Choose the columns of the date and of the amount."
NOT_A_COLUMN = "A chosen column is not in the file. Choose the columns again."
SAME_COLUMN = "One column is chosen for two fields. Choose each column once."
BAD_HEADER_LINE = "Choose a header line inside the file."
BAD_DECIMAL = "Choose a comma or a point as decimal separator."
MAPPING_PROBLEMS = (MAPPING_NEEDED, NOT_A_COLUMN, SAME_COLUMN, BAD_HEADER_LINE, BAD_DECIMAL)
# What can be wrong with a row.
ROW_CELLS = "This line has a different number of cells than the header line. Correct the cells to import it."
BAD_IMPORT_DATE = "Not a date. Write it as 17.11.2026, 17.11.26, or 2026-11-17."
BAD_IMPORT_AMOUNT = "Not an amount. Write it as 1.234,56 or -1.234,56, with at most two decimal places."
ZERO_AMOUNT = "The amount is 0."
BAD_IMPORT_TYPE = "Unknown type. Use income, expense, Einnahme, Ausgabe, or another type of the cash flow."
SIGN_MISMATCH = "A negative amount does not fit this type: money went out."
UNKNOWN_CATEGORY = "No category is named like this. Correct it, or add the category first."
AMBIGUOUS_CATEGORY = "More than one category fits this name. Write the full name."
FORMULA = "This text starts like a spreadsheet formula. Correct it before importing."
PLANNED_ROW = (
    "Planned, not paid yet, so it is not imported. Enter planned payments on the Planned and recurring tab, "
    "or correct the status if it was paid."
)
BAD_IMPORT_ACCOUNT = "Unknown account. Use bank, Bankkonto, cash, or Kasse."
FUTURE_DATE = (
    "The date is after today. Only payments that were made are imported; enter planned ones on the "
    "Planned and recurring tab."
)
ROW_PROBLEMS = (
    ROW_CELLS,
    BAD_IMPORT_DATE,
    BAD_IMPORT_AMOUNT,
    ZERO_AMOUNT,
    BAD_IMPORT_TYPE,
    SIGN_MISMATCH,
    UNKNOWN_CATEGORY,
    AMBIGUOUS_CATEGORY,
    FORMULA,
    PLANNED_ROW,
    FUTURE_DATE,
    BAD_IMPORT_ACCOUNT,
)


class ImportFileError(ValueError):
    """A file that cannot be imported at all: a message of FILE_PROBLEMS and its values."""

    def __init__(self, message: str, **values: object) -> None:
        super().__init__(message.format(**values))
        self.message = message
        self.values = {name: str(value) for name, value in values.items()}


@dataclass(frozen=True)
class CsvFile:
    filename: str
    sha256: str
    size_bytes: int
    encoding: str
    delimiter: str
    # Every non-empty line of the file, as cells, with its line number (from 1).
    lines: tuple[tuple[int, tuple[str, ...]], ...]

    def headers(self, header_line: int = 1) -> tuple[str, ...]:
        return self.lines[header_line - 1][1] if 0 < header_line <= len(self.lines) else ()

    def rows(self, header_line: int = 1) -> tuple[tuple[int, tuple[str, ...]], ...]:
        return self.lines[header_line:]


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _decode(data: bytes) -> tuple[str, str]:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding), "utf-8" if encoding == "utf-8-sig" else encoding
        except UnicodeDecodeError:
            continue
    raise ImportFileError(BAD_ENCODING)


def _delimiter(first_line: str) -> str:
    counts = {delimiter: first_line.count(delimiter) for delimiter in DELIMITERS}
    best = max(DELIMITERS, key=lambda delimiter: counts[delimiter])
    if counts[best] == 0:
        raise ImportFileError(NO_SEPARATOR)
    return best


def read_csv(data: bytes, filename: str) -> CsvFile:
    """The lines of an uploaded CSV file. Raises ImportFileError for a file that is refused as a whole."""
    name = Path(filename or "").name
    if Path(name).suffix.casefold() not in SUFFIXES:
        raise ImportFileError(NOT_CSV)
    if not data.strip():
        raise ImportFileError(FILE_EMPTY)
    if len(data) > MAX_FILE_BYTES:
        raise ImportFileError(FILE_TOO_LARGE)
    if data.startswith(_BINARY_STARTS) or b"\x00" in data:
        raise ImportFileError(NOT_TEXT)
    text, encoding = _decode(data)
    start = text.lstrip()[:20].casefold()
    # Markup, or control characters other than tabs and line breaks: not an export of transactions.
    if start.startswith(("<?xml", "<!doctype", "<html", "<svg", "<script")) or re.search(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", text
    ):
        raise ImportFileError(NOT_TEXT)
    if text.count("\n") > MAX_ROWS + 50:
        raise ImportFileError(TOO_MANY_ROWS)
    first = next((line for line in text.splitlines() if line.strip()), "")
    delimiter = _delimiter(first)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    lines: list[tuple[int, tuple[str, ...]]] = []
    try:
        start_line = 1
        for cells in reader:
            line = start_line
            start_line = reader.line_num + 1
            if not any(cell.strip() for cell in cells):
                continue
            if len(cells) > MAX_COLUMNS:
                raise ImportFileError(TOO_MANY_COLUMNS)
            if any(len(cell) > MAX_CELL for cell in cells):
                raise ImportFileError(CELL_TOO_LONG, line=line)
            lines.append((line, tuple(cell.strip() for cell in cells)))
            if len(lines) > MAX_ROWS + 1:
                raise ImportFileError(TOO_MANY_ROWS)
    except csv.Error:
        raise ImportFileError(MALFORMED, line=reader.line_num) from None
    if len(lines) < 2:
        raise ImportFileError(NO_ROWS)
    return CsvFile(name, sha256_of(data), len(data), encoding, delimiter, tuple(lines))


def check_headers(headers: Sequence[str]) -> None:
    """Raises ImportFileError for a header line with an empty name or a name twice."""
    seen: set[str] = set()
    for number, name in enumerate(headers, start=1):
        if not name:
            raise ImportFileError(NO_HEADER, column=number)
        if name.casefold() in seen:
            raise ImportFileError(DUPLICATE_HEADER, name=name)
        seen.add(name.casefold())


def name_key(text: str) -> str:
    return " ".join(text.casefold().replace("_", " ").split())


def suggest_mapping(headers: Sequence[str]) -> dict[str, str]:
    """Which column likely holds which field, by its name in German or English; each column once."""
    keys = {name_key(header): header for header in headers}
    taken: set[str] = set()
    mapping: dict[str, str] = {}
    for wanted in MAPPED_FIELDS:
        names = _COLUMN_NAMES[wanted]
        found = next((keys[name] for name in names if name in keys and keys[name] not in taken), None)
        if found is None and wanted not in _WHOLE_NAME_ONLY:
            found = next(
                (
                    header
                    for name in names
                    for key, header in keys.items()
                    if len(name) > 3 and name in key and header not in taken
                ),
                None,
            )
        if found is not None:
            mapping[wanted] = found
            taken.add(found)
    return mapping


def check_mapping(mapping: Mapping[str, str], headers: Sequence[str]) -> dict[str, str]:
    """The mapping without empty choices. Raises CashFlowError if it cannot be used."""
    chosen = {name: column for name, column in mapping.items() if name in MAPPED_FIELDS and column}
    if any(name not in chosen for name in REQUIRED):
        raise CashFlowError({"mapping": MAPPING_NEEDED})
    for column in chosen.values():
        if column not in headers:
            raise CashFlowError({"mapping": NOT_A_COLUMN})
        if list(chosen.values()).count(column) > 1:
            raise CashFlowError({"mapping": SAME_COLUMN})
    return chosen


_GERMAN_DATE = re.compile(r"(\d{1,2})\.(\d{1,2})\.(\d{4}|\d{2})")
_SLASH_DATE = re.compile(r"(\d{1,2})/(\d{1,2})/(\d{4})")
_ISO_DATE = re.compile(r"(\d{4})-(\d{1,2})-(\d{1,2})")


def parse_import_date(text: str) -> date | None:
    """A day written as 17.11.2026, 17.11.26, 17/11/2026 (day first), or 2026-11-17; None for anything else."""
    text = text.strip()
    try:
        if match := _ISO_DATE.fullmatch(text):
            return date(int(match[1]), int(match[2]), int(match[3]))
        if match := _GERMAN_DATE.fullmatch(text) or _SLASH_DATE.fullmatch(text):
            year = int(match[3])
            if len(match[3]) == 2:
                year += 2000 if year < 70 else 1900
            return date(year, int(match[2]), int(match[1]))
    except ValueError:
        return None
    return None


_COMMA_AMOUNT = re.compile(r"\d{1,3}(?:\.\d{3})+(?:,\d{1,2})?|\d+(?:,\d{1,2})?")
_POINT_AMOUNT = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?")


def parse_import_amount(text: str, decimal: str = ",") -> Decimal | None:
    """An amount with its sign: 1.234,56, -1.234,56, 123,45- (or 1,234.56 with decimal "."); None if not one."""
    cleaned = re.sub(r"(?i)\s| | |€|eur", "", text)
    negative = cleaned.startswith("-") or cleaned.endswith("-")
    if cleaned.count("-") + cleaned.count("+") > 1:
        return None
    cleaned = cleaned.strip("+-")
    pattern = _COMMA_AMOUNT if decimal == "," else _POINT_AMOUNT
    if not cleaned or not pattern.fullmatch(cleaned) or cleaned.count("-"):
        return None
    thousands = "." if decimal == "," else ","
    try:
        amount = Decimal(cleaned.replace(thousands, "").replace(decimal, "."))
    except InvalidOperation:
        return None
    return -amount if negative else amount


def detect_decimal(cells: Sequence[str]) -> str:
    """ "," if the amounts are written the German way, "." if the English way."""
    comma = sum(1 for cell in cells if re.search(r",\d{1,2}-?$", cell.strip()))
    point = sum(1 for cell in cells if re.search(r"\.\d{1,2}-?$", cell.strip()) and "," not in cell[-4:])
    return "." if point > comma else ","


def parse_type(text: str) -> str | None:
    """The type a cell names, in German or English; None if it names none."""
    wanted = name_key(text)
    for kind, label in TYPE_LABELS.items():
        if wanted in (name_key(kind), name_key(label)):
            return kind
    return next((kind for kind, words in _TYPE_WORDS.items() if wanted in words), None)


def parse_account(text: str) -> str | None:
    """The account a cell names (BANK_ACCOUNT, CASH_BOX), in German or English; None if it names none."""
    wanted = name_key(text)
    for account, label in ACCOUNT_LABELS.items():
        if wanted in (name_key(account), name_key(label)):
            return account
    return next((account for account, words in _ACCOUNT_WORDS.items() if wanted in words), None)


def is_planned(text: str) -> bool:
    """Whether a status cell says the row is planned or not booked yet."""
    return name_key(text) in PLANNED_WORDS


def looks_like_formula(text: str) -> bool:
    return text[:1] in ("=", "+", "@", "\t", "\r") or (text[:1] == "-" and not re.match(r"-\s*\d", text))
