"""The invoices of a business workspace: their values, payment status, and history.

An invoice here is a business document (business_documents.py) that is an
invoice, a credit note, or a payment reminder, with a second row that
holds what an invoice has: number, parties, dates, amounts, references.
Each value keeps the place in the document it was read from
(invoice_reading.py). Whether the document came in or went out is the
direction of the business document; it is not kept twice.

Two rules are kept here, in the one place that writes:

- A value a person corrects replaces the value read, and every change,
  with the value before and after, is a row of the history.
- The payment status is "not known" until a person sets it. Nothing in
  the app sets "paid": set_payment_status refuses it without the person's
  confirmation.

Amounts are decimal numbers, never floats, and are stored as text.
"""

import hashlib
import json
import re
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from document_assistant import database
from document_assistant.business_documents import (
    CONFIRMED,
    CUSTOMER_INVOICE,
    DIRECTION_LABELS,
    E_INVOICE,
    INCOMING,
    OUTGOING,
    REMINDER_OR_CREDIT,
    SUPPLIER_INVOICE,
    UNKNOWN_DIRECTION,
    SourcedValue,
)
from document_assistant.business_profile import TOO_LONG
from document_assistant.document_store import DATABASE_PATH, _connect, initialize_database, write_transaction

INVOICE = "invoice"
CREDIT_NOTE = "credit_note"
REMINDER = "reminder"
# In English; translated where they are shown.
KIND_LABELS = {INVOICE: "Invoice", CREDIT_NOTE: "Credit note", REMINDER: "Payment reminder"}
# What an invoice or a credit note is for the business: money it owes, or money owed to it.
PAYABLE = "payable"
RECEIVABLE = "receivable"
ROLE_LABELS = {PAYABLE: "Payable", RECEIVABLE: "Receivable"}
# The categories of business documents that are listed as invoices.
INVOICE_CATEGORIES = (SUPPLIER_INVOICE, CUSTOMER_INVOICE, E_INVOICE, REMINDER_OR_CREDIT)

UNKNOWN_STATUS = "unknown"
OPEN = "open"
PAID = "paid"
PARTLY_PAID = "partially_paid"
DISPUTED = "disputed"
STATUS_LABELS = {
    UNKNOWN_STATUS: "Payment status not known",
    OPEN: "Open (not paid)",
    PAID: "Paid",
    PARTLY_PAID: "Partially paid",
    DISPUTED: "Disputed",
}

# How the invoice treats VAT, as the invoice itself says.
STANDARD_VAT = "standard"
SMALL_BUSINESS = "small_business"
REVERSE_CHARGE = "reverse_charge"
EXEMPT = "exempt"
NOT_STATED = "not_stated"
TREATMENT_LABELS = {
    STANDARD_VAT: "VAT is shown",
    SMALL_BUSINESS: "Small-business rule (§ 19 UStG): no VAT shown",
    REVERSE_CHARGE: "Reverse charge: the recipient owes the tax",
    EXEMPT: "Tax-exempt",
    NOT_STATED: "Not stated on the invoice",
}

TEXT = "text"
DATE = "date"
PERIOD = "period"
AMOUNT = "amount"
RATE = "rate"
CURRENCY = "currency"
LONGEST_TEXT = 120


@dataclass(frozen=True)
class InvoiceField:
    name: str
    # In English; translated where it is shown.
    label: str
    kind: str = TEXT


FIELDS = (
    InvoiceField("number", "Invoice number"),
    InvoiceField("supplier", "Supplier"),
    InvoiceField("customer", "Customer"),
    InvoiceField("invoice_date", "Invoice date", DATE),
    InvoiceField("service_date", "Service date", PERIOD),
    InvoiceField("due_date", "Due date", DATE),
    InvoiceField("net", "Net amount", AMOUNT),
    InvoiceField("vat_rate", "VAT rate", RATE),
    InvoiceField("vat_amount", "Tax amount", AMOUNT),
    InvoiceField("gross", "Total amount", AMOUNT),
    InvoiceField("amount_due", "Amount due", AMOUNT),
    InvoiceField("currency", "Currency", CURRENCY),
    InvoiceField("payment_reference", "Payment reference"),
    InvoiceField("order_reference", "Order number"),
    InvoiceField("contract_reference", "Contract number"),
    InvoiceField("buyer_reference", "Buyer reference"),
    InvoiceField("related_number", "Original invoice number"),
    InvoiceField("vat_id", "VAT ID"),
    InvoiceField("tax_number", "Tax number"),
)
FIELD_BY_NAME = {invoice_field.name: invoice_field for invoice_field in FIELDS}
# Not values of FIELDS, but corrected and logged the same way.
KIND = "kind"
DIRECTION = "direction"
VAT_TREATMENT = "vat_treatment"
PAYMENT_STATUS = "payment_status"
PAID_AMOUNT = "paid_amount"
OTHER_LABELS = {
    KIND: "Kind of document",
    DIRECTION: "Direction",
    VAT_TREATMENT: "VAT treatment",
    PAYMENT_STATUS: "Payment status",
    PAID_AMOUNT: "Part paid",
}

# What can be wrong with an entry. In English; translated where it is shown.
BAD_DATE = "Enter a date such as 17.11.2026."
BAD_PERIOD = "Enter one date, or two dates for a period."
BAD_AMOUNT = "Enter an amount such as 1.234,56."
BAD_RATE = "Enter a rate from 0 to 100."
BAD_CURRENCY = "Enter a currency code of three letters, such as EUR."
BAD_CHOICE = "Choose one of the options."
NEEDS_CONFIRMATION = "An invoice is marked as paid only when you confirm that it was paid."
BAD_PART = "The part paid must be more than 0 and less than the total."
NO_STATUS_FOR_REMINDER = "A reminder has no payment status of its own; set it on the invoice it is about."
HAS_PAYMENTS = "This invoice has recorded payments: its status follows them. Reverse a payment to change it."
CHANGED_MEANWHILE = (
    "This invoice was changed elsewhere while it was open here. The latest "
    "values are shown now; enter your corrections again."
)

PROBLEMS = (
    CHANGED_MEANWHILE,
    BAD_DATE,
    BAD_PERIOD,
    BAD_AMOUNT,
    BAD_RATE,
    BAD_CURRENCY,
    BAD_CHOICE,
    NEEDS_CONFIRMATION,
    BAD_PART,
    NO_STATUS_FOR_REMINDER,
    HAS_PAYMENTS,
)

_WRITTEN_DATE = re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b|\b(\d{4})-(\d{2})-(\d{2})\b")
CENT = Decimal("0.01")


class InvoiceError(ValueError):
    """Entries that cannot be saved: what is wrong, by field name."""

    def __init__(self, problems: dict[str, str]) -> None:
        super().__init__("; ".join(problems.values()))
        self.problems = problems


def written_dates(text: str) -> list[date]:
    """The dates written in a text as 17.11.2026 or 2026-11-17, in their order."""
    found = []
    for match in _WRITTEN_DATE.finditer(text):
        day, month, year, iso_year, iso_month, iso_day = match.groups()
        try:
            found.append(date(int(year or iso_year), int(month or iso_month), int(day or iso_day)))
        except ValueError:
            continue
    return found


def parse_amount(text: str) -> Decimal | None:
    """An amount written the German way (1.234,56) or with a decimal point; None if neither."""
    cleaned = re.sub(r"(?i)\s|€|eur", "", text)
    if "," in cleaned:
        cleaned = cleaned.replace(".", "").replace(",", ".")
    if not re.fullmatch(r"-?\d+(\.\d{1,2})?", cleaned):
        return None
    try:
        return Decimal(cleaned).quantize(CENT)
    except InvalidOperation:
        return None


def money(amount: Decimal | None, currency: str = "EUR") -> str:
    """An amount as German invoices write it: 1.234,56 EUR."""
    if amount is None:
        return ""
    whole = f"{amount.quantize(CENT):,.2f}".replace(",", " ").replace(".", ",").replace(" ", ".")
    return f"{whole} {currency or 'EUR'}"


def clean_value(name: str, text: str) -> str:
    """An entry in the form it is stored in. Raises InvoiceError if it is not well-formed."""
    kind = FIELD_BY_NAME[name].kind
    text = " ".join(str(text).split())
    if not text:
        return ""
    problem = ""
    if kind == TEXT:
        if len(text) > LONGEST_TEXT:
            problem = TOO_LONG
    elif kind in (DATE, PERIOD):
        days = written_dates(text)
        if kind == DATE and len(days) == 1 or kind == PERIOD and len(days) in (1, 2):
            return "/".join(day.isoformat() for day in sorted(days))
        problem = BAD_DATE if kind == DATE else BAD_PERIOD
    elif kind == AMOUNT:
        amount = parse_amount(text)
        if amount is not None:
            return str(amount)
        problem = BAD_AMOUNT
    elif kind == RATE:
        rate = parse_amount(text.replace("%", ""))
        if rate is not None and 0 <= rate <= 100:
            return f"{rate.normalize():f}"
        problem = BAD_RATE
    elif kind == CURRENCY:
        if re.fullmatch(r"[A-Za-z]{3}", text):
            return text.upper()
        problem = BAD_CURRENCY
    if problem:
        raise InvoiceError({name: problem})
    return text


@dataclass(frozen=True)
class Invoice:
    document_id: str
    filename: str
    media_type: str
    # Of the business document: its category and whether it came in or went out.
    category: str
    direction: str
    kind: str
    # By field name; a field that was not found is absent.
    values: dict[str, str]
    # Where each value was read; a corrected value has no source.
    sources: dict[str, SourcedValue]
    # The fields a person has set.
    corrected: tuple[str, ...]
    vat_treatment: str
    payment_status: str
    paid_amount: str
    added_at: str
    updated_at: str
    invoice_format: str = ""
    has_invoice_xml: bool = False

    def value(self, name: str) -> str:
        return self.values.get(name, "")

    def amount(self, name: str) -> Decimal | None:
        text = self.values.get(name, "")
        try:
            return Decimal(text) if text else None
        except InvalidOperation:
            return None

    def day(self, name: str) -> date | None:
        text = self.values.get(name, "")
        try:
            return date.fromisoformat(text[:10]) if text else None
        except ValueError:
            return None

    @property
    def total(self) -> Decimal | None:
        """What is to be paid: the amount due if the invoice states one, else its total."""
        due = self.amount("amount_due")
        return due if due is not None else self.amount("gross")

    @property
    def currency(self) -> str:
        return self.values.get("currency") or "EUR"

    @property
    def role(self) -> str:
        """PAYABLE or RECEIVABLE; empty for a reminder or while the direction is not known.

        An incoming invoice is a payable, an outgoing one a receivable. A
        credit note is the other way round: the supplier's credit note is
        money owed to the business.
        """
        if self.kind == REMINDER or self.direction not in (INCOMING, OUTGOING):
            return ""
        owes = self.direction == INCOMING
        if self.kind == CREDIT_NOTE:
            owes = not owes
        return PAYABLE if owes else RECEIVABLE


@dataclass(frozen=True)
class Change:
    changed_at: str
    field: str
    old_value: str
    new_value: str
    note: str = ""


@dataclass(frozen=True)
class _Data:
    values: dict[str, str] = field(default_factory=dict)
    sources: dict[str, dict] = field(default_factory=dict)
    corrected: list[str] = field(default_factory=list)
    vat_treatment: str = NOT_STATED


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _data(text: str) -> _Data:
    saved = json.loads(text)
    return _Data(
        values=dict(saved.get("values", {})),
        sources=dict(saved.get("sources", {})),
        corrected=list(saved.get("corrected", [])),
        vat_treatment=saved.get("vat_treatment", NOT_STATED),
    )


_SELECT = """
    SELECT invoices.document_id, invoices.kind, invoices.data_json, invoices.payment_status,
        invoices.paid_amount, invoices.updated_at, business.category, business.direction,
        business.media_type, business.metadata_json, business.added_at,
        business.invoice_xml IS NOT NULL AS has_invoice_xml, documents.filename
    FROM invoices
    JOIN business_documents AS business ON business.document_id = invoices.document_id
    JOIN documents ON documents.document_id = invoices.document_id
"""
_LISTED = ", ".join(f"'{category}'" for category in INVOICE_CATEGORIES)


def _record(row: database.Row) -> Invoice:
    data = _data(row["data_json"])
    return Invoice(
        document_id=row["document_id"],
        filename=row["filename"],
        media_type=row["media_type"],
        category=row["category"],
        direction=row["direction"],
        kind=row["kind"],
        values={name: value for name, value in data.values.items() if value},
        sources={name: SourcedValue(**source) for name, source in data.sources.items()},
        corrected=tuple(data.corrected),
        vat_treatment=data.vat_treatment,
        payment_status=row["payment_status"],
        paid_amount=row["paid_amount"],
        added_at=row["added_at"],
        updated_at=row["updated_at"],
        invoice_format=json.loads(row["metadata_json"]).get("invoice_format", ""),
        has_invoice_xml=bool(row["has_invoice_xml"]),
    )


def save_invoice(
    document_id: str,
    kind: str,
    values: dict[str, str],
    sources: dict[str, SourcedValue],
    vat_treatment: str = NOT_STATED,
    database_path: Path = DATABASE_PATH,
) -> bool:
    """Add the invoice row of a business document as it was read; False if it has one."""
    initialize_database(database_path)
    data = _Data(
        values={name: value for name, value in values.items() if value},
        sources={name: asdict(source) for name, source in sources.items() if values.get(name)},
        vat_treatment=vat_treatment,
    )
    now = _now()
    with closing(_connect(database_path)) as connection, connection:
        cursor = connection.execute(
            """
            INSERT OR IGNORE INTO invoices (
                document_id, kind, data_json, payment_status, paid_amount, created_at, updated_at
            ) VALUES (?, ?, ?, ?, '', ?, ?)
            """,
            (document_id, kind, json.dumps(asdict(data), ensure_ascii=False), UNKNOWN_STATUS, now, now),
        )
    return cursor.rowcount == 1


def set_found_direction(document_id: str, direction: str, why: str, database_path: Path = DATABASE_PATH) -> bool:
    """Set the direction the app found for a document whose direction is not known; False if it changed nothing.

    A direction a person decided is never changed, and the document still
    waits for a person's review. why is added to the reasons of the
    document and noted in the history of its invoice.
    """
    if direction not in (INCOMING, OUTGOING):
        raise ValueError("A direction found is incoming or outgoing.")
    initialize_database(database_path)
    with write_transaction(database_path) as connection:
        row = connection.execute(
            "SELECT category, direction, review_status, metadata_json FROM business_documents WHERE document_id = ?",
            (document_id,),
        ).fetchone()
        if row is None or row["direction"] != UNKNOWN_DIRECTION or row["review_status"] == CONFIRMED:
            return False
        category = row["category"]
        if category in (SUPPLIER_INVOICE, CUSTOMER_INVOICE):
            category = CUSTOMER_INVOICE if direction == OUTGOING else SUPPLIER_INVOICE
        metadata = json.loads(row["metadata_json"])
        metadata["reasons"] = [*metadata.get("reasons", []), why]
        connection.execute(
            "UPDATE business_documents SET category = ?, direction = ?, metadata_json = ? WHERE document_id = ?",
            (category, direction, json.dumps(metadata, ensure_ascii=False), document_id),
        )
        if connection.execute("SELECT 1 FROM invoices WHERE document_id = ?", (document_id,)).fetchone():
            _log(connection, document_id, [Change(_now(), DIRECTION, UNKNOWN_DIRECTION, direction, why)])
    return True


# The note of the values a second reading of the saved document found.
READ_AGAIN = "Read again from the saved document"


def fill_invoice_gaps(
    document_id: str,
    values: dict[str, str],
    sources: dict[str, SourcedValue],
    vat_treatment: str = NOT_STATED,
    database_path: Path = DATABASE_PATH,
) -> list[str]:
    """Add what a new reading found to the fields that are still empty; return their names.

    A value that is saved, or a field a person corrected, stays as it is.
    Each value added is a line of the invoice's history.
    """
    initialize_database(database_path)
    with write_transaction(database_path) as connection:
        row = connection.execute("SELECT data_json FROM invoices WHERE document_id = ?", (document_id,)).fetchone()
        if row is None:
            return []
        data = _data(row["data_json"])
        added = {
            name: value
            for name, value in values.items()
            if value and not data.values.get(name) and name not in data.corrected and name in sources
        }
        treatment = data.vat_treatment
        if treatment == NOT_STATED and VAT_TREATMENT not in data.corrected:
            treatment = vat_treatment
        if not added and treatment == data.vat_treatment:
            return []
        now = _now()
        saved = _Data(
            values={**data.values, **added},
            sources={**data.sources, **{name: asdict(sources[name]) for name in added}},
            corrected=data.corrected,
            vat_treatment=treatment,
        )
        connection.execute(
            "UPDATE invoices SET data_json = ?, updated_at = ? WHERE document_id = ?",
            (json.dumps(asdict(saved), ensure_ascii=False), now, document_id),
        )
        changes = [Change(now, name, "", value, READ_AGAIN) for name, value in added.items()]
        if treatment != data.vat_treatment:
            changes.append(Change(now, VAT_TREATMENT, data.vat_treatment, treatment, READ_AGAIN))
        _log(connection, document_id, changes)
    return list(added)


def invoice_ids(database_path: Path = DATABASE_PATH) -> set[str]:
    """The documents that have an invoice row."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        return {row[0] for row in connection.execute("SELECT document_id FROM invoices")}


def list_invoices(database_path: Path = DATABASE_PATH) -> list[Invoice]:
    """The invoices, credit notes, and reminders of the workspace, the newest first."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        # An invoice goes with its document, and its history with it.
        for table in ("invoices", "invoice_changes"):
            connection.execute(f"DELETE FROM {table} WHERE document_id NOT IN (SELECT document_id FROM documents)")
        rows = connection.execute(
            f"{_SELECT} WHERE business.category IN ({_LISTED}) ORDER BY business.added_at DESC, documents.filename"
        ).fetchall()
    return [_record(row) for row in rows]


def invoice_version(invoice: Invoice) -> str:
    """A fingerprint of what is saved for an invoice; any correction or change of status changes it."""
    saved = (
        invoice.kind,
        invoice.direction,
        invoice.vat_treatment,
        sorted(invoice.values.items()),
        invoice.payment_status,
        invoice.paid_amount,
        invoice.updated_at,
    )
    return hashlib.sha256(repr(saved).encode("utf-8")).hexdigest()


def get_invoice(document_id: str, database_path: Path = DATABASE_PATH) -> Invoice | None:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        row = connection.execute(f"{_SELECT} WHERE invoices.document_id = ?", (document_id,)).fetchone()
    return _record(row) if row else None


def _log(connection: database.Connection, document_id: str, changes: list[Change]) -> None:
    connection.executemany(
        """
        INSERT INTO invoice_changes (document_id, changed_at, field, old_value, new_value, note)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (document_id, change.changed_at, change.field, change.old_value, change.new_value, change.note)
            for change in changes
        ],
    )


def _category_after(category: str, kind: str, direction: str) -> str:
    """The category of the business document that fits a corrected kind and direction."""
    if category == E_INVOICE:
        # The format decides: an e-invoice stays one, whatever it is about.
        return category
    if kind == INVOICE:
        return CUSTOMER_INVOICE if direction == OUTGOING else SUPPLIER_INVOICE
    return REMINDER_OR_CREDIT


def correct_invoice(
    document_id: str,
    entries: dict[str, str],
    note: str = "",
    database_path: Path = DATABASE_PATH,
    expected_version: str = "",
) -> list[str]:
    """Save what a person corrected; return the names of the fields that changed.

    entries holds values by field name, and may hold KIND, DIRECTION, and
    VAT_TREATMENT. Entries equal to what is stored change nothing. Raises
    InvoiceError, and saves nothing, if any changed entry is not
    well-formed.

    The invoice is read and written in one transaction that holds the write
    lock, so a correction saved meanwhile in another session is not undone:
    only the fields changed here are applied, to the latest values. With
    expected_version (invoice_version of the invoice the person corrected),
    nothing is saved if the invoice was changed since: InvoiceError with
    CHANGED_MEANWHILE.
    """
    initialize_database(database_path)
    with write_transaction(database_path) as connection:
        return _correct(connection, document_id, entries, note, database_path, expected_version)


def _correct(
    connection: database.Connection,
    document_id: str,
    entries: dict[str, str],
    note: str,
    database_path: Path,
    expected_version: str,
) -> list[str]:
    invoice = get_invoice(document_id, database_path)
    if invoice is None:
        raise InvoiceError({"": "This invoice is no longer saved."})
    if expected_version and invoice_version(invoice) != expected_version:
        raise InvoiceError({"": CHANGED_MEANWHILE})
    problems: dict[str, str] = {}
    cleaned: dict[str, str] = {}
    choices = {
        KIND: (KIND_LABELS, invoice.kind),
        DIRECTION: (DIRECTION_LABELS, invoice.direction),
        VAT_TREATMENT: (TREATMENT_LABELS, invoice.vat_treatment),
    }
    for name, entry in entries.items():
        if name in choices:
            options, current = choices[name]
            if entry not in options:
                problems[name] = BAD_CHOICE
            elif entry != current:
                cleaned[name] = entry
            continue
        if name not in FIELD_BY_NAME:
            raise ValueError(f"An invoice has no field {name}.")
        if " ".join(str(entry).split()) == invoice.value(name):
            continue
        try:
            value = clean_value(name, entry)
        except InvoiceError as error:
            problems.update(error.problems)
            continue
        if value != invoice.value(name):
            cleaned[name] = value
    if problems:
        raise InvoiceError(problems)
    if not cleaned:
        return []
    now = _now()
    before = {KIND: invoice.kind, DIRECTION: invoice.direction, VAT_TREATMENT: invoice.vat_treatment}
    changes = [Change(now, name, before.get(name, invoice.value(name)), value, note) for name, value in cleaned.items()]
    values = dict(invoice.values)
    sources = {name: asdict(source) for name, source in invoice.sources.items()}
    corrected = list(invoice.corrected)
    for name, value in cleaned.items():
        if name in FIELD_BY_NAME:
            values[name] = value
            sources.pop(name, None)
        if name not in corrected:
            corrected.append(name)
    data = _Data(
        values={name: value for name, value in values.items() if value},
        sources=sources,
        corrected=corrected,
        vat_treatment=cleaned.get(VAT_TREATMENT, invoice.vat_treatment),
    )
    kind = cleaned.get(KIND, invoice.kind)
    direction = cleaned.get(DIRECTION, invoice.direction)
    connection.execute(
        "UPDATE invoices SET kind = ?, data_json = ?, updated_at = ? WHERE document_id = ?",
        (kind, json.dumps(asdict(data), ensure_ascii=False), now, document_id),
    )
    if KIND in cleaned or DIRECTION in cleaned:
        # A person decided what the document is: it counts as checked.
        connection.execute(
            """
            UPDATE business_documents SET category = ?, direction = ?, review_status = ?
            WHERE document_id = ?
            """,
            (_category_after(invoice.category, kind, direction), direction, CONFIRMED, document_id),
        )
    _log(connection, document_id, changes)
    return list(cleaned)


def set_payment_status(
    document_id: str,
    status: str,
    confirmed_by_user: bool = False,
    paid_amount: str = "",
    note: str = "",
    database_path: Path = DATABASE_PATH,
) -> None:
    """Set the payment status as a person decided, and note it in the history.

    "Paid" and "partially paid" need confirmed_by_user: evidence the app
    finds, such as a line of a bank record, is shown to the person and
    can be named in the note, but never sets the status by itself.

    Read and written in one transaction that holds the write lock, as
    correct_invoice is: a payment recorded meanwhile is seen.
    """
    initialize_database(database_path)
    with write_transaction(database_path) as connection:
        _set_status(connection, document_id, status, confirmed_by_user, paid_amount, note, database_path)


def _set_status(
    connection: database.Connection,
    document_id: str,
    status: str,
    confirmed_by_user: bool,
    paid_amount: str,
    note: str,
    database_path: Path,
) -> None:
    invoice = get_invoice(document_id, database_path)
    if invoice is None:
        raise InvoiceError({"": "This invoice is no longer saved."})
    if status not in STATUS_LABELS:
        raise InvoiceError({PAYMENT_STATUS: BAD_CHOICE})
    if invoice.kind == REMINDER:
        raise InvoiceError({PAYMENT_STATUS: NO_STATUS_FOR_REMINDER})
    if status in (PAID, PARTLY_PAID) and not confirmed_by_user:
        raise InvoiceError({PAYMENT_STATUS: NEEDS_CONFIRMATION})
    recorded = connection.execute(
        """
        SELECT 1 FROM invoice_settlements WHERE reversed_at IS NULL AND (invoice_id = ? OR credit_note_id = ?)
        LIMIT 1
        """,
        (document_id, document_id),
    ).fetchone()
    if recorded:
        raise InvoiceError({PAYMENT_STATUS: HAS_PAYMENTS})
    part = ""
    if status == PARTLY_PAID:
        amount = parse_amount(paid_amount)
        if amount is None:
            raise InvoiceError({PAID_AMOUNT: BAD_AMOUNT})
        total = abs(invoice.total) if invoice.total is not None else None
        if amount <= 0 or (total is not None and amount >= total):
            raise InvoiceError({PAID_AMOUNT: BAD_PART})
        part = str(amount)
    now = _now()
    changes = []
    if status != invoice.payment_status:
        changes.append(Change(now, PAYMENT_STATUS, invoice.payment_status, status, note))
    if part != invoice.paid_amount:
        changes.append(Change(now, PAID_AMOUNT, invoice.paid_amount, part, note))
    if not changes:
        return
    connection.execute(
        "UPDATE invoices SET payment_status = ?, paid_amount = ?, updated_at = ? WHERE document_id = ?",
        (status, part, now, document_id),
    )
    _log(connection, document_id, changes)


def invoice_history(document_id: str, database_path: Path = DATABASE_PATH) -> list[Change]:
    """Every correction and change of status of an invoice, the latest first."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            """
            SELECT changed_at, field, old_value, new_value, note FROM invoice_changes
            WHERE document_id = ? ORDER BY change_id DESC
            """,
            (document_id,),
        ).fetchall()
    return [Change(row[0], row[1], row[2], row[3], row[4]) for row in rows]
