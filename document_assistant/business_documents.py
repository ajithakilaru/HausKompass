"""The documents of a business workspace: what kind each is, and what was read from it.

A business document is a saved document like any other (document_store.py:
its PDF, its search vectors) with a second row here that adds what a
business needs to know: the category, whether it came in or went out, who
sent it to whom, its references, dates, and amounts, each with the place
in the document it was read from, and how sure the classification is.

The file as it was uploaded is kept unchanged whenever the saved PDF is
not that file (a photo, an e-mail, an XML invoice), and the XML of a
structured invoice is kept as it is, also when it came inside a PDF.

Everything is in the database of the workspace it was uploaded to.
"""

import json
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from document_assistant import database
from document_assistant.document_store import DATABASE_PATH, _connect, initialize_database

REGISTRATION = "registration"
TAX_OFFICE = "tax_office"
SUPPLIER_INVOICE = "supplier_invoice"
CUSTOMER_INVOICE = "customer_invoice"
E_INVOICE = "e_invoice"
BANK = "bank"
# A record of a payment that is no invoice: a payment advice, a receipt, a cash report.
PAYMENT_RECORD = "payment_record"
COMMERCIAL_RENT = "commercial_rent"
LIABILITY_INSURANCE = "liability_insurance"
PROPERTY_INSURANCE = "property_insurance"
CONTRACT = "contract"
SUBSCRIPTION = "subscription"
AUTHORITY = "authority"
REMINDER_OR_CREDIT = "reminder_or_credit"
OTHER = "other"
# In English; translated where they are shown.
CATEGORY_LABELS = {
    REGISTRATION: "Business registration (Gewerbeanmeldung)",
    TAX_OFFICE: "Tax office letter or tax notice",
    SUPPLIER_INVOICE: "Supplier invoice",
    CUSTOMER_INVOICE: "Customer invoice",
    E_INVOICE: "E-invoice (XRechnung, ZUGFeRD)",
    BANK: "Business bank record",
    PAYMENT_RECORD: "Payment advice, receipt, or cash report",
    COMMERCIAL_RENT: "Commercial rental agreement",
    LIABILITY_INSURANCE: "Business liability insurance",
    PROPERTY_INSURANCE: "Commercial property insurance",
    CONTRACT: "Supplier or customer contract",
    SUBSCRIPTION: "Subscription or utility agreement",
    AUTHORITY: "Chamber or authority correspondence",
    REMINDER_OR_CREDIT: "Payment reminder or credit note",
    OTHER: "Other business document",
}

INCOMING = "incoming"
OUTGOING = "outgoing"
UNKNOWN_DIRECTION = "unknown"
DIRECTION_LABELS = {
    INCOMING: "Incoming",
    OUTGOING: "Outgoing",
    UNKNOWN_DIRECTION: "Direction not known",
}

# Classified in code and sure enough.
AUTOMATIC = "automatic"
# Something is unsure or missing: a person should look.
NEEDS_REVIEW = "needs_review"
# A person has looked and set or confirmed category and direction.
CONFIRMED = "confirmed"
REVIEW_LABELS = {
    AUTOMATIC: "Classified automatically",
    NEEDS_REVIEW: "Needs review",
    CONFIRMED: "Confirmed by you",
}
# Below this the classification is not relied on.
SURE_ENOUGH = 0.6


@dataclass(frozen=True)
class SourcedValue:
    """A value read from a document, with where it stands in it."""

    # What the value is, in English; translated where it is shown.
    label: str
    value: str
    # The page of the saved PDF and the line the value was read from.
    page: int | None = None
    quote: str = ""


@dataclass(frozen=True)
class Metadata:
    sender: SourcedValue | None = None
    recipient: SourcedValue | None = None
    references: list[SourcedValue] = field(default_factory=list)
    dates: list[SourcedValue] = field(default_factory=list)
    amounts: list[SourcedValue] = field(default_factory=list)
    # Why the document got its category, direction, and review status.
    reasons: list[str] = field(default_factory=list)
    # Of a structured invoice: the standard it names, such as "XRechnung (UBL)".
    invoice_format: str = ""


@dataclass(frozen=True)
class BusinessDocument:
    document_id: str
    filename: str
    media_type: str
    category: str
    direction: str
    # 0 to 1: how clearly the rules point to the category.
    confidence: float
    review_status: str
    added_at: str
    metadata: Metadata
    # The uploaded file is kept apart from the saved PDF.
    has_original: bool = False
    has_invoice_xml: bool = False


def _sourced(saved: dict | None) -> SourcedValue | None:
    return SourcedValue(**saved) if saved else None


def _metadata_from_json(text: str) -> Metadata:
    saved = json.loads(text)
    return Metadata(
        sender=_sourced(saved.get("sender")),
        recipient=_sourced(saved.get("recipient")),
        references=[SourcedValue(**value) for value in saved.get("references", [])],
        dates=[SourcedValue(**value) for value in saved.get("dates", [])],
        amounts=[SourcedValue(**value) for value in saved.get("amounts", [])],
        reasons=list(saved.get("reasons", [])),
        invoice_format=saved.get("invoice_format", ""),
    )


_COLUMNS = """
    business.document_id, documents.filename, business.media_type, business.category,
    business.direction, business.confidence, business.review_status, business.added_at,
    business.metadata_json, business.original_bytes IS NOT NULL AS has_original,
    business.invoice_xml IS NOT NULL AS has_invoice_xml
"""


def _record(row: database.Row) -> BusinessDocument:
    return BusinessDocument(
        document_id=row["document_id"],
        filename=row["filename"],
        media_type=row["media_type"],
        category=row["category"],
        direction=row["direction"],
        confidence=row["confidence"],
        review_status=row["review_status"],
        added_at=row["added_at"],
        metadata=_metadata_from_json(row["metadata_json"]),
        has_original=bool(row["has_original"]),
        has_invoice_xml=bool(row["has_invoice_xml"]),
    )


def save_business_document(
    document_id: str,
    media_type: str,
    category: str,
    direction: str,
    confidence: float,
    review_status: str,
    metadata: Metadata,
    original_bytes: bytes | None = None,
    invoice_xml: bytes | None = None,
    database_path: Path = DATABASE_PATH,
) -> bool:
    """Add the business row of a saved document; False if it has one already."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        cursor = connection.execute(
            """
            INSERT OR IGNORE INTO business_documents (
                document_id, media_type, category, direction, confidence, review_status,
                metadata_json, original_bytes, invoice_xml, added_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                document_id,
                media_type,
                category,
                direction,
                confidence,
                review_status,
                json.dumps(asdict(metadata), ensure_ascii=False),
                database.Binary(original_bytes) if original_bytes is not None else None,
                database.Binary(invoice_xml) if invoice_xml is not None else None,
                datetime.now(UTC).isoformat(timespec="seconds"),
            ),
        )
    return cursor.rowcount == 1


def _forget_deleted(connection: database.Connection) -> None:
    # A document deleted from the library takes its business row, and with
    # it the uploaded file, along.
    connection.execute("DELETE FROM business_documents WHERE document_id NOT IN (SELECT document_id FROM documents)")


def list_business_documents(database_path: Path = DATABASE_PATH) -> list[BusinessDocument]:
    """The business documents of the workspace, the newest first."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        _forget_deleted(connection)
        rows = connection.execute(
            f"""
            SELECT {_COLUMNS}
            FROM business_documents AS business
            JOIN documents ON documents.document_id = business.document_id
            ORDER BY business.added_at DESC, documents.filename
            """
        ).fetchall()
    return [_record(row) for row in rows]


def get_business_document(document_id: str, database_path: Path = DATABASE_PATH) -> BusinessDocument | None:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        row = connection.execute(
            f"""
            SELECT {_COLUMNS}
            FROM business_documents AS business
            JOIN documents ON documents.document_id = business.document_id
            WHERE business.document_id = ?
            """,
            (document_id,),
        ).fetchone()
    return _record(row) if row else None


def _blob(column: str, document_id: str, database_path: Path) -> bytes | None:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        row = connection.execute(
            f"SELECT {column} FROM business_documents WHERE document_id = ?", (document_id,)
        ).fetchone()
    return bytes(row[0]) if row and row[0] is not None else None


def original_file(document_id: str, database_path: Path = DATABASE_PATH) -> bytes | None:
    """The file as it was uploaded; None when the saved PDF is that file."""
    return _blob("original_bytes", document_id, database_path)


def invoice_xml(document_id: str, database_path: Path = DATABASE_PATH) -> bytes | None:
    """The XML of a structured invoice, byte for byte as it arrived."""
    return _blob("invoice_xml", document_id, database_path)


def review_business_document(
    document_id: str,
    category: str,
    direction: str,
    database_path: Path = DATABASE_PATH,
) -> bool:
    """Set category and direction as a person decided; the document is then confirmed."""
    if category not in CATEGORY_LABELS or direction not in DIRECTION_LABELS:
        raise ValueError("Not a category or direction of a business document.")
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        cursor = connection.execute(
            """
            UPDATE business_documents
            SET category = ?, direction = ?, review_status = ?
            WHERE document_id = ?
            """,
            (category, direction, CONFIRMED, document_id),
        )
    return cursor.rowcount == 1


def set_found_category(document_id: str, category: str, why: str, database_path: Path = DATABASE_PATH) -> bool:
    """Change the category the rules found, with the reason; never one a person decided. Whether it changed."""
    if category not in CATEGORY_LABELS:
        raise ValueError("Not a category of a business document.")
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        row = connection.execute(
            "SELECT category, review_status, metadata_json FROM business_documents WHERE document_id = ?",
            (document_id,),
        ).fetchone()
        if row is None or row["category"] == category or row["review_status"] == CONFIRMED:
            return False
        metadata = json.loads(row["metadata_json"])
        metadata["reasons"] = [*metadata.get("reasons", []), why]
        connection.execute(
            "UPDATE business_documents SET category = ?, metadata_json = ? WHERE document_id = ?",
            (category, json.dumps(metadata, ensure_ascii=False), document_id),
        )
    return True


def delete_business_document(document_id: str, database_path: Path = DATABASE_PATH) -> None:
    """Delete a business document everywhere: its PDF, its vectors, its uploaded file."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            """
            DELETE FROM business_event_changes WHERE event_id IN (
                SELECT event_id FROM business_events WHERE document_id = ?
            )
            """,
            (document_id,),
        )
        for table in (
            "business_events",
            "business_event_scans",
            "contract_records",
            "invoice_changes",
            "invoices",
            "business_documents",
            "document_chunks",
            "document_texts",
            "documents",
        ):
            connection.execute(f"DELETE FROM {table} WHERE document_id = ?", (document_id,))
        connection.execute("DELETE FROM business_profile_documents WHERE document_id = ?", (document_id,))
