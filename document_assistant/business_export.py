"""Hand the documents of a business workspace to a tax adviser: a CSV, a ZIP, a manifest.

The export is built from the open workspace only, for a period and the
categories the person chose, and only when they ask for it: the app
sends it to nobody. It holds:

- invoices.csv: one row for each invoice, credit note, and reminder with
  what was read from it, its VAT treatment, and the payment status the
  person set.
- documents/: the saved PDF of every document chosen; originals/ the
  file as it was uploaded where that differs (a photo, an e-mail); and
  invoice-xml/ the XML of structured invoices, byte for byte.
- manifest.json: every file with its SHA-256, its document, and, for
  each value, the page and line it was read from.
- README.txt: what the export is, and what it is not.

The export is a collection of documents with what the app read from
them. It is not bookkeeping and not a tax return, and it says so.
"""

import csv
import hashlib
import io
import json
import zipfile
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path

from document_assistant.account_data import _safe_name
from document_assistant.business_documents import (
    BANK,
    CATEGORY_LABELS,
    CUSTOMER_INVOICE,
    E_INVOICE,
    PAYMENT_RECORD,
    REMINDER_OR_CREDIT,
    SUPPLIER_INVOICE,
    TAX_OFFICE,
    BusinessDocument,
    invoice_xml,
    list_business_documents,
    original_file,
)
from document_assistant.business_insights import in_range
from document_assistant.document_store import DATABASE_PATH, get_document
from document_assistant.invoice_checks import duplicates_of
from document_assistant.invoice_reading import sync_invoices
from document_assistant.invoices import FIELDS, KIND_LABELS, STATUS_LABELS, TREATMENT_LABELS, UNKNOWN_STATUS, Invoice
from document_assistant.invoices import list_invoices as _list_invoices

# What a tax adviser usually asks for; the person can choose otherwise.
DEFAULT_CATEGORIES = (
    SUPPLIER_INVOICE,
    CUSTOMER_INVOICE,
    E_INVOICE,
    REMINDER_OR_CREDIT,
    BANK,
    PAYMENT_RECORD,
    TAX_OFFICE,
)
CSV_COLUMNS = (
    "document",
    "kind",
    "direction",
    *(invoice_field.name for invoice_field in FIELDS),
    "vat_treatment",
    "payment_status",
    "payment_status_set_by_user",
    "paid_amount",
    "values_corrected_by_user",
    "possible_duplicate_of",
    "file_in_export",
)
README = """HausKompass Business - Export für die Steuerberatung / export for the tax adviser

Zeitraum / period: {period}
Kategorien / categories: {categories}
Erstellt / created: {created} (UTC)
Dokumente / documents: {documents}; Rechnungen in invoices.csv / invoices in invoices.csv: {invoices}

DE: Diese Datei enthält hochgeladene Dokumente und die Werte, die HausKompass
daraus gelesen hat. Sie ist keine Buchführung, keine Steuererklärung und keine
Liquiditätsrechnung. Die Werte wurden durch feste Regeln im Programm gelesen
und können unvollständig oder falsch sein: Maßgeblich sind die Dokumente
selbst. Der Zahlungsstatus ist die Angabe der Nutzerin oder des Nutzers, kein
Kontoabgleich. Dokumente, die nicht hochgeladen wurden, fehlen.

EN: This file holds uploaded documents and the values HausKompass read from
them. It is not bookkeeping, not a tax return, and not a cash-flow statement.
The values were read by rules in code and can be incomplete or wrong: the
documents themselves count. The payment status is what the user set, not a
reconciliation with a bank account. Documents that were not uploaded are
missing.

invoices.csv   one row for each invoice, credit note, and reminder
manifest.json  every file with its SHA-256 and, for each value, page and line
documents/     the saved PDF of each document
originals/     the file as uploaded, where it is not that PDF
invoice-xml/   the XML of structured invoices (XRechnung, ZUGFeRD), unchanged
"""


def _text(value: str) -> str:
    """A text cell that a spreadsheet does not take for a formula."""
    return (
        f"'{value}"
        if value[:1] in ("=", "+", "@", "\t", "\r") or (value[:1] == "-" and not _is_number(value))
        else value
    )


def _is_number(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return True


def _file_name(document_id: str, filename: str, suffix: str = "") -> str:
    name = _safe_name(filename)
    return f"{document_id[:8]}-{Path(name).stem + suffix if suffix else name}"


def invoice_row(invoice: Invoice, invoices: Sequence[Invoice], file_in_export: str = "") -> dict[str, str]:
    """One invoice as a row of the CSV; amounts with a decimal point, dates as YYYY-MM-DD."""
    row = {
        "document": invoice.filename,
        "kind": KIND_LABELS[invoice.kind],
        "direction": invoice.direction,
        **{invoice_field.name: invoice.value(invoice_field.name) for invoice_field in FIELDS},
        "vat_treatment": TREATMENT_LABELS[invoice.vat_treatment],
        "payment_status": STATUS_LABELS[invoice.payment_status],
        "payment_status_set_by_user": "yes" if invoice.payment_status != UNKNOWN_STATUS else "no",
        "paid_amount": invoice.paid_amount,
        "values_corrected_by_user": ", ".join(invoice.corrected),
        "possible_duplicate_of": ", ".join(other.filename for other in duplicates_of(invoice, invoices)),
        "file_in_export": file_in_export,
    }
    return {name: _text(str(value)) for name, value in row.items()}


def invoices_csv(invoices: Sequence[Invoice], files: dict[str, str] | None = None) -> str:
    """The invoices as CSV text, with a header row."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for invoice in invoices:
        writer.writerow(invoice_row(invoice, invoices, (files or {}).get(invoice.document_id, "")))
    return buffer.getvalue()


def selected(
    start: date | None,
    end: date | None,
    categories: Sequence[str],
    database_path: Path = DATABASE_PATH,
) -> tuple[list[BusinessDocument], list[Invoice]]:
    """The documents and invoices of a period and of the categories chosen.

    An invoice belongs to the period by its invoice date, and any other
    document, or an invoice without a date, by the day it was added.
    """
    sync_invoices(database_path)
    invoices = {invoice.document_id: invoice for invoice in _list_invoices(database_path)}
    documents = []
    for document in list_business_documents(database_path):
        if document.category not in categories:
            continue
        invoice = invoices.get(document.document_id)
        day = (invoice.day("invoice_date") if invoice else None) or date.fromisoformat(document.added_at[:10])
        if in_range(day, start, end):
            documents.append(document)
    documents.sort(key=lambda document: (document.category, document.filename))
    ids = {document.document_id for document in documents}
    return documents, [invoice for invoice in invoices.values() if invoice.document_id in ids]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_export(
    start: date | None,
    end: date | None,
    categories: Sequence[str] = DEFAULT_CATEGORIES,
    database_path: Path = DATABASE_PATH,
    now: datetime | None = None,
) -> bytes:
    """The export as a ZIP: the documents chosen, invoices.csv, manifest.json, README.txt."""
    documents, invoices = selected(start, end, categories, database_path)
    by_id = {invoice.document_id: invoice for invoice in invoices}
    created = (now or datetime.now(UTC)).isoformat(timespec="seconds")
    period = f"{start.isoformat() if start else '...'} - {end.isoformat() if end else '...'}"
    buffer = io.BytesIO()
    entries = []
    files: dict[str, str] = {}
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for document in documents:
            saved = get_document(document.document_id, database_path)
            if saved is None:
                continue
            held = [
                (
                    f"documents/{_file_name(document.document_id, Path(document.filename).stem + '.pdf')}",
                    saved.pdf_bytes,
                )
            ]
            if (uploaded := original_file(document.document_id, database_path)) is not None:
                held.append((f"originals/{_file_name(document.document_id, document.filename)}", uploaded))
            if (structured := invoice_xml(document.document_id, database_path)) is not None:
                held.append((f"invoice-xml/{_file_name(document.document_id, document.filename, '.xml')}", structured))
            for path, data in held:
                archive.writestr(path, data)
            files[document.document_id] = held[0][0]
            invoice = by_id.get(document.document_id)
            metadata = document.metadata
            values = [
                *([metadata.sender] if metadata.sender else []),
                *([metadata.recipient] if metadata.recipient else []),
                *metadata.references,
                *metadata.dates,
                *metadata.amounts,
            ]
            entries.append(
                {
                    "document_id": document.document_id,
                    "filename": document.filename,
                    "category": CATEGORY_LABELS[document.category],
                    "direction": document.direction,
                    "added_at": document.added_at,
                    "review_status": document.review_status,
                    "files": [{"path": path, "sha256": _sha256(data), "bytes": len(data)} for path, data in held],
                    "values_read_from_the_document": [
                        {"what": value.label, "value": value.value, "page": value.page, "passage": value.quote}
                        for value in values
                    ],
                    "invoice_values": [
                        {
                            "field": name,
                            "value": invoice.value(name),
                            "page": source.page,
                            "passage": source.quote,
                            "corrected_by_user": name in invoice.corrected,
                        }
                        for name, source in invoice.sources.items()
                    ]
                    if invoice
                    else [],
                }
            )
        table = invoices_csv(invoices, files)
        archive.writestr("invoices.csv", table)
        manifest = {
            "created": created,
            "period": {"from": start.isoformat() if start else None, "to": end.isoformat() if end else None},
            "categories": [CATEGORY_LABELS[category] for category in categories],
            "what_this_is": (
                "Uploaded documents and the values HausKompass read from them. Not bookkeeping, "
                "not a tax return, not a cash-flow statement."
            ),
            "invoices_csv": {"path": "invoices.csv", "sha256": _sha256(table.encode("utf-8")), "rows": len(invoices)},
            "documents": entries,
        }
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        archive.writestr(
            "README.txt",
            README.format(
                period=period,
                categories=", ".join(CATEGORY_LABELS[category] for category in categories),
                created=created,
                documents=len(entries),
                invoices=len(invoices),
            ),
        )
    return buffer.getvalue()
