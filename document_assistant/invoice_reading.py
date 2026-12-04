"""Read the values of an invoice from a business document, in code.

Two sources, no model:

- A structured invoice (XRechnung, ZUGFeRD) gives every value as an
  element of its XML (einvoice.py).
- Any other invoice gives what its lines name: "Rechnungsnummer: ...",
  "Nettobetrag: ...", "Umsatzsteuer 19 %: ...", "zahlbar bis ...". A
  value no line names is left out; it is not guessed.

Every value keeps the page and the line it came from. One value can be
calculated: a due date from "zahlbar innerhalb von 14 Tagen" and the
invoice date; its source says so and shows the line.
"""

import re
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

from document_assistant.business_classifier import _AMOUNT, _lines, find_references
from document_assistant.business_documents import (
    REMINDER_OR_CREDIT,
    BusinessDocument,
    SourcedValue,
    invoice_xml,
    list_business_documents,
)
from document_assistant.document_store import DATABASE_PATH, get_document
from document_assistant.einvoice import EInvoice, EInvoiceError, invoice_lines, parse_einvoice
from document_assistant.invoices import (
    CREDIT_NOTE,
    EXEMPT,
    FIELD_BY_NAME,
    INVOICE,
    INVOICE_CATEGORIES,
    NOT_STATED,
    REMINDER,
    REVERSE_CHARGE,
    SMALL_BUSINESS,
    STANDARD_VAT,
    invoice_ids,
    parse_amount,
    save_invoice,
    written_dates,
)
from document_assistant.pdf_reader import PdfDocumentError, extract_pdf_text

# The label of a source whose value was calculated from the line, not read from it.
CALCULATED = "Calculated"

_CREDIT_WORDS = r"\bgutschrift|rechnungskorrektur|stornorechnung|credit note"
_REMINDER_WORDS = r"\bmahnung\b|zahlungserinnerung|payment reminder"
# A number has at least one digit: "Rechnung ist" names none.
_TOKEN = r"((?=[\w/-]*\d)[A-Z0-9][\w/-]{2,})"
_OWN_NUMBER = {
    CREDIT_NOTE: (
        r"(?:gutschrift(?:s-?\s?(?:nummer|nr\.?))?|rechnungskorrektur|stornorechnung|credit note)"
        r"(?:\s(?:nr\.?|nummer|no\.?|number))?\s*[:#]?\s*" + _TOKEN
    ),
    REMINDER: r"(?:mahnung(?:s-?\s?(?:nummer|nr\.?))?)(?:\s(?:nr\.?|nummer))?\s*[:#]?\s*" + _TOKEN,
}
_RELATED = (
    r"(?:\bzur|\bzu (?:ihrer|unserer)|\bunsere|\bihre|\bbezug:?|\bbetrifft:?|ursprüngliche)\s+rechnung"
    r"(?:\s(?:nr\.?|nummer))?\s*[:#]?\s*" + _TOKEN
)
_DATE_RULES = [
    ("invoice_date", r"rechnungsdatum|invoice date|gutschriftsdatum|\bdatum der (?:rechnung|gutschrift)"),
    ("service_date", r"leistungsdatum|lieferdatum|leistungszeitraum|lieferzeitraum|service date|delivery date"),
    ("due_date", r"fällig|zahlbar bis|zahlungsziel|spätestens|bis zum|due date"),
]
_PAY_WITHIN = re.compile(r"(?:zahlbar|zahlung)\s+(?:innerhalb|binnen)(?:\s+von)?\s+(\d{1,3})\s+tagen", re.IGNORECASE)
# Tried in this order: "Gesamtbetrag netto" is a net amount, "Brutto inkl. MwSt" a total.
_AMOUNT_RULES = [
    ("amount_due", r"zu zahlen|zahlbetrag|offener betrag|offene forderung|amount due"),
    ("net", r"netto"),
    ("gross", r"brutto|gesamtbetrag|rechnungsbetrag|endbetrag|gutschriftsbetrag"),
    ("vat_amount", r"umsatzsteuer|mwst|mehrwertsteuer|\bust\b|\bvat\b"),
    ("net", r"zwischensumme"),
    ("gross", r"summe|gesamt|total"),
]
_RATE = re.compile(r"(\d{1,2}(?:[.,]\d{1,2})?)\s?%")
_PAYMENT_REFERENCE = re.compile(
    r"(?:verwendungszweck|zahlungsreferenz|payment reference)\s*[:#]?\s*(\S.*)", re.IGNORECASE
)
_SMALL_BUSINESS = re.compile(r"§\s?19\b.{0,20}ustg|kleinunternehmer", re.IGNORECASE)
_REVERSE_CHARGE = re.compile(
    r"§\s?13b|steuerschuldnerschaft des leistungsempfängers|reverse charge", re.IGNORECASE
)

Read = tuple[str, dict[str, str], dict[str, SourcedValue], str]


def kind_of_text(document: BusinessDocument, text: str) -> str:
    """Invoice, credit note, or reminder: by the category, then by the word that comes first."""
    if document.category != REMINDER_OR_CREDIT:
        return INVOICE
    lowered = text.lower()
    credit, reminder = re.search(_CREDIT_WORDS, lowered), re.search(_REMINDER_WORDS, lowered)
    if credit and (reminder is None or credit.start() < reminder.start()):
        return CREDIT_NOTE
    return REMINDER


def _source(name: str, value: str, page: int | None, quote: str) -> SourcedValue:
    return SourcedValue(FIELD_BY_NAME[name].label, value, page, quote)


class _Found:
    """The values found so far; the first one found for a field is kept."""

    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.sources: dict[str, SourcedValue] = {}

    def add(self, name: str, value: str, page: int | None, quote: str, label: str = "") -> None:
        if value and name not in self.values:
            self.values[name] = value
            source = _source(name, value, page, quote)
            self.sources[name] = SourcedValue(label or source.label, value, page, quote)


def _read_dates(lines: list[tuple[int, str]], found: _Found) -> None:
    for page, line in lines:
        lowered = line.lower()
        name = next((name for name, pattern in _DATE_RULES if re.search(pattern, lowered)), None)
        days = written_dates(line)
        if name is None or not days:
            continue
        if name == "service_date":
            # A period of service names its first and its last day.
            found.add(name, "/".join(day.isoformat() for day in sorted(days[:2])), page, line)
        else:
            found.add(name, days[0].isoformat(), page, line)
    if "due_date" not in found.values and "invoice_date" in found.values:
        for page, line in lines:
            if match := _PAY_WITHIN.search(line):
                issued = written_dates(found.values["invoice_date"])[0]
                due = issued + timedelta(days=int(match.group(1)))
                found.add("due_date", due.isoformat(), page, line, CALCULATED)
                break


def _read_amounts(lines: list[tuple[int, str]], found: _Found) -> None:
    taxes: list[Decimal] = []
    rates: list[str] = []
    tax_source: tuple[int, str] | None = None
    for page, line in lines:
        lowered = line.lower()
        name = next((name for name, pattern in _AMOUNT_RULES if re.search(pattern, lowered)), None)
        matches = list(_AMOUNT.finditer(line))
        if name is None or not matches:
            continue
        # "19 % auf 400,00 EUR: 76,00 EUR" states its amount last.
        last = matches[-1]
        amount = parse_amount(last.group(1) or last.group(4))
        if amount is None:
            continue
        found.add("currency", "EUR", page, line)
        if name != "vat_amount":
            found.add(name, str(amount), page, line)
            continue
        # An invoice with two rates has two lines of tax; they add up.
        taxes.append(amount)
        tax_source = tax_source or (page, line)
        if rate := _RATE.search(line):
            rates.append(f"{Decimal(rate.group(1).replace(',', '.')).normalize():f}")
    if taxes and tax_source:
        found.add("vat_amount", str(sum(taxes, Decimal(0))), *tax_source)
        found.add("vat_rate", ", ".join(dict.fromkeys(rates)), *tax_source)


def _treatment_of_text(lines: list[tuple[int, str]], values: dict[str, str]) -> str:
    text = "\n".join(line for _, line in lines)
    if _SMALL_BUSINESS.search(text):
        return SMALL_BUSINESS
    if _REVERSE_CHARGE.search(text):
        return REVERSE_CHARGE
    tax = parse_amount(values.get("vat_amount", ""))
    return STANDARD_VAT if tax else NOT_STATED


def read_text_invoice(document: BusinessDocument, text: str) -> Read:
    """(kind, values, sources, VAT treatment) of an invoice that is not structured."""
    kind = kind_of_text(document, text)
    lines = _lines(text)
    found = _Found()
    metadata = document.metadata
    # The one who writes an invoice, a credit note, or a reminder is the supplier.
    if metadata.sender:
        found.add("supplier", metadata.sender.value, metadata.sender.page, metadata.sender.quote)
    if metadata.recipient:
        found.add("customer", metadata.recipient.value, metadata.recipient.page, metadata.recipient.quote)
    references = find_references(text)

    def reference(label: str) -> SourcedValue | None:
        return next((value for value in references if value.label == label), None)

    def search(pattern: str, name: str) -> None:
        for page, line in lines:
            if match := re.search(pattern, line, re.IGNORECASE):
                found.add(name, match.group(1).strip(), page, line)
                return

    numbered = reference("Invoice number")
    if kind == INVOICE:
        if numbered:
            found.add("number", numbered.value, numbered.page, numbered.quote)
    else:
        search(_OWN_NUMBER[kind], "number")
        search(_RELATED, "related_number")
        # On a reminder or a credit note, "Rechnungsnummer" names the invoice it is about.
        if numbered:
            found.add("related_number", numbered.value, numbered.page, numbered.quote)
    for label, name in (
        ("Order number", "order_reference"),
        ("Contract number", "contract_reference"),
        ("VAT ID", "vat_id"),
        ("Tax number", "tax_number"),
    ):
        if value := reference(label):
            found.add(name, value.value, value.page, value.quote)
    _read_dates(lines, found)
    _read_amounts(lines, found)
    for page, line in lines:
        if match := _PAYMENT_REFERENCE.search(line):
            found.add("payment_reference", match.group(1).strip()[:120], page, line)
            break
    return kind, found.values, found.sources, _treatment_of_text(lines, found.values)


def _treatment_of_einvoice(invoice: EInvoice) -> str:
    categories = {line.category for line in invoice.tax_lines}
    reasons = " ".join(line.exemption_reason for line in invoice.tax_lines)
    if _SMALL_BUSINESS.search(reasons):
        return SMALL_BUSINESS
    if "AE" in categories or _REVERSE_CHARGE.search(reasons):
        return REVERSE_CHARGE
    if invoice.tax:
        return STANDARD_VAT
    if categories & {"E", "Z", "O", "K", "G"}:
        return EXEMPT
    return NOT_STATED


def read_einvoice(invoice: EInvoice) -> Read:
    """(kind, values, sources, VAT treatment) of a structured invoice: every value is an element."""
    shown = dict(invoice_lines(invoice))
    found = _Found()

    def add(name: str, value: str, shown_label: str) -> None:
        # The line of the page that lists the invoice (business_intake.py).
        quote = f"{shown_label}: {shown[shown_label]}" if shown_label in shown else ""
        found.add(name, value, 1, quote)

    def amount(value: Decimal | None) -> str:
        return str(value.quantize(Decimal("0.01"))) if value is not None else ""

    rates = [f"{line.rate.normalize():f}" for line in invoice.tax_lines if line.rate is not None]
    add("number", invoice.number, "Invoice number")
    add("supplier", invoice.seller.name, "Seller")
    add("customer", invoice.buyer.name, "Buyer")
    add("invoice_date", invoice.issue_date, "Invoice date")
    add("service_date", invoice.service_date, "Service date")
    add("due_date", invoice.due_date, "Due date")
    add("net", amount(invoice.net), "Net amount")
    add("vat_rate", ", ".join(dict.fromkeys(rates)), "VAT rate")
    add("vat_amount", amount(invoice.tax), "Tax amount")
    add("gross", amount(invoice.total), "Total amount")
    add("amount_due", amount(invoice.payable), "Amount due")
    add("currency", invoice.currency, "Total amount")
    add("payment_reference", invoice.payment_reference, "Payment reference")
    add("order_reference", invoice.order_reference, "Order number")
    add("contract_reference", invoice.contract_reference, "Contract number")
    add("buyer_reference", invoice.buyer_reference, "Buyer reference")
    add("related_number", invoice.preceding_invoice, "Original invoice number")
    add("vat_id", invoice.seller.vat_id, "Seller VAT ID")
    add("tax_number", invoice.seller.tax_number, "Seller tax number")
    kind = CREDIT_NOTE if invoice.is_credit_note else INVOICE
    return kind, found.values, found.sources, _treatment_of_einvoice(invoice)


def saved_einvoice(document_id: str, database_path: Path = DATABASE_PATH) -> EInvoice | None:
    """The structured invoice kept with a document, read again from its XML."""
    xml_bytes = invoice_xml(document_id, database_path)
    if xml_bytes is None:
        return None
    try:
        return parse_einvoice(xml_bytes)
    except EInvoiceError:
        return None


def record_invoice(
    document: BusinessDocument,
    text: str,
    einvoice: EInvoice | None,
    database_path: Path = DATABASE_PATH,
) -> bool:
    """Read a business document as an invoice and save the row; False if it is none or has one."""
    if document.category not in INVOICE_CATEGORIES:
        return False
    kind, values, sources, treatment = (
        read_einvoice(einvoice) if einvoice is not None else read_text_invoice(document, text)
    )
    return save_invoice(document.document_id, kind, values, sources, treatment, database_path)


def sync_invoices(database_path: Path = DATABASE_PATH) -> int:
    """Give every invoice in the inbox its invoice row; return how many were added.

    Documents are read as invoices when they are added. This catches the
    rest: documents added before invoices existed, and documents a person
    has since set to an invoice category. They are read from what is
    saved: the XML, or the text of the saved PDF.
    """
    known = invoice_ids(database_path)
    added = 0
    for document in list_business_documents(database_path):
        if document.category not in INVOICE_CATEGORIES or document.document_id in known:
            continue
        einvoice = saved_einvoice(document.document_id, database_path) if document.has_invoice_xml else None
        text = ""
        if einvoice is None:
            saved = get_document(document.document_id, database_path)
            try:
                text = extract_pdf_text(saved.pdf_bytes) if saved else ""
            except PdfDocumentError:
                text = ""
        added += record_invoice(document, text, einvoice, database_path)
    return added
