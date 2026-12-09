"""Take a file into the inbox of a business workspace.

One upload, whatever its format, becomes one saved document: a PDF to
look at and search (the file itself, a PDF of the photo, or a page that
lists what an e-mail or an XML invoice says), its text for the search,
and the business row with category, direction, and values
(business_documents.py). The reading is the app's own: PDF text and text
recognition (pdf_reader.py, image_reader.py), the library
(document_store.py), and the search vectors (document_embeddings.py).

A document is identified by the hash of the uploaded bytes, so the same
file uploaded twice is found and not stored twice.
"""

import email
import email.policy
import hashlib
import html
import io
import re
from dataclasses import dataclass, replace
from pathlib import Path

import pymupdf
from langchain_openai import OpenAIEmbeddings

from document_assistant.business_classifier import (
    INVOICE,
    category_of_invoice,
    classify_text,
    direction_of_filename,
    find_amounts,
    find_dates,
    find_direction,
    find_parties,
    find_references,
    is_own,
)
from document_assistant.business_documents import (
    AUTOMATIC,
    CATEGORY_LABELS,
    E_INVOICE,
    INCOMING,
    NEEDS_REVIEW,
    OUTGOING,
    REMINDER_OR_CREDIT,
    SURE_ENOUGH,
    UNKNOWN_DIRECTION,
    BusinessDocument,
    Metadata,
    SourcedValue,
    get_business_document,
    list_business_documents,
    save_business_document,
)
from document_assistant.business_event_detection import record_events
from document_assistant.business_profile import BusinessProfile
from document_assistant.contract_reading import record_contract
from document_assistant.document_embeddings import build_document_index
from document_assistant.document_store import (
    DATABASE_PATH,
    get_document,
    list_documents,
    load_document_text,
    save_document,
    save_document_embeddings,
)
from document_assistant.einvoice import (
    EInvoice,
    EInvoiceError,
    embedded_invoice_xml,
    invoice_lines,
    parse_einvoice,
)
from document_assistant.image_reader import (
    ImageDocumentError,
    prepare_document_image,
    read_image_text,
)
from document_assistant.invoice_reading import record_invoice
from document_assistant.pdf_reader import PdfDocumentError, extract_pdf_text
from document_assistant.pii_masking import PiiMasker
from document_assistant.prepared_text import prepare_for_ai

MAX_FILE_BYTES = 20_000_000
PDF = "application/pdf"
JPEG = "image/jpeg"
PNG = "image/png"
EMAIL = "message/rfc822"
XML = "application/xml"
MEDIA_TYPES = {"pdf": PDF, "jpg": JPEG, "jpeg": JPEG, "png": PNG, "eml": EMAIL, "xml": XML}
FILE_TYPES = list(MEDIA_TYPES)
_PAGE_CSS = "body { font-family: sans-serif; font-size: 10pt; } p { margin: 0 0 4pt 0; }"


class IntakeError(ValueError):
    """The file cannot be taken into the inbox; the message says why."""


@dataclass(frozen=True)
class ReadFile:
    media_type: str
    # With [Page n] markers, as every reader of the app writes it.
    text: str
    # The PDF that is saved, shown, and searched.
    pdf_bytes: bytes
    invoice: EInvoice | None = None
    invoice_xml: bytes | None = None
    # Of an e-mail: who it is from and to, as its headers say.
    mail_from: str = ""
    mail_to: str = ""


@dataclass(frozen=True)
class IntakeResult:
    document: BusinessDocument
    # The same bytes were in the inbox already; nothing was stored again.
    duplicate: bool = False
    # The text is in the search index.
    indexed: bool = False


def lines_pdf(lines: list[str]) -> bytes:
    """An A4 PDF with one paragraph per line, for content that has no pages of its own."""
    body = "".join(f"<p>{html.escape(line) or '&nbsp;'}</p>" for line in lines)
    story = pymupdf.Story(html=body, user_css=_PAGE_CSS)
    output = io.BytesIO()
    writer = pymupdf.DocumentWriter(output)
    page = pymupdf.paper_rect("a4")
    more = True
    while more:
        device = writer.begin_page(page)
        more, _ = story.place(page + (50, 50, -50, -50))
        story.draw(device)
        writer.end_page()
    writer.close()
    return output.getvalue()


def _read_invoice_xml(xml_bytes: bytes) -> ReadFile:
    invoice = parse_einvoice(xml_bytes)
    lines = [f"{label}: {value}" for label, value in invoice_lines(invoice)]
    return ReadFile(XML, "[Page 1]\n" + "\n".join(lines), lines_pdf(lines), invoice, xml_bytes)


def _read_email(data: bytes) -> ReadFile:
    message = email.message_from_bytes(data, policy=email.policy.default)
    if not message.get("From") and not message.get("Subject"):
        raise IntakeError("This file is not an e-mail.")
    body = message.get_body(preferencelist=("plain", "html"))
    content = body.get_content() if body is not None else ""
    if body is not None and body.get_content_subtype() == "html":
        content = html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"(?is)<(script|style).*?</\1>", " ", content)))
    attachments = [part.get_filename() or "" for part in message.iter_attachments()]
    lines = [
        f"From: {message.get('From', '')}",
        f"To: {message.get('To', '')}",
        f"Date: {message.get('Date', '')}",
        f"Subject: {message.get('Subject', '')}",
    ]
    if attachments:
        lines.append("Attachments (not read): " + ", ".join(name for name in attachments if name))
    lines += ["", *(line.rstrip() for line in str(content).splitlines())]
    return ReadFile(
        EMAIL,
        "[Page 1]\n" + "\n".join(lines),
        lines_pdf(lines),
        mail_from=str(message.get("From", "")),
        mail_to=str(message.get("To", "")),
    )


def read_file(filename: str, data: bytes) -> ReadFile:
    """Read an uploaded file by its kind. Raises IntakeError for what cannot be read."""
    media_type = MEDIA_TYPES.get(Path(filename).suffix.lower().lstrip("."))
    if media_type is None:
        raise IntakeError("Only PDF, JPG, PNG, EML, and XML files can be added.")
    if not data:
        raise IntakeError("The file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise IntakeError("The file is larger than 20 MB.")
    if media_type == XML:
        try:
            return _read_invoice_xml(data)
        except EInvoiceError as error:
            raise IntakeError(str(error)) from error
    if media_type == EMAIL:
        return _read_email(data)
    try:
        return _read_page_file(media_type, data)
    except (PdfDocumentError, ImageDocumentError) as error:
        raise IntakeError(str(error)) from error


def _read_page_file(media_type: str, data: bytes) -> ReadFile:
    """Read a picture or a PDF with the app's own readers."""
    if media_type in (JPEG, PNG):
        prepared = prepare_document_image(data)
        text = read_image_text(prepared.jpeg_bytes)
        if not text:
            raise IntakeError("No readable text was found in this photo.")
        return ReadFile(media_type, f"[Page 1]\n{text}", prepared.pdf_bytes)
    text = extract_pdf_text(data)
    if not text.strip():
        raise IntakeError("No readable text was found in this PDF.")
    xml_bytes = embedded_invoice_xml(data)
    if xml_bytes is not None:
        try:
            return ReadFile(PDF, text, data, parse_einvoice(xml_bytes), xml_bytes)
        except EInvoiceError:
            # A PDF with some other XML inside is read as a PDF.
            pass
    return ReadFile(PDF, text, data)


def _status(confidence: float, direction: str, complete: bool) -> str:
    sure = confidence >= SURE_ENOUGH and direction != UNKNOWN_DIRECTION and complete
    return AUTOMATIC if sure else NEEDS_REVIEW


def _analyse_invoice(
    read: ReadFile, profile: BusinessProfile | None, filename: str = ""
) -> tuple[str, str, float, str, Metadata]:
    """An e-invoice: every value is an element of its XML."""
    invoice = read.invoice
    assert invoice is not None
    shown = dict(invoice_lines(invoice))

    def value(label: str, shown_label: str) -> list[SourcedValue]:
        text = shown.get(shown_label, "")
        return [SourcedValue(label, text, 1, f"{shown_label}: {text}")] if text else []

    def own(name: str, vat_id: str) -> bool:
        ours = profile.vat_id if profile else ""
        return bool(ours and vat_id.replace(" ", "") == ours) or is_own(name, profile)

    if profile is None:
        direction, why = UNKNOWN_DIRECTION, "Without a business profile it is not known which party is the business."
    elif own(invoice.seller.name, invoice.seller.vat_id):
        direction, why = OUTGOING, "The seller is the business of the profile."
    elif own(invoice.buyer.name, invoice.buyer.vat_id):
        direction, why = INCOMING, "The buyer is the business of the profile."
    else:
        direction, why = UNKNOWN_DIRECTION, "Neither seller nor buyer matches the business profile."
    if direction == UNKNOWN_DIRECTION and (named := direction_of_filename(filename))[0] != UNKNOWN_DIRECTION:
        direction, why = named
    reasons = ["The file is a structured invoice; its category follows from its format.", why, *invoice.problems]
    metadata = Metadata(
        sender=next(iter(value("Sender", "Seller")), None),
        recipient=next(iter(value("Recipient", "Buyer")), None),
        references=[
            *value("Invoice number", "Invoice number"),
            *value("VAT ID", "Seller VAT ID"),
            *value("Tax number", "Seller tax number"),
            *value("Buyer reference", "Buyer reference"),
        ],
        dates=[*value("Invoice date", "Invoice date"), *value("Due date", "Due date")],
        amounts=[
            *value("Net amount", "Net amount"),
            *value("Tax amount", "Tax amount"),
            *value("Total amount", "Total amount"),
            *value("Amount due", "Amount due"),
        ],
        reasons=reasons,
        invoice_format=f"{invoice.standard} ({invoice.syntax})",
    )
    # The format decides the category; what can still be open is the rest.
    return E_INVOICE, direction, 1.0, _status(1.0, direction, not invoice.problems), metadata


def analyse(
    read: ReadFile, filename: str, profile: BusinessProfile | None
) -> tuple[str, str, float, str, Metadata]:
    """(category, direction, confidence, review status, metadata) of a read file."""
    if read.invoice is not None:
        return _analyse_invoice(read, profile, filename)
    classification = classify_text(read.text, filename)
    if read.media_type == EMAIL:
        sender = SourcedValue("Sender", read.mail_from, 1, f"From: {read.mail_from}") if read.mail_from else None
        recipient = SourcedValue("Recipient", read.mail_to, 1, f"To: {read.mail_to}") if read.mail_to else None
        # An address of the profile is the business itself.
        ours = profile.email if profile else ""
        own_name = (profile.business_name or profile.owner_name) if profile else ""
        if sender and ours and ours in read.mail_from.lower():
            sender = replace(sender, value=own_name)
        if recipient and ours and ours in read.mail_to.lower():
            recipient = replace(recipient, value=own_name)
    else:
        sender, recipient = find_parties(read.text)
    category = classification.category
    direction, why = find_direction(category, sender, recipient, profile, filename)
    if category == INVOICE:
        category = category_of_invoice(direction)
    elif category == REMINDER_OR_CREDIT and direction == UNKNOWN_DIRECTION:
        why += " A reminder or credit note can go either way."
    metadata = Metadata(
        sender=sender,
        recipient=recipient,
        references=find_references(read.text),
        dates=find_dates(read.text),
        amounts=find_amounts(read.text),
        reasons=[*classification.reasons, why],
    )
    complete = sender is not None and recipient is not None
    confidence = classification.confidence
    return category, direction, confidence, _status(confidence, direction, complete), metadata


def _summary(category: str, metadata: Metadata) -> str:
    """One line for the library: what the document is and between whom."""
    parts = [CATEGORY_LABELS[category]]
    if metadata.sender and metadata.recipient:
        parts.append(f"{metadata.sender.value} → {metadata.recipient.value}")
    total = next((amount for amount in metadata.amounts if amount.label in ("Total amount", "Amount due")), None)
    if total:
        parts.append(f"{total.label}: {total.value}")
    return " · ".join(parts)


def add_to_inbox(
    filename: str,
    data: bytes,
    profile: BusinessProfile | None,
    embeddings: OpenAIEmbeddings | None = None,
    embedding_model: str = "",
    database_path: Path = DATABASE_PATH,
) -> IntakeResult:
    """Read, classify, and save an upload in the workspace of database_path.

    Raises IntakeError for a file that cannot be read. Without embeddings
    the document is saved all the same and indexed later, when the library
    is next searched (document_search.embed_saved_documents).
    """
    document_id = hashlib.sha256(data).hexdigest()
    existing = get_business_document(document_id, database_path)
    if existing is not None:
        return IntakeResult(existing, duplicate=True)
    read = read_file(filename, data)
    category, direction, confidence, status, metadata = analyse(read, filename, profile)
    # A file saved earlier on the Documents page keeps its entry there.
    if get_document(document_id, database_path) is None:
        summary = _summary(category, metadata)
        save_document(document_id, filename, CATEGORY_LABELS[category], summary, read.pdf_bytes, database_path)
    indexed = False
    if embeddings is not None:
        # Only masked text, without phrases that try to instruct the AI,
        # is sent to be embedded, as for every other upload.
        masked, _ = prepare_for_ai(read.text, PiiMasker())
        index = build_document_index(embeddings, masked)
        save_document_embeddings(document_id, embedding_model, index.vectors, database_path, chunks=index.chunks)
        indexed = True
    saved = _record(
        document_id,
        read,
        (category, direction, confidence, status, metadata),
        # Kept apart only where neither the saved PDF nor the kept XML is the file.
        None if data in (read.pdf_bytes, read.invoice_xml) else data,
        profile,
        database_path,
    )
    return IntakeResult(saved, indexed=indexed)


def _record(
    document_id: str,
    read: ReadFile,
    analysed: tuple[str, str, float, str, Metadata],
    original_bytes: bytes | None,
    profile: BusinessProfile | None,
    database_path: Path,
) -> BusinessDocument:
    """Save the business row of a saved document, and what follows from it."""
    category, direction, confidence, status, metadata = analysed
    save_business_document(
        document_id,
        read.media_type,
        category,
        direction,
        confidence,
        status,
        metadata,
        original_bytes=original_bytes,
        invoice_xml=read.invoice_xml,
        database_path=database_path,
    )
    saved = get_business_document(document_id, database_path)
    assert saved is not None
    # An invoice, a credit note, or a reminder also gets its invoice row.
    record_invoice(saved, read.text, read.invoice, database_path)
    # And what is to be done by when: its deadlines (business_event_detection.py).
    record_events(saved, read.text, profile.owner_name if profile else "", database_path=database_path)
    # A policy, a lease, or another contract also gets what it states (contract_reading.py).
    record_contract(saved, read.text, database_path)
    return saved


def classify_saved_document(
    document_id: str,
    profile: BusinessProfile | None,
    database_path: Path = DATABASE_PATH,
) -> BusinessDocument | None:
    """Give a document saved without its business row (on the Documents page) that row.

    It is read and classified from its saved PDF as an upload to the inbox
    is, and keeps its entry in the library. Returns None for a document
    that has its row already or is not saved; raises IntakeError for one
    without readable text.
    """
    stored = get_document(document_id, database_path)
    if stored is None or get_business_document(document_id, database_path) is not None:
        return None
    try:
        read = _read_page_file(PDF, stored.pdf_bytes)
    except IntakeError:
        # A scan has no text layer; the text recognised when it was saved will do.
        saved_text = load_document_text(document_id, database_path)
        if not saved_text or saved_text[1] or not saved_text[0].strip():
            raise
        read = ReadFile(PDF, saved_text[0], stored.pdf_bytes)
    except (PdfDocumentError, ImageDocumentError) as error:
        raise IntakeError(str(error)) from error
    return _record(document_id, read, analyse(read, stored.filename, profile), None, profile, database_path)


def classify_saved_documents(profile: BusinessProfile | None, database_path: Path = DATABASE_PATH) -> int:
    """Give every saved document of the workspace that lacks one its business row.

    Returns how many were classified. Documents without readable text are
    left as they are.
    """
    classified = {document.document_id for document in list_business_documents(database_path)}
    count = 0
    for document in list_documents(database_path):
        if document.document_id in classified:
            continue
        try:
            if classify_saved_document(document.document_id, profile, database_path):
                count += 1
        except IntakeError:
            continue
    return count
