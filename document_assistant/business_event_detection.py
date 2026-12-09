"""Find the deadlines of business documents, in code.

No model is asked. A date becomes an event in one of three ways, and the
event says which:

- Stated: a line of the document names the date ("Fällig am 10.11.2026",
  "Zahlbar bis ...", "Vertragsablauf: ...").
- Calculated from terms in the document: a last day to cancel from the
  end of a contract and the period of notice it states, the end of a
  minimum term from its start and its length, the next yearly date of a
  contract that says it renews.
- Calculated by a legal rule (business_rules.py): the objection period of
  a tax notice. Only for a notice that names the objection, and only by a
  rule version that was checked against the law.

What cannot be found is not made up. A notice without a date gets an
event without a due date and a flag that says so; a contract without a
period of notice gets no last day to cancel. Nothing follows from the
kind of business alone: every event has a document and a line.
"""

import re
from datetime import date, timedelta
from pathlib import Path

from document_assistant.business_classifier import _lines
from document_assistant.business_documents import (
    AUTHORITY,
    BANK,
    COMMERCIAL_RENT,
    CONTRACT,
    INCOMING,
    LIABILITY_INSURANCE,
    NEEDS_REVIEW,
    OTHER,
    OUTGOING,
    PAYMENT_RECORD,
    PROPERTY_INSURANCE,
    REGISTRATION,
    SUBSCRIPTION,
    TAX_OFFICE,
    BusinessDocument,
    list_business_documents,
)
from document_assistant.business_events import (
    AUTHORITY_REQUEST,
    CALCULATED,
    CANCELLATION,
    CONTRACT_PAYMENT,
    CUSTOMER_PAYMENT,
    DOCUMENT_REQUEST,
    EARLY_OFFSETS,
    FLAG_NO_NOTICE_DATE,
    FLAG_NO_NOTICE_PERIOD,
    FLAG_NO_RULE,
    FLAG_PAYMENT_TERM,
    FLAG_RECEIPT,
    FLAG_REGIONAL,
    FLAG_REVIEW,
    FLAG_TERM,
    FLAG_YEARLY,
    HIGH,
    INSURANCE_RENEWAL,
    INVOICE_PAYMENT,
    LEASE_DATE,
    LEGAL_RULE,
    LOW,
    MEDIUM,
    OBJECTION_PERIOD,
    PAID_NOTE,
    PRICE_ADJUSTMENT,
    SET_BY_USER,
    STATED,
    TAX_PAYMENT,
    TAX_RESPONSE,
    TERM_END,
    URGENT_OFFSETS,
    NewEvent,
    add_events,
    event_by_key,
    follow_source,
    mark_scanned,
    scanned_documents,
)
from document_assistant.business_rules import objection_deadline
from document_assistant.document_store import DATABASE_PATH, get_document, resolve_database_path
from document_assistant.due_dates import add_to_date, next_yearly_date
from document_assistant.invoice_checks import _key, amount_to_pay, follow_ups, original_of
from document_assistant.invoice_reading import CALCULATED as CALCULATED_SOURCE
from document_assistant.invoices import (
    INVOICE,
    INVOICE_CATEGORIES,
    PAID,
    REMINDER,
    Invoice,
    list_invoices,
    money,
    written_dates,
)
from document_assistant.pdf_reader import PdfDocumentError, extract_pdf_text
from document_assistant.sync_guard import run_when_changed

_Line = tuple[int, str]

_DUE = r"fällig|zahlbar bis|zu zahlen bis|zahlen sie (?:bitte )?bis|spätestens"
_REQUEST = (
    r"einzureichen|einreichen|vorzulegen|vorlegen|stellungnahme|äußern|mitzuteilen|mitteilen|"
    r"rückantwort|antworten|antwort|nachzureichen|nachreichen|übersenden|zurückzusenden|auszufüllen|rückmeldung|"
    r"reichen sie|senden sie|teilen sie"
)
_BY_A_DAY = r"bis zum|bis spätestens|spätestens|\bbis\b|frist"
_OBJECTION = r"rechtsbehelfsbelehrung|\beinspruch\b"
_NOTICE = r"\bbescheid\b|bescheid über|steuerbescheid|festsetzung"
_LETTER_DATE = r"^(?:datum|bescheiddatum|datum des bescheids|ausstellungsdatum)\b|, den \d"
_CONTRACT_END = (
    r"ablauf|hauptfälligkeit|vertragsende|läuft bis|endet am|endet zum|laufzeit bis|befristet bis|"
    r"mietende|verlängert sich (?:am|zum)"
)
_RENEWS = r"verlängert sich|verlängerung um|stillschweigend"
_START = r"lieferbeginn|vertragsbeginn|versicherungsbeginn|mietbeginn|\bbeginn\b"
_TERM = re.compile(r"(?:mindest(?:vertrags)?laufzeit|laufzeit)\D{0,20}(\d{1,2})\s+(monat|jahr)", re.IGNORECASE)
_NUMBER_WORDS = {"ein": 1, "einem": 1, "einen": 1, "zwei": 2, "drei": 3, "vier": 4, "sechs": 6, "zwölf": 12}
_NOTICE_PERIOD = re.compile(
    r"kündigungsfrist\D{0,30}?(\d{1,2}|" + "|".join(_NUMBER_WORDS) + r")\s+(tag|woche|monat)",
    re.IGNORECASE,
)
_PRICE = (
    r"preisanpassung|preiserhöhung|preisänderung|erhöht sich|neuer preis|neuer beitrag|beitragsanpassung|"
    r"staffelmiete|mieterhöhung|indexanpassung"
)
_OPTION = r"\boption\b|optionsrecht"
_CANCEL = r"kündig"
_CANCEL_BY = r"kündigung\D{0,60}?(?:spätestens|bis zum|bis spätestens)"
_UNITS = {"tag": "days", "woche": "weeks", "monat": "months", "jahr": "years"}
_WITH_TERMS = (LIABILITY_INSURANCE, PROPERTY_INSURANCE, SUBSCRIPTION, COMMERCIAL_RENT, CONTRACT)


def _dated(lines: list[_Line], pattern: str, without: str = "") -> list[tuple[int, str, date]]:
    """(page, line, date) of the lines that match a pattern and state a date.

    The date is the first one after the words that matched: "Mietbeginn: 01.09.2026.
    Befristet bis zum 31.08.2028." ends on the second date, not the first.
    """
    found = []
    for page, line in lines:
        lowered = line.lower()
        match = re.search(pattern, lowered)
        if match is None or (without and re.search(without, lowered)):
            continue
        if days := written_dates(line[match.start() :]) or written_dates(line):
            found.append((page, line, days[0]))
    return found


def _subject(document: BusinessDocument) -> str:
    """Who a document is from, or its file name: what an event is shown with."""
    sender = document.metadata.sender
    return sender.value if sender else document.filename


class _Finder:
    """Collects the events of one document; all share its file, subject, and doubts."""

    def __init__(self, document: BusinessDocument) -> None:
        self.document = document
        self.review = document.review_status == NEEDS_REVIEW
        self.events: list[NewEvent] = []

    def add(
        self,
        event_type: str,
        page: int | None,
        passage: str,
        due: date | None,
        basis: str = STATED,
        *,
        trigger: date | None = None,
        priority: str = MEDIUM,
        confidence: float = 0.9,
        offsets: tuple[int, ...] = (7, 1),
        flags: tuple[str, ...] = (),
        rule: tuple[str, str] = ("", ""),
        detail: str = "",
    ) -> None:
        if self.review:
            confidence, flags = confidence - 0.2, (*flags, FLAG_REVIEW)
        self.events.append(
            NewEvent(
                key=f"{event_type}|{self.document.document_id}|{due.isoformat() if due else 'no-date'}",
                event_type=event_type,
                document_id=self.document.document_id,
                filename=self.document.filename,
                subject=" · ".join(part for part in (_subject(self.document), detail) if part),
                page=page,
                passage=passage,
                trigger_date=trigger,
                due_date=due,
                date_basis=basis,
                priority=priority,
                confidence=confidence,
                reminder_offsets=offsets,
                rule_id=rule[0],
                rule_version=rule[1],
                flags=flags,
            )
        )


def _letter_date(lines: list[_Line]) -> tuple[int, str, date] | None:
    return next(iter(_dated(lines, _LETTER_DATE, without=_DUE)), None)


def _tax_office(finder: _Finder, lines: list[_Line]) -> None:
    payments = _dated(lines, _DUE, without=_REQUEST)
    for page, line, due in payments:
        finder.add(TAX_PAYMENT, page, line, due, priority=HIGH, offsets=URGENT_OFFSETS)
    paid_lines = {line for _, line, _ in payments}
    for page, line, due in _dated(lines, _BY_A_DAY):
        if line not in paid_lines and re.search(_REQUEST, line.lower()):
            finder.add(TAX_RESPONSE, page, line, due, priority=HIGH, offsets=URGENT_OFFSETS)
    text = "\n".join(line for _, line in lines).lower()
    objection = next(((page, line) for page, line in lines if re.search(_OBJECTION, line.lower())), None)
    # Only a notice that names the objection has an objection period.
    if objection is None or not re.search(_NOTICE, text):
        return
    dated = _letter_date(lines)
    if dated is None:
        finder.add(
            OBJECTION_PERIOD, objection[0], objection[1], None, LEGAL_RULE,
            priority=HIGH, confidence=0.3, offsets=URGENT_OFFSETS, flags=(FLAG_NO_NOTICE_DATE,),
        )  # fmt: skip
        return
    page, line, posted = dated
    deadline = objection_deadline(posted)
    if deadline is None:
        finder.add(
            OBJECTION_PERIOD, page, line, None, LEGAL_RULE,
            trigger=posted, priority=HIGH, confidence=0.3, offsets=URGENT_OFFSETS, flags=(FLAG_NO_RULE,),
        )  # fmt: skip
        return
    finder.add(
        OBJECTION_PERIOD, page, line, deadline.due, LEGAL_RULE,
        trigger=posted, priority=HIGH, confidence=0.6, offsets=URGENT_OFFSETS,
        flags=(FLAG_RECEIPT, FLAG_REGIONAL), rule=(deadline.rule.rule_id, deadline.rule.version),
    )  # fmt: skip


def _authority(finder: _Finder, lines: list[_Line]) -> None:
    """Letters of chambers and authorities, and about the business registration."""
    for page, line, due in _dated(lines, f"{_DUE}|{_BY_A_DAY}"):
        lowered = line.lower()
        if re.search(_DUE, lowered) or re.search(_REQUEST, lowered):
            finder.add(AUTHORITY_REQUEST, page, line, due, priority=HIGH, offsets=URGENT_OFFSETS)


def _notice_period(lines: list[_Line]) -> tuple[int, str, int, str] | None:
    """(page, line, number, unit) of the period of notice a document states."""
    for page, line in lines:
        if match := _NOTICE_PERIOD.search(line):
            number = match.group(1).lower()
            amount = int(number) if number.isdigit() else _NUMBER_WORDS[number]
            return page, line, amount, _UNITS[match.group(2).lower()]
    return None


def _contract_terms(finder: _Finder, lines: list[_Line], today: date) -> None:
    """The end or renewal of a contract, and the last day to cancel before it."""
    category = finder.document.category
    end_type = {
        LIABILITY_INSURANCE: INSURANCE_RENEWAL,
        PROPERTY_INSURANCE: INSURANCE_RENEWAL,
        COMMERCIAL_RENT: LEASE_DATE,
    }.get(category, TERM_END)
    text = "\n".join(line for _, line in lines).lower()
    notice = _notice_period(lines)
    # "Die Kündigung muss spätestens am 30.11.2026 zugehen": the last day to cancel, stated.
    cancel_by = _dated(lines, _CANCEL_BY, without=_PRICE)
    end: tuple[int, str, date] | None = next(iter(_dated(lines, _CONTRACT_END, without=_PRICE)), None)
    basis, confidence = STATED, 0.9
    flags: tuple[str, ...] = ()
    years_on = 0
    if end is None:
        # No end is stated: the end of a minimum term from its start and its length.
        start = next(iter(_dated(lines, _START, without=_PRICE)), None)
        term = next(((page, line, match) for page, line in lines if (match := _TERM.search(line))), None)
        if start is None or term is None:
            _stated_cancellation(finder, cancel_by, 0)
            return
        page, line, match = term
        length = add_to_date(start[2], int(match.group(1)), _UNITS[match.group(2).lower()])
        end = (page, f"{start[1]} · {line}", length - timedelta(days=1))
        basis, flags, confidence = CALCULATED, (FLAG_TERM,), 0.7
    elif end[2] < today and re.search(_RENEWS, text):
        renewed = next_yearly_date(end[2], today)
        years_on = renewed.year - end[2].year
        end = (end[0], end[1], renewed)
        basis, flags, confidence = CALCULATED, (FLAG_YEARLY,), 0.6
    page, line, day = end
    if notice is None and not cancel_by:
        flags = (*flags, FLAG_NO_NOTICE_PERIOD)
    finder.add(
        end_type, page, line, day, basis, priority=LOW, confidence=confidence, offsets=EARLY_OFFSETS, flags=flags
    )
    if cancel_by:
        # A day the document states wins over one calculated from a period of notice.
        _stated_cancellation(finder, cancel_by, years_on, trigger=day)
    elif notice is not None:
        notice_page, notice_line, amount, unit = notice
        last_day = add_to_date(day, -amount, unit)
        finder.add(
            CANCELLATION, notice_page, f"{line} · {notice_line}" if notice_line != line else line, last_day,
            CALCULATED, trigger=day, confidence=min(confidence, 0.7), offsets=EARLY_OFFSETS,
            flags=(*(flag for flag in flags if flag != FLAG_NO_NOTICE_PERIOD), FLAG_TERM),
        )  # fmt: skip


def _stated_cancellation(
    finder: _Finder, cancel_by: list[tuple[int, str, date]], years_on: int, trigger: date | None = None
) -> None:
    """The last days to cancel the document states; moved on as many years as the end it belongs to."""
    for page, line, day in cancel_by:
        if years_on:
            finder.add(
                CANCELLATION, page, line, add_to_date(day, years_on, "years"), CALCULATED, trigger=trigger,
                confidence=0.6, offsets=EARLY_OFFSETS, flags=(FLAG_YEARLY,),
            )  # fmt: skip
        else:
            finder.add(CANCELLATION, page, line, day, trigger=trigger, offsets=EARLY_OFFSETS)


_AMOUNT = re.compile(r"\d{1,3}(?:\.\d{3})*,\d{2}\s?(?:€|EUR\b)")


def _payments(finder: _Finder, lines: list[_Line]) -> None:
    """Amounts a contract asks to pay by a day: a deposit, a one-off fee. Not the last day to cancel."""
    for page, line, day in _dated(lines, _DUE, without=f"{_CANCEL}|{_PRICE}"):
        # The amount, as the line writes it, is shown with the event: "Kaution: 1.260,00 EUR".
        amount = _AMOUNT.search(line)
        finder.add(
            CONTRACT_PAYMENT, page, line, day, priority=HIGH, offsets=URGENT_OFFSETS,
            detail=amount.group(0) if amount else "",
        )  # fmt: skip


def _requests(finder: _Finder, lines: list[_Line]) -> None:
    """What any other document asks to be done by a day: return a form, send a document."""
    for page, line, day in _dated(lines, _BY_A_DAY, without=_CANCEL):
        if re.search(_REQUEST, line.lower()):
            finder.add(DOCUMENT_REQUEST, page, line, day, offsets=URGENT_OFFSETS)


def _prices_and_options(finder: _Finder, lines: list[_Line]) -> None:
    for page, line, day in _dated(lines, _PRICE):
        finder.add(PRICE_ADJUSTMENT, page, line, day, offsets=EARLY_OFFSETS)
    if finder.document.category == COMMERCIAL_RENT:
        for page, line, day in _dated(lines, _OPTION, without=_PRICE):
            finder.add(LEASE_DATE, page, line, day, offsets=EARLY_OFFSETS)


def detect_document_events(document: BusinessDocument, text: str, today: date | None = None) -> list[NewEvent]:
    """The events of a business document that is not an invoice, from its text."""
    today = today or date.today()
    finder = _Finder(document)
    lines = _lines(text)
    if document.category == TAX_OFFICE:
        _tax_office(finder, lines)
    elif document.category in (AUTHORITY, REGISTRATION):
        _authority(finder, lines)
    elif document.category in _WITH_TERMS:
        _contract_terms(finder, lines, today)
        _payments(finder, lines)
        _prices_and_options(finder, lines)
    elif document.category in (OTHER, BANK, PAYMENT_RECORD):
        _requests(finder, lines)
    # One event for one thing: the same type and day once per document.
    return list({event.key: event for event in finder.events}.values())


def _invoice_key(event_type: str, invoice: Invoice, number: str) -> str:
    """Names the invoice, not the file: a second file of it is the same event."""
    return f"{event_type}|{_key(invoice.value('supplier'))}|{_key(number) or invoice.document_id}"


def invoice_events(invoices: list[Invoice]) -> list[NewEvent]:
    """The payment dates of invoices that are not marked as paid."""
    events = []
    for invoice in invoices:
        if invoice.direction not in (INCOMING, OUTGOING):
            continue
        if invoice.kind == INVOICE:
            if invoice.payment_status == PAID:
                continue
            number = invoice.value("number")
            reminders = [other for other in follow_ups(invoice, invoices) if other.kind == REMINDER]
        elif invoice.kind == REMINDER and invoice.direction == INCOMING and original_of(invoice, invoices) is None:
            # A reminder for an invoice that is not here is the only trace of what is owed.
            number = invoice.value("related_number")
            reminders = [invoice]
        else:
            continue
        # The day to pay is the one the latest reminder sets, if it sets a later one.
        dated = [(day, other) for other in reminders if (day := other.day("due_date")) is not None]
        latest = max(dated, key=lambda pair: pair[0], default=None)
        due = invoice.day("due_date")
        shown = invoice
        if latest and "due_date" not in invoice.corrected and (due is None or latest[0] > due):
            due, shown = latest
        if due is None:
            continue
        event_type = INVOICE_PAYMENT if invoice.direction == INCOMING else CUSTOMER_PAYMENT
        source = shown.sources.get("due_date")
        calculated = source is not None and source.label == CALCULATED_SOURCE
        corrected = "due_date" in shown.corrected
        party = invoice.value("supplier" if invoice.direction == INCOMING else "customer")
        # What is still to pay, as the Invoices page shows it: after part payments, with a reminder's fees.
        parts = [number, party, money(amount_to_pay(invoice, invoices), invoice.currency)]
        events.append(
            NewEvent(
                key=_invoice_key(event_type, invoice, number),
                event_type=event_type,
                document_id=shown.document_id,
                filename=shown.filename,
                subject=" · ".join(part for part in parts if part),
                page=source.page if source else None,
                passage=source.quote if source else "",
                trigger_date=invoice.day("invoice_date"),
                due_date=due,
                date_basis=SET_BY_USER if corrected else CALCULATED if calculated else STATED,
                priority=HIGH if reminders else MEDIUM,
                confidence=1.0 if shown.has_invoice_xml or corrected else 0.7 if calculated else 0.9,
                flags=(FLAG_PAYMENT_TERM,) if calculated and not corrected else (),
            )
        )
    return events


def _sync_invoices(responsible: str, database_path: Path) -> int:
    invoices = list_invoices(database_path)
    found = invoice_events(invoices)
    added = add_events(found, responsible, database_path)
    for event in found:
        # The event follows its invoice: a corrected due date, a reminder that arrived.
        if known := event_by_key(event.key, database_path):
            follow_source(
                known.event_id,
                due_date=event.due_date,
                priority=event.priority,
                database_path=database_path,
                source=event,
            )
    for invoice in invoices:
        if invoice.kind != INVOICE or invoice.payment_status != PAID:
            continue
        for event_type in (INVOICE_PAYMENT, CUSTOMER_PAYMENT):
            if known := event_by_key(_invoice_key(event_type, invoice, invoice.value("number")), database_path):
                follow_source(known.event_id, completed_note=PAID_NOTE, database_path=database_path)
    return added


def record_events(
    document: BusinessDocument,
    text: str,
    responsible: str = "",
    today: date | None = None,
    database_path: Path = DATABASE_PATH,
) -> int:
    """Look through a document that was just added; return how many events were new."""
    added = 0
    if document.category not in INVOICE_CATEGORIES:
        added = add_events(detect_document_events(document, text, today), responsible, database_path)
    mark_scanned(document.document_id, database_path)
    return added


def sync_business_events(
    responsible: str = "",
    today: date | None = None,
    database_path: Path = DATABASE_PATH,
) -> int:
    """Bring the events up to date with the workspace's documents; return how many were new.

    Documents are looked through when they are added. This catches the
    rest, from the saved PDF: documents added before events existed.
    Invoices are compared each time, because their due date and payment
    status can change. Skipped when nothing was written since the last
    sync for the same day and person (sync_guard.py).
    """
    return run_when_changed(
        "business_events",
        resolve_database_path(database_path),
        lambda: _sync_business_events(responsible, today, database_path),
        responsible,
        today or date.today(),
    )


def _sync_business_events(responsible: str, today: date | None, database_path: Path) -> int:
    scanned = scanned_documents(database_path)
    added = 0
    for document in list_business_documents(database_path):
        if document.document_id in scanned:
            continue
        saved = get_document(document.document_id, database_path)
        try:
            text = extract_pdf_text(saved.pdf_bytes) if saved else ""
        except PdfDocumentError:
            text = ""
        added += record_events(document, text, responsible, today, database_path)
    return added + _sync_invoices(responsible, database_path)
