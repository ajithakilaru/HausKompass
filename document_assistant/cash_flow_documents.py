"""Transactions from the documents of the workspace: the bookings of a bank statement or a cash report.

A bank statement or a cash report saved in the inbox lists its bookings
as lines: a date, the text, and an amount. This module reads them, in
code and without a model, and writes them as a CSV file in memory, so
they go through the same import as an uploaded file
(cash_flow_import.py): every row is checked and shown before anything is
saved, possible duplicates are marked, and the import can be rolled back.

Two layouts are read:

- One booking on one line: "Buchungstag 16.11.2026 Valuta 16.11.2026
  Radteile Muster GmbH -476,00".
- A table read cell by cell, one cell to a line: the booking date (and a
  value date), the lines of its text, and its amount; in a cash report
  followed by the balance after it.

An amount with a sign (+285,00, -45,00) says itself whether money came
in or went out. An amount without one (a cash report with the columns
"Einnahme" and "Ausgabe") is told by the balance after it, compared with
the one before (from "Anfangsbestand" or "Alter Kontostand"). A booking
neither tells is left out and counted, never guessed.

The type is taken from the words of the text: "Privatentnahme" is a
private withdrawal, "Privateinlage" an owner contribution, and
"Geldtransit", "Bareinzahlung", or "Umbuchung" a transfer between the
business's own accounts, and "Kaution" a deposit, paid or returned by
its sign; anything else is income or an expense by its
sign. The person can correct every row in the preview.

A cash report (Kassenbericht, Kassenbuch) is the cash box; any other
statement is the bank account. The import saves each booking on it, so
the balance of each account can be counted.
"""

import csv
import io
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

from document_assistant.business_documents import BANK, PAYMENT_RECORD, BusinessDocument, list_business_documents
from document_assistant.cash_flow import BANK_ACCOUNT, CASH_BOX
from document_assistant.cash_flow_csv import (
    AMOUNT,
    DATE,
    DESCRIPTION,
    TYPE,
    CsvFile,
    read_csv,
)
from document_assistant.document_store import DATABASE_PATH, get_document
from document_assistant.pdf_reader import PdfDocumentError, extract_pdf_text

# The columns of the CSV file the bookings are written to, and which field each holds.
HEADERS = ("Datum", "Betrag", "Art", "Verwendungszweck")
MAPPING = {DATE: "Datum", AMOUNT: "Betrag", TYPE: "Art", DESCRIPTION: "Verwendungszweck"}

_DATE = r"\d{2}\.\d{2}\.\d{4}"
_NUMBER = r"\d{1,3}(?:\.\d{3})*,\d{2}"
_SIGN = r"[+\-−–]"
_CURRENCY = r"(?:\s?(?:EUR|€))?"
_DATE_LINE = re.compile(rf"^{_DATE}$")
_AMOUNT_LINE = re.compile(rf"^({_SIGN})?\s?({_NUMBER}){_CURRENCY}$")
_ONE_LINE = re.compile(
    rf"^(?:Buchungstag\s+|Buchung\s+)?({_DATE})\s+(.+?)\s+({_SIGN})\s?({_NUMBER}){_CURRENCY}$", re.IGNORECASE
)
_VALUE_DATE = re.compile(rf"^(?:(?:Valuta|Wert(?:stellung)?)\s+)?{_DATE}\s*", re.IGNORECASE)
_OPENING = re.compile(r"anfangsbestand|alter kontostand|kontostand alt|saldo alt|alter saldo|vortrag", re.IGNORECASE)
_PAGE = re.compile(r"^\[Page \d+\]$")
# A booking whose amount has not come after this many lines of text is no booking (a letterhead, a footer).
_MOST_TEXT_LINES = 8
# Words of the text that name the type, as the import reads it (cash_flow_csv.parse_type).
_TYPE_WORDS = (
    (re.compile(r"privatentnahme|\bentnahme\b", re.IGNORECASE), "Privatentnahme"),
    (re.compile(r"privateinlage|\beinlage\b", re.IGNORECASE), "Privateinlage"),
    (re.compile(r"geldtransit|bareinzahlung|barauszahlung|umbuchung|übertrag", re.IGNORECASE), "Umbuchung"),
)
# A deposit: paid when the money went out, returned when it came back.
_DEPOSIT = re.compile(r"kaution", re.IGNORECASE)
# Words at the head of a document that make it a record of the cash box, not of the bank account.
_CASH_RECORD = re.compile(
    r"kassenbericht|kassenbuch|barkasse|handkasse|cash report|cash book|petty cash", re.IGNORECASE
)
_HEAD_LINES = 12


@dataclass(frozen=True)
class Booking:
    """One booking of a statement: its date, the amount with its sign, and its text."""

    day: date
    amount: Decimal
    text: str

    @property
    def type_word(self) -> str:
        """The type in the words the import reads: from the text, or else from the sign."""
        for pattern, word in _TYPE_WORDS:
            if pattern.search(self.text):
                return word
        if _DEPOSIT.search(self.text):
            return "Kaution" if self.amount < 0 else "Kautionsrückzahlung"
        return "Einnahme" if self.amount > 0 else "Ausgabe"


@dataclass(frozen=True)
class Statement:
    """The bookings read from a document, and how many were left out because their direction was not shown."""

    bookings: tuple[Booking, ...] = ()
    left_out: int = 0
    # The account the bookings are on: CASH_BOX for a cash report, else BANK_ACCOUNT.
    account: str = BANK_ACCOUNT


@dataclass
class _Open:
    day: date
    texts: list[str] = field(default_factory=list)
    sign: str = ""
    amount: Decimal | None = None
    balance: Decimal | None = None


def _number(text: str) -> Decimal:
    return Decimal(text.replace(".", "").replace(",", "."))


def _day(text: str) -> date | None:
    try:
        return datetime.strptime(text, "%d.%m.%Y").date()
    except ValueError:
        return None


def read_bookings(text: str) -> Statement:
    """The bookings of the text of a bank statement or a cash report (see the module's description)."""
    bookings: list[Booking] = []
    left_out = 0
    balance: Decimal | None = None
    opening_next = False
    current: _Open | None = None

    def close() -> None:
        nonlocal left_out, balance, current
        found, current = current, None
        if found is None or found.amount is None:
            return
        if found.sign:
            signed = -found.amount if found.sign != "+" else found.amount
        elif found.balance is not None and balance is not None and abs(found.balance - balance) == found.amount:
            signed = found.balance - balance
        else:
            left_out += 1
            signed = None
        if found.balance is not None:
            balance = found.balance
        elif signed is not None and balance is not None:
            balance += signed
        if signed:
            bookings.append(Booking(found.day, signed, " ".join(found.texts)))

    for raw in text.splitlines():
        line = " ".join(raw.split())
        if not line:
            continue
        if _PAGE.match(line):
            if current is not None and current.amount is None:
                current = None
            continue
        if current is None and _OPENING.search(line):
            stated = re.search(rf"({_SIGN})?\s?({_NUMBER}){_CURRENCY}\s*$", line)
            if stated and not line.rstrip().endswith(":"):
                balance = _number(stated.group(2)) * (-1 if stated.group(1) in ("-", "−", "–") else 1)
            else:
                opening_next = True
            continue
        amount = _AMOUNT_LINE.match(line)
        if opening_next and amount:
            balance = _number(amount.group(2)) * (-1 if amount.group(1) in ("-", "−", "–") else 1)
            opening_next = False
            continue
        opening_next = False
        one_line = _ONE_LINE.match(line)
        if one_line and (current is None or current.amount is not None):
            close()
            day = _day(one_line.group(1))
            if day is not None:
                sign, value = one_line.group(3), _number(one_line.group(4))
                current = _Open(day, [_VALUE_DATE.sub("", one_line.group(2)).strip()], sign, value)
                close()
            continue
        if _DATE_LINE.match(line):
            day = _day(line)
            if current is not None and current.amount is None:
                # A value date right after the booking date, or a date in the text.
                if current.texts:
                    current.texts.append(line)
                continue
            close()
            if day is not None:
                current = _Open(day)
            continue
        if amount:
            if current is None:
                continue
            if current.amount is None:
                current.sign, current.amount = amount.group(1) or "", _number(amount.group(2))
            elif current.balance is None and not amount.group(1):
                current.balance = _number(amount.group(2))
            continue
        if current is None:
            continue
        if current.amount is not None:
            close()
            continue
        current.texts.append(line)
        if len(current.texts) > _MOST_TEXT_LINES:
            current = None
    close()
    head = " ".join(text.splitlines()[:_HEAD_LINES])
    return Statement(tuple(bookings), left_out, CASH_BOX if _CASH_RECORD.search(head) else BANK_ACCOUNT)


def _amount_text(amount: Decimal) -> str:
    """-1100.00 as "-1.100,00", the German way the import is told to read."""
    return f"{amount:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")


def statement_csv(filename: str, statement: Statement) -> CsvFile:
    """The bookings as a CSV file for the import, named after the document they were read from."""
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, delimiter=";", lineterminator="\n")
    writer.writerow(HEADERS)
    for booking in statement.bookings:
        writer.writerow(
            (booking.day.strftime("%d.%m.%Y"), _amount_text(booking.amount), booking.type_word, booking.text)
        )
    return read_csv(buffer.getvalue().encode("utf-8"), f"{Path(filename).name}.csv")


def document_statement(document: BusinessDocument, database_path: Path = DATABASE_PATH) -> Statement:
    """The bookings of a saved document; none when its file cannot be read."""
    saved = get_document(document.document_id, database_path)
    if saved is None or not saved.pdf_bytes:
        return Statement()
    try:
        return read_bookings(extract_pdf_text(saved.pdf_bytes))
    except PdfDocumentError:
        return Statement()


def statements_in_documents(
    database_path: Path = DATABASE_PATH, known: dict[str, Statement] | None = None
) -> list[tuple[BusinessDocument, Statement]]:
    """The documents of the workspace that list bookings, bank records first, each with its bookings.

    known keeps what was read by document ID (the hash of the file), so a
    document is read once; it is filled as documents are read.
    """
    known = {} if known is None else known
    found = []
    for document in list_business_documents(database_path):
        if document.filename.casefold().endswith(".xml"):
            continue
        if document.document_id not in known:
            known[document.document_id] = document_statement(document, database_path)
        statement = known[document.document_id]
        if statement.bookings:
            found.append((document, statement))
    found.sort(key=lambda pair: (pair[0].category not in (BANK, PAYMENT_RECORD), pair[0].filename.casefold()))
    return found
