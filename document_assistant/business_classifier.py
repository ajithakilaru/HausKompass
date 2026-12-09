"""Classify a business document and read its key values, in code.

No model is asked. The category comes from words that are typical of a
kind of document, each with a weight; the confidence says how clearly the
words point to one category rather than another. Values are read only
from lines that say what they are ("Rechnungsnummer: ...", "zahlbar bis
..."), and each keeps the line it came from, so nothing is made up and
everything can be checked against the document.

Rules like these are wrong sometimes. That is what the review status is
for: a document the rules are not sure about is marked for a person to
look at, and a person's decision always replaces the rules'.
"""

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from document_assistant.business_documents import (
    AUTHORITY,
    BANK,
    COMMERCIAL_RENT,
    CONTRACT,
    CUSTOMER_INVOICE,
    INCOMING,
    LIABILITY_INSURANCE,
    OTHER,
    OUTGOING,
    PAYMENT_RECORD,
    PROPERTY_INSURANCE,
    REGISTRATION,
    REMINDER_OR_CREDIT,
    SUBSCRIPTION,
    SUPPLIER_INVOICE,
    TAX_OFFICE,
    UNKNOWN_DIRECTION,
    SourcedValue,
)
from document_assistant.business_profile import BusinessProfile

# An invoice before it is known who issued it.
INVOICE = "invoice"
# Each category's typical words with a weight: 5 names the document, 3 is
# strong, 1 only supports. Matched against the text in lower case.
_RULES: dict[str, list[tuple[int, str]]] = {
    REGISTRATION: [
        (5, r"gewerbe-?\s?(?:an|um|ab)meldung"),
        (3, r"gewerbeschein|gewerbeamt|§\s?14\s?gewo|gewerbeordnung"),
        (3, r"fragebogen zur steuerlichen erfassung"),
        (1, r"betriebsstätte|angemeldete tätigkeit|beginn der (?:angemeldeten )?tätigkeit"),
    ],
    TAX_OFFICE: [
        # The office as sender, at the start of a line of the letterhead ("Finanzamt Musterbach").
        (5, r"(?m)^finanzamt\b"),
        (3, r"umsatzsteuer-?voranmeldung|\bsteuerbescheid\b|\bbescheid über\b|vorauszahlungsbescheid"),
        # Only named in the text: a tax adviser's letter about the office's request is not the office's.
        (1, r"\bfinanzamt|rechtsbehelfsbelehrung|\beinspruch\b|festsetzung|vorauszahlung|veranlagung"),
    ],
    INVOICE: [
        (5, r"\brechnung\b|\binvoice\b"),
        (3, r"rechnungs(?:nummer|-?nr)|rechnungsdatum|invoice (?:no|number)"),
        (1, r"leistungsdatum|lieferdatum|leistungszeitraum|nettobetrag|zahlbar bis|zahlungsziel"),
    ],
    BANK: [
        (5, r"kontoauszug|account statement"),
        (3, r"alter (?:konto)?stand|neuer (?:konto)?stand|buchungstag|\bvaluta\b"),
        (1, r"\bsaldo\b|\bumsätze\b|geschäftskonto|\biban\b"),
    ],
    COMMERCIAL_RENT: [
        (5, r"gewerbe(?:raum)?mietvertrag|mietvertrag über gewerb|mietvertrag für gewerb"),
        (3, r"\bmietvertrag\b|geschäftsräume|gewerberäume|büroräume|ladenlokal"),
        (1, r"\bvermieter\b|\bmieter\b|mietzins|kaltmiete|nebenkosten|mietbeginn|kaution"),
    ],
    LIABILITY_INSURANCE: [
        (5, r"betriebshaftpflicht|berufshaftpflicht|vermögensschaden-?haftpflicht"),
        (3, r"versicherungsschein|haftpflichtversicherung"),
        (1, r"versicherungsnehmer|versicherungsnummer|deckungssumme|versicherungssumme|selbstbeteiligung"),
    ],
    PROPERTY_INSURANCE: [
        (5, r"inhaltsversicherung|geschäftsinhalt|gebäudeversicherung|sachversicherung|glasversicherung"),
        (5, r"betriebsunterbrechungsversicherung|elektronikversicherung|feuerversicherung"),
        (1, r"leitungswasser|einbruchdiebstahl|versicherungsort|neuwert"),
    ],
    CONTRACT: [
        (5, r"\b(?:rahmenvertrag|dienstleistungsvertrag|werkvertrag|liefervertrag|kaufvertrag|kooperationsvertrag)"),
        (3, r"\bvertrag\b|\bauftraggeber\b|\bauftragnehmer\b"),
        (1, r"vertragsgegenstand|vertragslaufzeit|kündigungsfrist|vergütung|§\s?1\b"),
    ],
    SUBSCRIPTION: [
        (5, r"abonnement|\babo\b|stromliefer|gasliefer|energieliefer|mobilfunkvertrag|internetanschluss"),
        (3, r"vertragsbestätigung|auftragsbestätigung|\btarif\b|\blizenz\b|software-?abo"),
        (1, r"mindestlaufzeit|monatlich|abschlag|grundpreis|arbeitspreis|verlängert sich"),
    ],
    AUTHORITY: [
        (5, r"industrie- und handelskammer|\bihk\b|handwerkskammer|\bhwk\b|berufsgenossenschaft"),
        (3, r"kammerbeitrag|beitragsbescheid|ordnungsamt|gewerbeaufsicht|landratsamt|stadtverwaltung"),
        (1, r"mitgliedsnummer|\bbehörde\b|pflichtmitglied|\bbeitragsjahr\b"),
    ],
    REMINDER_OR_CREDIT: [
        (7, r"\bmahnung\b|zahlungserinnerung|payment reminder"),
        (7, r"\bgutschrift\b|rechnungskorrektur|stornorechnung|credit note"),
        (1, r"mahngebühr|\bverzug\b|bereits fällig|noch nicht beglichen|offener betrag|wird gutgeschrieben"),
    ],
}
# Who sends these is not the business itself.
# The weight of a word that names the document itself.
_NAMES_IT = 5
# The least a category needs: a strong word or one that names the document.
_STRONG = 3
_ALWAYS_INCOMING = {
    REGISTRATION: "Registrations are issued by an authority.",
    TAX_OFFICE: "Letters of the tax office come in.",
    BANK: "Bank records are issued by the bank.",
    AUTHORITY: "Letters of chambers and authorities come in.",
}

_PAGE = re.compile(r"^\[Page (\d+)\]\n", re.MULTILINE)
_POSTAL_LINE = re.compile(r"^(?:D-)?\d{5}\s+[A-ZÄÖÜ]")
_POSTAL_INSIDE = re.compile(r"\b\d{5}\s+[A-ZÄÖÜ]")
# How many lines from the top of the first page hold the letterhead and the address.
_ADDRESS_LINES = 25

_REFERENCES: list[tuple[str, str]] = [
    (
        "Invoice number",
        r"(?:rechnungs?-?\s?(?:nummer|nr\.?)|rechnung nr\.?|invoice (?:no\.?|number))"
        r"\s*[:#]?\s*([A-Z0-9][\w/-]{2,})",
    ),
    ("Customer number", r"kunden-?\s?(?:nummer|nr\.?)\s*[:#]?\s*([A-Z0-9][\w/-]{2,})"),
    ("Tax number", r"(?:steuernummer|steuer-?nr\.?|st\.?-?nr\.?)\s*[:#]?\s*(\d[\d/ ]{8,15}\d)"),
    ("VAT ID", r"(?:ust\.?-?\s?id(?:-?nr)?\.?|umsatzsteuer-identifikationsnummer)\s*[:#]?\s*(DE\s?\d{9})"),
    ("File reference", r"(?:aktenzeichen|geschäftszeichen|az\.)\s*[:#]?\s*([A-Z0-9][\w./-]{2,})"),
    ("Contract number", r"vertrags-?\s?(?:nummer|nr\.?)\s*[:#]?\s*([A-Z0-9][\w/-]{2,})"),
    ("Policy number", r"versicherungs(?:schein)?-?\s?(?:nummer|nr\.?)\s*[:#]?\s*([A-Z0-9][\w/-]{2,})"),
    ("Order number", r"(?:bestell|auftrags)-?\s?(?:nummer|nr\.?)\s*[:#]?\s*([A-Z0-9][\w/-]{2,})"),
    ("Membership number", r"mitglieds-?\s?(?:nummer|nr\.?)\s*[:#]?\s*([A-Z0-9][\w/-]{2,})"),
    ("IBAN", r"\b([A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?)\b"),
]
_DATE = re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b|\b(\d{4})-(\d{2})-(\d{2})\b")
_DATE_LABELS: list[tuple[str, str]] = [
    ("Due date", r"fällig|zahlbar bis|zahlungsziel|spätestens|bis zum|due date"),
    ("Invoice date", r"rechnungsdatum|invoice date"),
    ("Service date", r"leistungsdatum|lieferdatum|leistungszeitraum"),
    ("Start date", r"beginn|ab dem|gültig ab"),
]
_NUMBER = r"(-?\d{1,3}(?:\.\d{3})*,\d{2}|-?\d+,\d{2})"
_AMOUNT = re.compile(rf"{_NUMBER}\s?(€|EUR)|(€|EUR)\s?{_NUMBER}")
_AMOUNT_LABELS: list[tuple[str, str]] = [
    ("Amount due", r"zu zahlen|zahlbetrag|offener betrag|offene forderung|amount due"),
    ("Net amount", r"netto|zwischensumme"),
    ("Tax amount", r"umsatzsteuer|mwst|mehrwertsteuer|\bust\b"),
    ("Total amount", r"gesamtbetrag|rechnungsbetrag|endbetrag|brutto|gesamt|summe|total"),
    ("Balance", r"saldo|kontostand|neuer stand"),
    ("Rent", r"miete|mietzins"),
    ("Fee or premium", r"beitrag|prämie|gebühr"),
]
# What a value read from a document can be called; translated where it is shown.
VALUE_LABELS = (
    "Sender",
    "Recipient",
    "Date",
    *(label for label, _ in _REFERENCES),
    *(label for label, _ in _DATE_LABELS),
    *(label for label, _ in _AMOUNT_LABELS),
    "Buyer reference",
)
MOST_VALUES = 12


@dataclass(frozen=True)
class Classification:
    category: str
    confidence: float
    reasons: list[str]


def pages(text: str) -> list[tuple[int, str]]:
    """(page number, text) of a document text with [Page n] markers."""
    parts = _PAGE.split(text)
    if len(parts) == 1:
        return [(1, text)]
    return [(int(parts[index]), parts[index + 1]) for index in range(1, len(parts) - 1, 2)]


def _lines(text: str) -> list[tuple[int, str]]:
    return [
        (number, " ".join(line.split())) for number, page in pages(text) for line in page.splitlines() if line.strip()
    ]


# Words of a title that name a record of payments, not an invoice.
_BANK_TITLE = r"kontoauszug|bank ?statement|account statement"
_PAYMENT_TITLE = (
    r"zahlungsavis|\bavis\b|quittung|kassenbericht|kassenbuch|zahlungsbest(?:ae|ä)tigung|"
    r"zahlungseingangsbest(?:ae|ä)tigung|remittance advice|\breceipt\b|payment ?advice|payment ?confirmation|"
    r"cash ?report|cash ?book"
)
_INVOICE_WORD = re.compile(r"rechnung|invoice")
# Where the title of a letter is: below the letterhead and the address, within these lines,
# and before the salutation, where the text of the letter starts.
_TITLE_LINES = 20
_SALUTATION = re.compile(r"^(?:sehr geehrte|liebe[rs]?\b|hallo\b|guten tag\b|dear\b)")
PAYMENT_RECORD_REASON = "The title names a payment advice, a receipt, or a cash report, not an invoice."
BANK_RECORD_REASON = "The title names a bank statement."


def record_category(text: str, filename: str = "") -> str:
    """BANK or PAYMENT_RECORD when the file name or the title names a record of payments; else "".

    A payment advice or a receipt names the invoice it pays, so its words
    look like an invoice's; its title says what it is. The title is the
    file name, or a line near the top that starts with such a word
    ("Zahlungsavis", "Quittung Q-2026-018") before the salutation; a
    checklist in a letter that lists a "Kassenbericht" does not count. A
    title that also says "Rechnung" ("Rechnung / Quittung" of a cash sale)
    is an invoice.
    """
    name = _name_words(filename)
    titles = [(name, re.compile(_BANK_TITLE), re.compile(_PAYMENT_TITLE))] if name else []
    starts = (re.compile(rf"^(?:{_BANK_TITLE})"), re.compile(rf"^(?:{_PAYMENT_TITLE})"))
    for _, line in _lines(text)[:_TITLE_LINES]:
        if _SALUTATION.match(line.casefold()):
            break
        titles.append((line.casefold(), *starts))
    for title, bank, payment in titles:
        if _INVOICE_WORD.search(title):
            continue
        if bank.search(title):
            return BANK
        if payment.search(title):
            return PAYMENT_RECORD
    return ""


# A letter that asks for documents lists them below one of these lines ...
_LIST_START = re.compile(
    r"folgende (?:unterlagen|dokumente|belege|nachweise)|^checkliste\b|^bitte reichen sie\b.{0,30}\bein\b|"
    r"following documents|^checklist\b",
)
# ... and the list ends where the letter goes on: a deadline, the next request, the closing.
_LIST_END = re.compile(r"^(?:frist\b|bitte\b|mit freundlichen|sie können|synthetisch|seite \d|please\b|deadline\b)")
# A list is never longer than this; what follows is the letter again.
_LONGEST_LIST = 40


def without_listed_documents(text: str) -> str:
    """The text without the documents a letter asks for: they do not say what the letter is.

    A tax adviser's checklist names a "Gutschrift", a "Gewerbemietvertrag",
    and "Rechnungen"; those words name the documents wanted, not the letter.
    """
    kept: list[str] = []
    listed = 0
    for line in text.splitlines():
        words = " ".join(line.split()).casefold()
        if listed:
            if _LIST_END.match(words) or listed > _LONGEST_LIST:
                listed = 0
            else:
                listed += 1
                continue
        kept.append(line)
        if _LIST_START.search(words):
            listed = 1
    return "\n".join(kept)


def classify_text(text: str, filename: str = "") -> Classification:
    """The category the words of a document point to, and how clearly.

    An invoice is returned as INVOICE: whether it is a supplier's or a
    customer's is decided by its direction (category_of_invoice). A record
    of payments is told by its title first (record_category).
    """
    if record_category(text, filename) == PAYMENT_RECORD:
        return Classification(PAYMENT_RECORD, 0.9, [PAYMENT_RECORD_REASON])
    searched = f"{filename}\n{without_listed_documents(text)}".lower()
    scores: dict[str, int] = {}
    named: dict[str, int] = {}
    found: dict[str, list[str]] = {}
    for category, rules in _RULES.items():
        for weight, pattern in rules:
            if match := re.search(pattern, searched):
                scores[category] = scores.get(category, 0) + weight
                if weight >= _NAMES_IT:
                    named.setdefault(category, match.start())
                found.setdefault(category, []).append(match.group(0).strip())
    if scores.get(REMINDER_OR_CREDIT, 0) >= _NAMES_IT:
        # A reminder or a credit note names the invoice it is about; those
        # words do not make it an invoice.
        scores.pop(INVOICE, None)
    if scores.get(PROPERTY_INSURANCE, 0) >= _NAMES_IT > scores.get(LIABILITY_INSURANCE, 0):
        # Every policy has a Versicherungsschein and a Versicherungsnehmer; only a
        # word that names a liability insurance makes it one.
        scores.pop(LIABILITY_INSURANCE, None)
    for agreement in (COMMERCIAL_RENT, CONTRACT):
        for policy in (LIABILITY_INSURANCE, PROPERTY_INSURANCE):
            # A lease that names itself and later an insurance obliges someone to
            # hold one; that clause does not make it a policy.
            if agreement in named and named[agreement] < named.get(policy, -1):
                scores.pop(policy, None)
    if not scores:
        return Classification(OTHER, 0.0, ["No word typical of a kind of business document was found."])
    ranked = sorted(scores.items(), key=lambda item: -item[1])
    best, best_score = ranked[0]
    if best_score < _STRONG:
        # Only supporting words: an "IBAN" field on a form does not make it a bank record.
        words = ", ".join(dict.fromkeys(word for words in found.values() for word in words))
        return Classification(OTHER, 0.0, [f"Only words that support a category were found: {words}."])
    runner_up = ranked[1][1] if len(ranked) > 1 else 0
    # Many typical words and no rival give a value near 1.
    confidence = round(best_score / (best_score + runner_up + 2), 2)
    return Classification(
        best,
        confidence,
        ["Typical words found: " + ", ".join(dict.fromkeys(found[best])) + "."],
    )


def category_of_invoice(direction: str) -> str:
    """An invoice the business issued is a customer invoice; any other a supplier's."""
    return CUSTOMER_INVOICE if direction == OUTGOING else SUPPLIER_INVOICE


def _same(left: str, right: str) -> bool:
    left, right = " ".join(left.casefold().split()), " ".join(right.casefold().split())
    return bool(left and right) and (left in right or right in left)


def is_own(name: str, profile: BusinessProfile | None) -> bool:
    """Whether a name on a document is the business of the profile or its owner."""
    if profile is None:
        return False
    return _same(name, profile.owner_name) or _same(name, profile.business_name)


_JOINING_WORD = re.compile(r"^(?:zwischen|und|sowie|between|and)\s+", re.IGNORECASE)


def find_parties(text: str) -> tuple[SourcedValue | None, SourcedValue | None]:
    """(sender, recipient) of a letter, read from the top of its first page.

    A German business letter has the sender in the letterhead and the
    recipient in the address block below it. The recipient is taken to be
    the last name above a line with a postal code; the sender the first
    other name: of a one-line return address, or else the first line of
    the letter. A text without an address block, such as a contract, has
    neither: no party is guessed.
    """
    first_page = pages(text)[0]
    lines = [" ".join(line.split()) for line in first_page[1].splitlines() if line.strip()][:_ADDRESS_LINES]
    blocks: list[tuple[str, str, bool]] = []
    for index, line in enumerate(lines):
        if _POSTAL_LINE.match(line):
            street = index >= 1 and bool(re.search(r"\d", lines[index - 1]))
            name_index = index - 2 if street else index - 1
            if name_index >= 0:
                blocks.append((lines[name_index], lines[name_index], True))
        elif _POSTAL_INSIDE.search(line):
            name = re.split(r"\s*[·•|,]\s*|\s+-\s+", line)[0]
            # A contract names its parties as "zwischen Immobilien Muster KG, ... (Vermieter)": not part of the name.
            name = _JOINING_WORD.sub("", name)
            if name and not re.search(r"\d{5}", name):
                blocks.append((name, line, False))
    recipient = next((block for block in reversed(blocks) if block[2]), None)
    sender = next((block for block in blocks if recipient is None or block[0] != recipient[0]), None)
    if sender is None and recipient is not None and lines[0] != recipient[0]:
        sender = (lines[0], lines[0], False)
    page = first_page[0]
    return (
        SourcedValue("Sender", sender[0], page, sender[1]) if sender else None,
        SourcedValue("Recipient", recipient[0], page, recipient[1]) if recipient else None,
    )


# Words of a file name that say which way an invoice went. Only words that
# name the kind of invoice: "Rechnung" alone, or a number such as "INV-001",
# says nothing about it.
_INCOMING_NAMES = re.compile(
    r"lieferantenrechnung|eingangsrechnung|lieferantengutschrift|supplier ?invoice|purchase ?invoice|"
    r"vendor ?invoice|kreditorenrechnung",
)
_OUTGOING_NAMES = re.compile(
    r"ausgangsrechnung|kundenrechnung|kundengutschrift|customer ?invoice|sales ?invoice|debitorenrechnung",
)
# Words of a file name that say the document records a payment or lists
# money, not an invoice: a payment advice for "REV-001" or a receipt for
# "REV-002" is not a second invoice, so it gets no direction from its name.
_NOT_AN_INVOICE_NAMES = re.compile(
    r"zahlungsavis|\bavis\b|quittung|kassenbericht|kassenbuch|kontoauszug|zahlungsbest(?:ae|ä)tigung|"
    r"zahlungseingang|remittance|receipt|payment ?advice|payment ?confirmation|bank ?statement",
)
# Prefixes of document numbers that say which way an invoice went:
# "INV-001" an invoice received, "REV-001" one issued (revenue); "ER-" and
# "AR-" for Eingangs- and Ausgangsrechnung.
PREFIX_DIRECTIONS = {"INV": INCOMING, "ER": INCOMING, "REV": OUTGOING, "AR": OUTGOING}
FROM_FILE_NAME_IN = "The file name says it is an invoice the business received."
FROM_FILE_NAME_OUT = "The file name says it is an invoice the business issued."
FROM_FILE_PREFIX_IN = "The prefix of the file number marks invoices the business received."
FROM_FILE_PREFIX_OUT = "The prefix of the file number marks invoices the business issued."
FROM_RELATED_FILE = "The file name names an invoice whose direction is known."
# A document number in a file name, such as "INV-002" in "Gutschrift_zu_INV-002".
_FILE_REFERENCE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]{2,5}-\d{2,6})(?![0-9])")


def _name_words(filename: str) -> str:
    return re.sub(r"[_\-.]+", " ", filename.casefold())


def names_no_invoice(filename: str) -> bool:
    """Whether the file name says the document is a payment advice, a receipt or a statement."""
    return bool(_NOT_AN_INVOICE_NAMES.search(_name_words(filename)))


def direction_of_words(filename: str) -> tuple[str, str]:
    """(direction, why) by the words of a file name; UNKNOWN_DIRECTION when they name no direction or both."""
    words = _name_words(filename)
    if _NOT_AN_INVOICE_NAMES.search(words):
        return UNKNOWN_DIRECTION, ""
    incoming, outgoing = bool(_INCOMING_NAMES.search(words)), bool(_OUTGOING_NAMES.search(words))
    if incoming == outgoing:
        return UNKNOWN_DIRECTION, ""
    return (INCOMING, FROM_FILE_NAME_IN) if incoming else (OUTGOING, FROM_FILE_NAME_OUT)


def direction_of_prefix(filename: str) -> tuple[str, str]:
    """(direction, why) by the prefix of the number a file name starts with ("INV-", "REV-")."""
    if names_no_invoice(filename):
        return UNKNOWN_DIRECTION, ""
    direction = PREFIX_DIRECTIONS.get(file_number(filename).partition("-")[0], UNKNOWN_DIRECTION)
    if direction == UNKNOWN_DIRECTION:
        return UNKNOWN_DIRECTION, ""
    return direction, FROM_FILE_PREFIX_IN if direction == INCOMING else FROM_FILE_PREFIX_OUT


def direction_of_filename(filename: str) -> tuple[str, str]:
    """(direction, why) from a file name: its words first, then the prefix of its number.

    The prefix is left out when the name names another document
    ("INV-006_Gutschrift_zu_INV-002"): that one goes the way of the
    document it names, which only the saved documents tell.
    """
    direction, why = direction_of_words(filename)
    if direction == UNKNOWN_DIRECTION and not file_references(filename):
        direction, why = direction_of_prefix(filename)
    return direction, why


def file_number(filename: str) -> str:
    """The document number a file name starts with, such as "INV-006"; empty if it starts with none."""
    match = _FILE_REFERENCE.match(Path(filename).stem)
    return match.group(1).upper() if match else ""


def file_references(filename: str) -> list[str]:
    """The document numbers a file name names besides its own, such as "INV-002" in "INV-006_Gutschrift_zu_INV-002"."""
    own = file_number(filename)
    return [
        number for number in (found.upper() for found in _FILE_REFERENCE.findall(Path(filename).stem)) if number != own
    ]


def find_direction(
    category: str,
    sender: SourcedValue | None,
    recipient: SourcedValue | None,
    profile: BusinessProfile | None,
    filename: str = "",
) -> tuple[str, str]:
    """(direction, why): whether the business received the document or issued it.

    The business profile decides first; when it cannot, the words of the
    file name ("Lieferantenrechnung", "Ausgangsrechnung") do.
    """
    if category in _ALWAYS_INCOMING:
        return INCOMING, _ALWAYS_INCOMING[category]
    if profile is None:
        direction, why = UNKNOWN_DIRECTION, "Without a business profile it is not known which party is the business."
    elif recipient and is_own(recipient.value, profile):
        return INCOMING, "The recipient is the business of the profile."
    elif sender and is_own(sender.value, profile):
        return OUTGOING, "The sender is the business of the profile."
    else:
        direction, why = UNKNOWN_DIRECTION, "Neither sender nor recipient matches the business profile."
    named, because = direction_of_filename(filename)
    return (named, because) if named != UNKNOWN_DIRECTION else (direction, why)


def _once(values: list[SourcedValue]) -> list[SourcedValue]:
    seen: set[tuple[str, str]] = set()
    kept = []
    for value in values:
        if (value.label, value.value) not in seen:
            seen.add((value.label, value.value))
            kept.append(value)
    return kept[:MOST_VALUES]


def find_references(text: str) -> list[SourcedValue]:
    """Numbers a line names: invoice, customer, tax, contract, policy numbers, IBAN."""
    return references_in_lines(_lines(text))


def references_in_lines(lines: list[tuple[int, str]]) -> list[SourcedValue]:
    """find_references for lines already split by page, such as a label joined with the value below it."""
    found = []
    for page, line in lines:
        for label, pattern in _REFERENCES:
            flags = 0 if label == "IBAN" else re.IGNORECASE
            for match in re.finditer(pattern, line, flags):
                found.append(SourcedValue(label, " ".join(match.group(1).split()), page, line))
    return _once(found)


def find_dates(text: str) -> list[SourcedValue]:
    """The dates written in the document, named by the words of their line."""
    found = []
    for page, line in _lines(text):
        lowered = line.lower()
        label = next((label for label, pattern in _DATE_LABELS if re.search(pattern, lowered)), "Date")
        for match in _DATE.finditer(line):
            day, month, year, iso_year, iso_month, iso_day = match.groups()
            try:
                written = date(int(year or iso_year), int(month or iso_month), int(day or iso_day))
            except ValueError:
                continue
            found.append(SourcedValue(label, written.isoformat(), page, line))
    return _once(found)


def find_amounts(text: str) -> list[SourcedValue]:
    """Amounts on lines that say what they are; an amount without a name is left out."""
    found = []
    for page, line in _lines(text):
        lowered = line.lower()
        label = next((label for label, pattern in _AMOUNT_LABELS if re.search(pattern, lowered)), None)
        if label is None:
            continue
        for match in _AMOUNT.finditer(line):
            found.append(SourcedValue(label, f"{match.group(1) or match.group(4)} EUR", page, line))
    return _once(found)
