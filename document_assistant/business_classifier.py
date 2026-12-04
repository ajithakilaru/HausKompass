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
        (5, r"\bfinanzamt\b"),
        (3, r"umsatzsteuer-?voranmeldung|\bsteuerbescheid\b|\bbescheid über\b|vorauszahlungsbescheid"),
        (1, r"rechtsbehelfsbelehrung|\beinspruch\b|festsetzung|vorauszahlung|veranlagung"),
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


def classify_text(text: str, filename: str = "") -> Classification:
    """The category the words of a document point to, and how clearly.

    An invoice is returned as INVOICE: whether it is a supplier's or a
    customer's is decided by its direction (category_of_invoice).
    """
    searched = f"{filename}\n{text}".lower()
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


def find_direction(
    category: str,
    sender: SourcedValue | None,
    recipient: SourcedValue | None,
    profile: BusinessProfile | None,
) -> tuple[str, str]:
    """(direction, why): whether the business received the document or issued it."""
    if category in _ALWAYS_INCOMING:
        return INCOMING, _ALWAYS_INCOMING[category]
    if profile is None:
        return UNKNOWN_DIRECTION, "Without a business profile it is not known which party is the business."
    if recipient and is_own(recipient.value, profile):
        return INCOMING, "The recipient is the business of the profile."
    if sender and is_own(sender.value, profile):
        return OUTGOING, "The sender is the business of the profile."
    return UNKNOWN_DIRECTION, "Neither sender nor recipient matches the business profile."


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
    found = []
    for page, line in _lines(text):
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
