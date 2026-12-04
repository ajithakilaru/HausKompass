"""A synthetic test dataset of one fictional Einzelunternehmen: fifteen related documents.

The business is Muster Kreativstudio of the fictional Anna Weber in a
town that does not exist, Musterstadt in Baden-Württemberg: henna art
and creative services, no employees, a trade (Gewerbe), and for this
scenario the Kleinunternehmerregelung of § 19 UStG. Nothing here is
real. Every company, authority, address, and number is made up, every
document says SYNTHETISCH, and every IBAN has the check digits 00, which
no bank account has, so nothing can be paid to it.

What the documents are built to hold:

- a supplier invoice that also arrives as an XRechnung (a possible duplicate);
- a supplier invoice that stays unpaid, with its reminder;
- a customer invoice without a service date (missing data), and no VAT ID anywhere;
- a liability policy with two exclusions, and a lease that asks for what the policy excludes;
- a premium adjustment (the one price increase);
- a move of the business, which changes the address later documents carry.

The business started on 1 January 2024. Its cash transactions of 2024 to
November 2026 are in business_dataset_cash.py, with their answer keys in
business_dataset_cash_truth.py.

This file is the scenario and the documents. The answer keys are in
business_dataset_truth.py, and the checks and the export in
business_dataset_export.py:

    uv run python -m document_assistant.business_dataset_export
"""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

import pymupdf

from document_assistant.business_documents import (
    COMMERCIAL_RENT,
    E_INVOICE,
    INCOMING,
    LIABILITY_INSURANCE,
    OTHER,
    OUTGOING,
    REGISTRATION,
    REMINDER_OR_CREDIT,
    SUBSCRIPTION,
    SUPPLIER_INVOICE,
    TAX_OFFICE,
    UNKNOWN_DIRECTION,
)
from document_assistant.business_documents import CUSTOMER_INVOICE as CUSTOMER_INVOICE_CATEGORY
from document_assistant.business_profile import TRADE, YES, BusinessProfile

MARK = "SYNTHETISCH - kein echtes Dokument (Testdaten)"
# The day the scenario is looked at: after the last document.
AS_OF = date(2026, 12, 3)

OWNER = "Anna Weber"
BUSINESS = "Muster Kreativstudio"
ACTIVITY = "Henna-Kunst und kreative Dienstleistungen"
TOWN = "70000 Musterstadt"
FIRST_STREET = "Musterweg 7"
NEW_STREET = "Atelierstraße 12"
MOVED_ON = date(2026, 9, 1)
# The business has run since the start of 2024, so it has three years of cash history (business_dataset_cash.py).
STARTED_ON = date(2024, 1, 1)
REGISTERED_ON = date(2023, 12, 11)
TAX_NUMBER = "00000/00012"
EMAIL = "kontakt@muster-kreativstudio.example"
PHONE = "030 23125 031"
# Check digits 00: not a payable account.
OWN_IBAN = "DE00 0000 0000 0000 0000 02"

VAT_RATE = Decimal("0.19")
CENT = Decimal("0.01")


def day(value: date) -> str:
    return value.strftime("%d.%m.%Y")


def euro(amount: Decimal) -> str:
    """An amount as a German letter writes it: 1.260,00 EUR."""
    whole, cents = f"{amount.quantize(CENT):,.2f}".split(".")
    return f"{whole.replace(',', '.')},{cents} EUR"


@dataclass(frozen=True)
class Party:
    name: str
    street: str
    town: str

    @property
    def return_address(self) -> str:
        return f"{self.street} · {self.town}"

    @property
    def block(self) -> tuple[str, ...]:
        return (self.name, self.street, self.town)


TRADE_OFFICE = Party("Stadt Musterstadt - Gewerbeamt", "Rathausplatz 1", TOWN)
TAX_OFFICE_PARTY = Party("Finanzamt Musterstadt", "Steuerweg 9", TOWN)
PAINTS = Party("Naturfarben Beispiel GmbH", "Farbweg 3", "20000 Beispielhausen")
SUPPLIES = Party("Atelierbedarf Muster GmbH", "Lagerstraße 5", "30000 Probestadt")
AGENCY = Party("Eventagentur Beispiel GmbH", "Festplatz 2", TOWN)
WEDDINGS = Party("Hochzeitsplanung Muster GbR", "Rosenweg 14", "70001 Testingen")
INSURER = Party("Muster Versicherung AG", "Sicherheitsring 4", "50000 Beispielburg")
LANDLORD = Party("Immobilien Beispiel KG", "Hofgasse 8", TOWN)
SOFTWARE = Party("Buchhaltung Beispiel Software GmbH", "Datenweg 21", "10000 Musterhausen")
PAINTS_VAT_ID = "DE136695976"
SUPPLIES_VAT_ID = "DE123456788"
PAINTS_IBAN = "DE00 0000 0000 0000 0000 01"
SUPPLIES_IBAN = "DE00 0000 0000 0000 0000 03"


def owner_at(on: date) -> Party:
    """The business at the address it had on a day."""
    return Party(BUSINESS, NEW_STREET if on >= MOVED_ON else FIRST_STREET, TOWN)


def owner_block(on: date) -> tuple[str, ...]:
    return (OWNER, *owner_at(on).block)


@dataclass(frozen=True)
class Item:
    text: str
    quantity: int
    unit_price: Decimal

    @property
    def amount(self) -> Decimal:
        return self.quantity * self.unit_price

    @property
    def line(self) -> str:
        return f"{self.quantity} {self.text} zu {euro(self.unit_price)} = {euro(self.amount)}"


@dataclass(frozen=True)
class Invoice:
    """An invoice as the scenario knows it; the document is written from these figures."""

    number: str
    seller: Party
    issued: date
    due: date
    items: tuple[Item, ...]
    # None for an invoice without VAT under § 19 UStG.
    vat_rate: Decimal | None
    service_date: date | None = None

    @property
    def net(self) -> Decimal:
        return sum((item.amount for item in self.items), Decimal(0))

    @property
    def vat(self) -> Decimal:
        return (self.net * self.vat_rate).quantize(CENT) if self.vat_rate is not None else Decimal(0)

    @property
    def total(self) -> Decimal:
        return self.net + self.vat


PAINTS_INVOICE = Invoice(
    "NF-2026-0418",
    PAINTS,
    date(2026, 5, 6),
    date(2026, 5, 20),
    (Item("Tuben Henna-Paste", 12, Decimal("12.50")), Item("Sets Schablonen", 6, Decimal("15.00"))),
    VAT_RATE,
    date(2026, 5, 5),
)
SUPPLIES_INVOICE = Invoice(
    "AB-2026-1107",
    SUPPLIES,
    date(2026, 7, 2),
    date(2026, 7, 16),
    (Item("Bogen Transferpapier", 30, Decimal("2.00")), Item("Applikatorflaschen", 8, Decimal("15.00"))),
    VAT_RATE,
    date(2026, 7, 1),
)
EVENT_INVOICE = Invoice(
    "2026-007",
    owner_at(date(2026, 6, 15)),
    date(2026, 6, 15),
    date(2026, 6, 29),
    (Item("Stunden Henna-Kunst beim Sommerfest", 4, Decimal("85.00")), Item("Anfahrtspauschale", 1, Decimal("25.00"))),
    None,
    date(2026, 6, 13),
)
# The missing-data case: this invoice names no day of the service.
WEDDING_INVOICE = Invoice(
    "2026-011",
    owner_at(date(2026, 9, 14)),
    date(2026, 9, 14),
    date(2026, 9, 28),
    (Item("Pauschale Brauthenna", 1, Decimal("230.00")), Item("Materialpauschale", 1, Decimal("50.00"))),
    None,
)
REMINDER_FEE = Decimal("5.00")
REMINDED_ON = date(2026, 6, 3)
REMINDER_DUE = date(2026, 6, 17)

POLICY_NUMBER = "BHV-2026-55021"
# A first term of three years: from 1 March 2024 to 1 March 2027.
POLICY_BEGINS = date(2024, 3, 1)
POLICY_RENEWS = date(2027, 3, 1)
POLICY_CANCEL_BY = date(2026, 11, 30)
PREMIUM = Decimal("189.00")
NEW_PREMIUM = Decimal("214.00")
COVER = Decimal("3000000.00")
DEDUCTIBLE = Decimal("150.00")
LEASE_NUMBER = "GM-2026-044"
LEASE_ENDS = date(2028, 8, 31)
RENT = Decimal("420.00")
SERVICE_CHARGE = Decimal("80.00")
DEPOSIT = 3 * RENT
REQUIRED_COVER = Decimal("5000000.00")
SOFTWARE_NUMBER = "SW-2026-3391"
SOFTWARE_BEGINS = date(2026, 4, 1)
SOFTWARE_NET = Decimal("19.00")
SOFTWARE_TERM_ENDS = date(2027, 3, 31)
SOFTWARE_CANCEL_BY = date(2027, 2, 28)
REGISTRATION_FILE = "GA-2026-0312"
MOVE_FILE = "GU-2026-0907"
TAX_REPLY_BY = date(2026, 12, 4)
FORM_RETURN_BY = date(2026, 6, 5)
FORM_FIELDS = (
    "Firmenname",
    "Inhaberin oder Inhaber",
    "Straße und Hausnummer",
    "PLZ und Ort",
    "Steuernummer",
    "USt-IdNr.",
    "IBAN",
    "Kleinunternehmer nach § 19 UStG (ja/nein)",
)


@dataclass(frozen=True)
class Document:
    doc_id: str
    filename: str
    # What the document is, in English.
    kind: str
    # The category and direction HausKompass Business is expected to give it.
    category: str
    direction: str
    sender: str
    recipient: str
    written_on: date
    reference: str
    lines: tuple[str, ...]
    xml: bytes | None = None
    form_fields: tuple[str, ...] = ()

    @property
    def is_xml(self) -> bool:
        return self.xml is not None

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def _letter(sender: Party, recipient: tuple[str, ...], written_on: date, body: list[str]) -> tuple[str, ...]:
    """Letterhead, return address, address block, the mark, the date, the text."""
    head = [sender.name, f"{sender.name} · {sender.return_address}", "", *recipient, "", MARK]
    return (*head, f"Datum: {day(written_on)}", *body)


def _invoice_body(invoice: Invoice, more: list[str]) -> list[str]:
    body = ["Rechnung", f"Rechnungsnummer: {invoice.number}", f"Rechnungsdatum: {day(invoice.issued)}"]
    if invoice.service_date is not None:
        word = "Lieferdatum" if invoice.vat_rate is not None else "Leistungsdatum"
        body.append(f"{word}: {day(invoice.service_date)}")
    body += [item.line for item in invoice.items]
    if invoice.vat_rate is not None:
        body += [
            f"Nettobetrag: {euro(invoice.net)}",
            f"Umsatzsteuer {invoice.vat_rate * 100:.0f} %: {euro(invoice.vat)}",
            f"Gesamtbetrag: {euro(invoice.total)}",
        ]
    else:
        body += [f"Rechnungsbetrag: {euro(invoice.total)}", "Gemäß § 19 UStG wird keine Umsatzsteuer berechnet."]
    return [*body, f"Zahlbar bis {day(invoice.due)}", *more]


def _xrechnung(invoice: Invoice, buyer: Party, vat_id: str, iban: str) -> bytes:
    """The invoice as an XRechnung (UBL), with the same figures as its PDF."""

    def party(who: Party, tax: str = "") -> str:
        postal, city = who.town.split(" ", 1)
        scheme = (
            f"<cac:PartyTaxScheme><cbc:CompanyID>{tax}</cbc:CompanyID>"
            "<cac:TaxScheme><cbc:ID>VAT</cbc:ID></cac:TaxScheme></cac:PartyTaxScheme>"
            if tax
            else ""
        )
        return (
            f"<cac:Party><cac:PostalAddress><cbc:StreetName>{who.street}</cbc:StreetName>"
            f"<cbc:CityName>{city}</cbc:CityName><cbc:PostalZone>{postal}</cbc:PostalZone>"
            "<cac:Country><cbc:IdentificationCode>DE</cbc:IdentificationCode></cac:Country></cac:PostalAddress>"
            f"{scheme}<cac:PartyLegalEntity><cbc:RegistrationName>{who.name}</cbc:RegistrationName>"
            "</cac:PartyLegalEntity></cac:Party>"
        )

    def money(tag: str, amount: Decimal) -> str:
        return f'<cbc:{tag} currencyID="EUR">{amount.quantize(CENT)}</cbc:{tag}>'

    assert invoice.vat_rate is not None and invoice.service_date is not None
    percent = f"{invoice.vat_rate * 100:.0f}"
    category = (
        f"<cac:TaxCategory><cbc:ID>S</cbc:ID><cbc:Percent>{percent}</cbc:Percent>"
        "<cac:TaxScheme><cbc:ID>VAT</cbc:ID></cac:TaxScheme></cac:TaxCategory>"
    )
    lines = "".join(
        f"<cac:InvoiceLine><cbc:ID>{number}</cbc:ID>"
        f'<cbc:InvoicedQuantity unitCode="C62">{item.quantity}</cbc:InvoicedQuantity>'
        f"{money('LineExtensionAmount', item.amount)}"
        f"<cac:Item><cbc:Name>{item.text}</cbc:Name>"
        f"<cac:ClassifiedTaxCategory><cbc:ID>S</cbc:ID><cbc:Percent>{percent}</cbc:Percent>"
        "<cac:TaxScheme><cbc:ID>VAT</cbc:ID></cac:TaxScheme></cac:ClassifiedTaxCategory></cac:Item>"
        f"<cac:Price>{money('PriceAmount', item.unit_price)}</cac:Price></cac:InvoiceLine>\n"
        for number, item in enumerate(invoice.items, start=1)
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f"<!-- {MARK} -->\n"
        '<Invoice xmlns="urn:oasis:names:specification:ubl:schema:xsd:Invoice-2"\n'
        '  xmlns:cac="urn:oasis:names:specification:ubl:schema:xsd:CommonAggregateComponents-2"\n'
        '  xmlns:cbc="urn:oasis:names:specification:ubl:schema:xsd:CommonBasicComponents-2">\n'
        "<cbc:CustomizationID>urn:cen.eu:en16931:2017#compliant#urn:xeinkauf.de:kosit:xrechnung_3.0"
        "</cbc:CustomizationID>\n"
        f"<cbc:ID>{invoice.number}</cbc:ID>\n"
        f"<cbc:IssueDate>{invoice.issued.isoformat()}</cbc:IssueDate>\n"
        f"<cbc:DueDate>{invoice.due.isoformat()}</cbc:DueDate>\n"
        "<cbc:InvoiceTypeCode>380</cbc:InvoiceTypeCode>\n"
        f"<cbc:Note>{MARK}</cbc:Note>\n"
        "<cbc:DocumentCurrencyCode>EUR</cbc:DocumentCurrencyCode>\n"
        "<cbc:BuyerReference>MUSTER-KREATIVSTUDIO-TEST</cbc:BuyerReference>\n"
        f"<cac:AccountingSupplierParty>{party(invoice.seller, vat_id)}</cac:AccountingSupplierParty>\n"
        f"<cac:AccountingCustomerParty>{party(buyer)}</cac:AccountingCustomerParty>\n"
        f"<cac:Delivery><cbc:ActualDeliveryDate>{invoice.service_date.isoformat()}</cbc:ActualDeliveryDate>"
        "</cac:Delivery>\n"
        "<cac:PaymentMeans><cbc:PaymentMeansCode>58</cbc:PaymentMeansCode>"
        f"<cbc:PaymentID>{invoice.number}</cbc:PaymentID>"
        f"<cac:PayeeFinancialAccount><cbc:ID>{iban.replace(' ', '')}</cbc:ID></cac:PayeeFinancialAccount>"
        "</cac:PaymentMeans>\n"
        f"<cac:TaxTotal>{money('TaxAmount', invoice.vat)}<cac:TaxSubtotal>{money('TaxableAmount', invoice.net)}"
        f"{money('TaxAmount', invoice.vat)}{category}</cac:TaxSubtotal></cac:TaxTotal>\n"
        f"<cac:LegalMonetaryTotal>{money('LineExtensionAmount', invoice.net)}"
        f"{money('TaxExclusiveAmount', invoice.net)}{money('TaxInclusiveAmount', invoice.total)}"
        f"{money('PayableAmount', invoice.total)}</cac:LegalMonetaryTotal>\n"
        f"{lines}</Invoice>\n"
    ).encode()


def _documents() -> tuple[Document, ...]:
    first, new = f"{FIRST_STREET}, {TOWN}", f"{NEW_STREET}, {TOWN}"
    us_then = owner_at(STARTED_ON)

    def made(number: int, slug: str, *values, **named) -> Document:
        ending = "xml" if named.get("xml") else "pdf"
        return Document(f"D{number:02d}", f"SYNTHETISCH_{number:02d}-{slug}.{ending}", *values, **named)

    def incoming(sender: Party, written_on: date, body: list[str]) -> tuple[str, ...]:
        return _letter(sender, owner_block(written_on), written_on, body)

    paid = PAINTS_INVOICE.total + REMINDER_FEE
    software_vat = (SOFTWARE_NET * VAT_RATE).quantize(CENT)
    registered, confirmed, insured = REGISTERED_ON, date(2024, 1, 22), date(2024, 2, 20)
    adjusted, leased, ordered = date(2026, 10, 12), date(2026, 8, 1), date(2026, 3, 25)
    asked, moved, form = date(2026, 11, 5), date(2026, 9, 2), date(2026, 5, 20)
    return (
        made(
            1, "gewerbeanmeldung", "Business registration (Gewerbeanmeldung)", REGISTRATION, INCOMING,
            TRADE_OFFICE.name, OWNER, registered, REGISTRATION_FILE,
            _letter(TRADE_OFFICE, (OWNER, FIRST_STREET, TOWN), registered, [
                "Gewerbe-Anmeldung nach § 14 GewO",
                f"Aktenzeichen: {REGISTRATION_FILE}",
                f"Name der Gewerbetreibenden: {OWNER}",
                f"Geschäftsbezeichnung: {BUSINESS}",
                "Rechtsform: Einzelunternehmen",
                f"Angemeldete Tätigkeit: {ACTIVITY}",
                f"Beginn der angemeldeten Tätigkeit: {day(STARTED_ON)}",
                f"Betriebsstätte: {first}",
                "Zahl der Beschäftigten: 0",
                f"Die Anmeldung wurde am {day(registered)} entgegengenommen.",
            ]),
        ),
        made(
            2, "steuerliche-erfassung", "Confirmation of the tax registration", TAX_OFFICE, INCOMING,
            TAX_OFFICE_PARTY.name, BUSINESS, confirmed, TAX_NUMBER,
            incoming(TAX_OFFICE_PARTY, confirmed, [
                "Mitteilung über die steuerliche Erfassung",
                f"Steuernummer: {TAX_NUMBER}",
                f"Sie werden ab dem {day(STARTED_ON)} unter dieser Steuernummer geführt.",
                f"Erfasste Tätigkeit: {ACTIVITY}",
                "Nach Ihren Angaben wenden Sie die Kleinunternehmerregelung nach § 19 UStG an.",
                "Eine Umsatzsteuer-Identifikationsnummer wurde nicht erteilt.",
                "Bitte geben Sie die Steuernummer bei jedem Schreiben an das Finanzamt an.",
            ]),
        ),
        made(
            3, "lieferantenrechnung-naturfarben", "Supplier invoice for materials", SUPPLIER_INVOICE, INCOMING,
            PAINTS.name, BUSINESS, PAINTS_INVOICE.issued, PAINTS_INVOICE.number,
            incoming(PAINTS, PAINTS_INVOICE.issued, _invoice_body(PAINTS_INVOICE, [
                f"Verwendungszweck: {PAINTS_INVOICE.number}",
                f"IBAN: {PAINTS_IBAN} (Testkonto, nicht zahlbar)",
                f"USt-IdNr.: {PAINTS_VAT_ID}",
            ])),
        ),
        made(
            4, "lieferantenrechnung-atelierbedarf", "Second supplier invoice", SUPPLIER_INVOICE, INCOMING,
            SUPPLIES.name, BUSINESS, SUPPLIES_INVOICE.issued, SUPPLIES_INVOICE.number,
            incoming(SUPPLIES, SUPPLIES_INVOICE.issued, _invoice_body(SUPPLIES_INVOICE, [
                f"Verwendungszweck: {SUPPLIES_INVOICE.number}",
                f"IBAN: {SUPPLIES_IBAN} (Testkonto, nicht zahlbar)",
                f"USt-IdNr.: {SUPPLIES_VAT_ID}",
            ])),
        ),
        made(
            5, "kundenrechnung-sommerfest", "Customer invoice for an event", CUSTOMER_INVOICE_CATEGORY, OUTGOING,
            BUSINESS, AGENCY.name, EVENT_INVOICE.issued, EVENT_INVOICE.number,
            _letter(EVENT_INVOICE.seller, AGENCY.block, EVENT_INVOICE.issued, _invoice_body(EVENT_INVOICE, [
                f"Inhaberin: {OWNER}",
                f"Steuernummer: {TAX_NUMBER}",
                f"IBAN: {OWN_IBAN} (Testkonto, nicht zahlbar)",
            ])),
        ),
        made(
            6, "kundenrechnung-brauthenna", "Second customer invoice", CUSTOMER_INVOICE_CATEGORY, OUTGOING,
            BUSINESS, WEDDINGS.name, WEDDING_INVOICE.issued, WEDDING_INVOICE.number,
            _letter(WEDDING_INVOICE.seller, WEDDINGS.block, WEDDING_INVOICE.issued, _invoice_body(WEDDING_INVOICE, [
                f"Inhaberin: {OWNER}",
                f"Steuernummer: {TAX_NUMBER}",
                f"IBAN: {OWN_IBAN} (Testkonto, nicht zahlbar)",
            ])),
        ),
        made(
            7, "xrechnung-atelierbedarf", "Incoming XRechnung", E_INVOICE, INCOMING,
            SUPPLIES.name, BUSINESS, SUPPLIES_INVOICE.issued, SUPPLIES_INVOICE.number, (),
            xml=_xrechnung(SUPPLIES_INVOICE, owner_at(SUPPLIES_INVOICE.issued), SUPPLIES_VAT_ID, SUPPLIES_IBAN),
        ),
        made(
            8, "mahnung-naturfarben", "Payment reminder for the first supplier invoice", REMINDER_OR_CREDIT,
            INCOMING, PAINTS.name, BUSINESS, REMINDED_ON, PAINTS_INVOICE.number,
            incoming(PAINTS, REMINDED_ON, [
                "Mahnung",
                f"Unsere Rechnung {PAINTS_INVOICE.number} vom {day(PAINTS_INVOICE.issued)} ist noch nicht beglichen.",
                f"Betrag der Rechnung: {euro(PAINTS_INVOICE.total)}",
                f"Mahngebühr: {euro(REMINDER_FEE)}",
                f"Offener Betrag: {euro(paid)}",
                f"Bitte zahlen Sie spätestens bis zum {day(REMINDER_DUE)}.",
                f"IBAN: {PAINTS_IBAN} (Testkonto, nicht zahlbar)",
            ]),
        ),
        made(
            9, "betriebshaftpflicht-versicherungsschein", "Business liability insurance policy",
            LIABILITY_INSURANCE, INCOMING, INSURER.name, BUSINESS, insured, POLICY_NUMBER,
            incoming(INSURER, insured, [
                "Versicherungsschein zur Betriebshaftpflichtversicherung",
                f"Versicherungsnummer: {POLICY_NUMBER}",
                f"Versicherungsnehmer: {OWNER}, {BUSINESS}",
                f"Versichertes Risiko: {ACTIVITY}",
                f"Versicherungsbeginn: ab dem {day(POLICY_BEGINS)}",
                f"Ablauf: {day(POLICY_RENEWS)}. Der Vertrag verlängert sich um jeweils ein Jahr.",
                f"Die Kündigung muss dem Versicherer spätestens am {day(POLICY_CANCEL_BY)} zugehen.",
                f"Deckungssumme für Personenschäden und Sachschäden: {euro(COVER)}",
                f"Selbstbeteiligung je Schadenfall: {euro(DEDUCTIBLE)}",
                f"Jahresbeitrag: {euro(PREMIUM)}",
                "Nicht versichert sind Mietsachschäden an gemieteten Räumen.",
                "Nicht versichert sind Schäden durch Farbstoffe ohne dermatologische Prüfung.",
            ]),
        ),
        made(
            10, "beitragsanpassung", "Insurance premium adjustment", LIABILITY_INSURANCE, INCOMING,
            INSURER.name, BUSINESS, adjusted, POLICY_NUMBER,
            incoming(INSURER, adjusted, [
                "Mitteilung zur Beitragsanpassung Ihrer Betriebshaftpflichtversicherung",
                f"Versicherungsnummer: {POLICY_NUMBER}",
                f"Bisheriger Jahresbeitrag: {euro(PREMIUM)}",
                f"Neuer Jahresbeitrag ab dem {day(POLICY_RENEWS)}: {euro(NEW_PREMIUM)}",
                "Der Versicherungsschutz bleibt unverändert.",
                "Sie können den Vertrag innerhalb eines Monats nach Zugang dieser Mitteilung kündigen.",
            ]),
        ),
        made(
            11, "gewerbemietvertrag", "Commercial rental agreement for the workspace", COMMERCIAL_RENT,
            UNKNOWN_DIRECTION, LANDLORD.name, OWNER, leased, LEASE_NUMBER,
            (
                MARK,
                "Gewerbemietvertrag",
                f"Vertragsnummer: {LEASE_NUMBER}",
                f"zwischen {LANDLORD.name}, {LANDLORD.street}, {LANDLORD.town} (Vermieter)",
                f"und {OWNER}, {BUSINESS}, {first} (Mieter)",
                f"§ 1 Mietgegenstand: Atelierraum mit 28 qm, {new}",
                f"§ 2 Mietbeginn: ab dem {day(MOVED_ON)}. Das Mietverhältnis ist befristet bis zum {day(LEASE_ENDS)}.",
                f"§ 3 Miete monatlich: {euro(RENT)} zuzüglich {euro(SERVICE_CHARGE)} Nebenkosten, "
                f"zusammen {euro(RENT + SERVICE_CHARGE)}.",
                f"§ 4 Kaution: {euro(DEPOSIT)} (drei Monatsmieten), zahlbar bis zum {day(MOVED_ON)}.",
                f"§ 5 Der Mieter hält eine Betriebshaftpflichtversicherung über mindestens {euro(REQUIRED_COVER)}.",
                "§ 6 Die Betriebshaftpflichtversicherung des Mieters muss Mietsachschäden einschließen.",
                f"Musterstadt, den {day(leased)}",
            ),
        ),
        made(
            12, "software-abonnement", "Software subscription agreement", SUBSCRIPTION, INCOMING,
            SOFTWARE.name, BUSINESS, ordered, SOFTWARE_NUMBER,
            incoming(SOFTWARE, ordered, [
                "Auftragsbestätigung zu Ihrem Software-Abonnement",
                f"Vertragsnummer: {SOFTWARE_NUMBER}",
                "Tarif: Rechnungsprogramm Start",
                f"Vertragsbeginn: ab dem {day(SOFTWARE_BEGINS)}",
                f"Preis: {euro(SOFTWARE_NET)} monatlich zuzüglich 19 % Umsatzsteuer ({euro(software_vat)}), "
                f"zusammen {euro(SOFTWARE_NET + software_vat)}",
                f"Mindestlaufzeit 12 Monate, also bis zum {day(SOFTWARE_TERM_ENDS)}.",
                "Der Vertrag verlängert sich danach um jeweils 12 Monate.",
                f"Die Kündigung muss spätestens am {day(SOFTWARE_CANCEL_BY)} eingehen.",
            ]),
        ),
        made(
            13, "finanzamt-anforderung", "Tax office letter requesting information", TAX_OFFICE, INCOMING,
            TAX_OFFICE_PARTY.name, BUSINESS, asked, TAX_NUMBER,
            incoming(TAX_OFFICE_PARTY, asked, [
                "Anforderung von Unterlagen",
                f"Steuernummer: {TAX_NUMBER}",
                f"Sie haben uns die Verlegung Ihrer Betriebsstätte zum {day(MOVED_ON)} mitgeteilt.",
                "Bitte reichen Sie eine Kopie des Mietvertrags für die neue Betriebsstätte ein.",
                "Bitte reichen Sie außerdem die Bestätigung des Gewerbeamts über die neue Anschrift ein.",
                f"Bitte antworten Sie bis zum {day(TAX_REPLY_BY)}.",
                "Dieses Schreiben ist kein Steuerbescheid.",
            ]),
        ),
        made(
            14, "gewerbeummeldung-bestaetigung", "Confirmation of the change of business address", REGISTRATION,
            INCOMING, TRADE_OFFICE.name, OWNER, moved, MOVE_FILE,
            _letter(TRADE_OFFICE, (OWNER, NEW_STREET, TOWN), moved, [
                "Bestätigung der Gewerbe-Ummeldung nach § 14 GewO",
                f"Aktenzeichen: {MOVE_FILE}",
                f"Bezug: Gewerbe-Anmeldung {REGISTRATION_FILE}",
                f"Geschäftsbezeichnung: {BUSINESS}",
                f"Bisherige Betriebsstätte: {first}",
                f"Neue Betriebsstätte: {new}",
                f"Die Änderung gilt ab dem {day(MOVED_ON)}.",
                f"Die angemeldete Tätigkeit bleibt unverändert: {ACTIVITY}",
            ]),
        ),
        made(
            # Sent by the agency to the business, like the insurer's letters: incoming.
            15, "lieferantenstammblatt", "Supplier onboarding form", OTHER, INCOMING,
            AGENCY.name, BUSINESS, form, "LS-2026-118",
            _letter(AGENCY, us_then.block, form, [
                "Lieferantenstammblatt (Selbstauskunft neuer Lieferanten)",
                "Vorgangsnummer: LS-2026-118",
                "Wir möchten Sie als Lieferantin für unsere Veranstaltungen aufnehmen.",
                f"Bitte senden Sie das ausgefüllte Formular bis zum {day(FORM_RETURN_BY)} zurück.",
                "Bitte lassen Sie Felder frei, zu denen Sie keine Angabe haben.",
                *(f"{field}:" for field in FORM_FIELDS),
            ]),
            form_fields=FORM_FIELDS,
        ),
    )  # fmt: skip


DOCUMENTS = _documents()
BY_ID = {document.doc_id: document for document in DOCUMENTS}

# What one document is to another: (from, relationship, to, what both documents state, why).
# The fourth entry is checked: it has to stand in both documents.
RELATIONSHIPS = (
    ("D02", "confirms", "D01", ACTIVITY, "The tax office registers the business the trade office registered."),
    (
        "D07",
        "possible_duplicate_of",
        "D04",
        SUPPLIES_INVOICE.number,
        "The same invoice number, supplier, and amounts, once as PDF and once as XML.",
    ),
    ("D08", "reminds_of", "D03", PAINTS_INVOICE.number, "The reminder names the invoice number and its amount."),
    ("D10", "adjusts", "D09", POLICY_NUMBER, "The same policy number; the yearly premium changes."),
    (
        "D11",
        "requires_cover_of",
        "D09",
        "Betriebshaftpflichtversicherung",
        "The lease asks for a liability insurance; the policy is the one the business has.",
    ),
    ("D14", "changes", "D01", REGISTRATION_FILE, "The registered place of business moves."),
    ("D14", "follows_from", "D11", NEW_STREET, "The new place of business is the rented workspace."),
    ("D13", "asks_for", "D11", "mietvertrag", "The tax office asks for a copy of the lease."),
    ("D13", "asks_for", "D14", "Gewerbeamt", "The tax office asks for the trade office's confirmation of the move."),
    ("D13", "same_tax_number_as", "D02", TAX_NUMBER, "Both letters carry the tax number."),
    ("D05", "invoices_sender_of", "D15", AGENCY.name, "The agency that sent the form is the invoice's customer."),
    ("D06", "carries_address_of", "D14", NEW_STREET, "Written after the move, with the new address."),
)
# Documents that refer to no other one: the software subscription stands for itself.
STANDALONE = ("D12",)


def profile() -> BusinessProfile:
    """The business as its HausKompass profile, at AS_OF."""
    postal, city = TOWN.split(" ", 1)
    return BusinessProfile(
        owner_name=OWNER,
        business_name=BUSINESS,
        street=NEW_STREET,
        postal_code=postal,
        city=city,
        activity="Henna art and creative services",
        business_type=TRADE,
        start_date=STARTED_ON.isoformat(),
        small_business=YES,
        tax_number=TAX_NUMBER,
        email=EMAIL,
        phone=PHONE,
        employees=0,
        trade_registered_on=REGISTERED_ON.isoformat(),
        fictional=True,
    )


def pdf(document: Document) -> bytes:
    """The document as a PDF: its lines, and empty fields where it is a form. The same bytes every time."""
    with pymupdf.open() as file:
        page = file.new_page()
        for number, line in enumerate(document.lines):
            page.insert_text((56, 60 + 15 * number), line, fontsize=9.5)
            field = line.removesuffix(":")
            if field in document.form_fields:
                widget = pymupdf.Widget()
                # A dot in a field name would make it a group of fields.
                widget.field_name = field.replace(".", "")
                widget.field_label = field
                widget.field_type = pymupdf.PDF_WIDGET_TYPE_TEXT  # type: ignore[attr-defined]
                widget.rect = pymupdf.Rect(300, 50 + 15 * number, 540, 63 + 15 * number)
                page.add_widget(widget)
        file.set_metadata({})
        return file.tobytes(no_new_id=True, deflate=True)


def file_bytes(document: Document) -> bytes:
    return document.xml if document.xml is not None else pdf(document)
