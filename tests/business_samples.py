"""Twelve synthetic documents of a fictional business, one for each category.

Nothing here is real: the business, its partners, and every number are
made up, and each document says SYNTHETISCH. The business is the bicycle
workshop of the fictional Jonas Beispiel.
"""

import io
from email.message import EmailMessage

import pymupdf
from PIL import Image

from document_assistant.business_documents import (
    AUTHORITY,
    BANK,
    COMMERCIAL_RENT,
    CONTRACT,
    CUSTOMER_INVOICE,
    E_INVOICE,
    INCOMING,
    LIABILITY_INSURANCE,
    OUTGOING,
    REGISTRATION,
    REMINDER_OR_CREDIT,
    SUBSCRIPTION,
    SUPPLIER_INVOICE,
    TAX_OFFICE,
    UNKNOWN_DIRECTION,
)
from document_assistant.business_profile import NO, TRADE, BusinessProfile

PROFILE = BusinessProfile(
    owner_name="Jonas Beispiel",
    business_name="Beispiel Fahrradwerkstatt",
    street="Musterweg 3",
    postal_code="54321",
    city="Beispielstadt",
    activity="Bicycle repair and sales",
    business_type=TRADE,
    start_date="2023-05-02",
    small_business=NO,
    vat_id="DE123456788",
    tax_number="000/000/00000",
    email="werkstatt@beispiel-fahrrad.example",
    phone="030 23125 027",
    employees=2,
    trade_registered_on="2023-04-20",
    commercial_register=NO,
    fictional=True,
)
US = ["Beispiel Fahrradwerkstatt", "Musterweg 3", "54321 Beispielstadt"]


def pdf(lines: list[str]) -> bytes:
    """A one-page PDF with the lines as text."""
    document = pymupdf.open()
    page = document.new_page()
    for number, line in enumerate(lines):
        page.insert_text((60, 60 + 14 * number), line, fontsize=10)
    return document.tobytes()


def letter(sender: str, sender_address: str, recipient: list[str], body: list[str]) -> list[str]:
    """The lines of a business letter: letterhead, return address, address block, text."""
    return [sender, f"{sender} · {sender_address}", "", *recipient, "", "SYNTHETISCH - kein echtes Dokument", *body]


def image(kind: str) -> bytes:
    """A blank picture; what it "says" is given to the text recognition by the test."""
    buffer = io.BytesIO()
    Image.new("RGB", (200, 280), "white").save(buffer, format=kind)
    return buffer.getvalue()


REGISTRATION_LINES = letter(
    "Stadt Beispielstadt - Gewerbeamt",
    "Rathausplatz 1 · 54321 Beispielstadt",
    ["Jonas Beispiel", "Musterweg 3", "54321 Beispielstadt"],
    [
        "Gewerbe-Anmeldung nach § 14 GewO",
        "Aktenzeichen: GA-2023-0417",
        "Angemeldete Tätigkeit: Reparatur und Verkauf von Fahrrädern",
        "Beginn der angemeldeten Tätigkeit: 02.05.2023",
        "Betriebsstätte: Musterweg 3, 54321 Beispielstadt",
    ],
)
TAX_OFFICE_LINES = letter(
    "Finanzamt Beispielstadt",
    "Steuerweg 9 · 54321 Beispielstadt",
    US,
    [
        "Bescheid über die Festsetzung der Umsatzsteuer-Vorauszahlung",
        "Steuernummer: 000/000/00000",
        "Festsetzung für das 3. Quartal 2026",
        "Zu zahlen: 412,30 EUR",
        "Fällig am 10.11.2026",
        "Rechtsbehelfsbelehrung: Gegen diesen Bescheid ist der Einspruch gegeben.",
    ],
)
SUPPLIER_INVOICE_LINES = letter(
    "Radteile Muster GmbH",
    "Lagerstraße 5 · 10115 Berlin",
    US,
    [
        "Rechnung",
        "Rechnungsnummer: RT-2026-0815",
        "Rechnungsdatum: 03.11.2026",
        "Kundennummer: K-4471",
        "20 Fahrradketten",
        "Nettobetrag: 400,00 EUR",
        "Umsatzsteuer 19 %: 76,00 EUR",
        "Gesamtbetrag: 476,00 EUR",
        "Zahlbar bis 17.11.2026",
        "USt-IdNr.: DE136695976",
    ],
)
CUSTOMER_INVOICE_LINES = letter(
    "Beispiel Fahrradwerkstatt",
    "Musterweg 3 · 54321 Beispielstadt",
    ["Kurierdienst Flink GmbH", "Hafenallee 2", "20095 Hamburg"],
    [
        "Rechnung",
        "Rechnungsnummer: 2026-031",
        "Rechnungsdatum: 12.11.2026",
        "Leistungsdatum: 10.11.2026",
        "Inspektion von 6 Lastenrädern",
        "Nettobetrag: 540,00 EUR",
        "Umsatzsteuer 19 %: 102,60 EUR",
        "Gesamtbetrag: 642,60 EUR",
        "Zahlbar bis 26.11.2026",
        "Steuernummer: 000/000/00000",
    ],
)
BANK_LINES = letter(
    "Musterbank eG",
    "Bankplatz 1 · 54321 Beispielstadt",
    US,
    [
        "Kontoauszug Nr. 11/2026 - Geschäftskonto",
        "IBAN: DE02 1203 0000 0000 2020 51",
        "Alter Kontostand: 3.210,45 EUR",
        "Buchungstag 05.11.2026 Valuta 05.11.2026 Radteile Muster GmbH -476,00",
        "Neuer Kontostand: 2.734,45 EUR",
    ],
)
RENT_LINES = [
    "SYNTHETISCH - kein echtes Dokument",
    "Gewerbemietvertrag",
    "zwischen Immobilien Muster KG (Vermieter)",
    "und Jonas Beispiel, Beispiel Fahrradwerkstatt (Mieter)",
    "§ 1 Mietgegenstand: Ladenlokal mit Werkstatt, Musterweg 3",
    "§ 2 Mietbeginn: ab dem 01.05.2023",
    "§ 3 Die monatliche Miete beträgt 850,00 EUR zuzüglich Nebenkosten.",
    "§ 4 Kaution: drei Monatsmieten",
    "Vertragsnummer: GM-2023-12",
]
INSURANCE_LINES = letter(
    "Muster Versicherung AG",
    "Sicherheitsring 4 · 50667 Köln",
    US,
    [
        "Versicherungsschein zur Betriebshaftpflichtversicherung",
        "Versicherungsnummer: BH-778899",
        "Versicherungsnehmer: Jonas Beispiel",
        "Deckungssumme: 5.000.000 EUR pauschal",
        "Jahresbeitrag: 389,00 EUR",
        "Versicherungsbeginn: ab dem 01.06.2023",
    ],
)
CONTRACT_LINES = [
    "SYNTHETISCH - kein echtes Dokument",
    "Rahmenvertrag über Wartungsleistungen",
    "zwischen Kurierdienst Flink GmbH (Auftraggeber)",
    "und Beispiel Fahrradwerkstatt (Auftragnehmer)",
    "§ 1 Vertragsgegenstand: regelmäßige Inspektion der Lastenräder",
    "§ 2 Vergütung: nach Aufwand",
    "§ 3 Vertragslaufzeit: 12 Monate, Kündigungsfrist 3 Monate",
    "Vertragsnummer: RV-2026-07",
]
SUBSCRIPTION_LINES = letter(
    "Stadtwerke Muster GmbH",
    "Energieweg 8 · 54321 Beispielstadt",
    US,
    [
        "Vertragsbestätigung zu Ihrem Stromliefervertrag",
        "Kundennummer: SW-553311",
        "Tarif: Gewerbestrom Basis",
        "Grundpreis und Arbeitspreis laut Preisblatt",
        "Monatlicher Abschlag: 95,00 EUR",
        "Mindestlaufzeit 12 Monate, verlängert sich um jeweils einen Monat",
        "Lieferbeginn: ab dem 01.01.2027",
    ],
)
REMINDER_LINES = letter(
    "Radteile Muster GmbH",
    "Lagerstraße 5 · 10115 Berlin",
    US,
    [
        "Mahnung",
        "Unsere Rechnung RT-2026-0711 ist noch nicht beglichen.",
        "Rechnungsnummer: RT-2026-0711",
        "Offener Betrag: 238,00 EUR",
        "Mahngebühr: 5,00 EUR",
        "Bitte zahlen Sie spätestens bis zum 30.11.2026.",
    ],
)


def chamber_email() -> bytes:
    message = EmailMessage()
    message["From"] = "Industrie- und Handelskammer Beispielstadt <beitrag@ihk-beispielstadt.example>"
    message["To"] = "werkstatt@beispiel-fahrrad.example"
    message["Subject"] = "Ihr IHK-Beitragsbescheid 2026 (SYNTHETISCH)"
    message["Date"] = "Mon, 02 Nov 2026 09:15:00 +0100"
    message.set_content(
        "Sehr geehrter Herr Beispiel,\n\n"
        "als Pflichtmitglied der Industrie- und Handelskammer erhalten Sie den\n"
        "Beitragsbescheid für das Beitragsjahr 2026.\n"
        "Mitgliedsnummer: M-203344\n"
        "Kammerbeitrag: 150,00 EUR\n"
        "Fällig am 01.12.2026\n"
    )
    return message.as_bytes()


XRECHNUNG = b"""<?xml version="1.0" encoding="UTF-8"?>
<Invoice xmlns="urn:oasis:names:specification:ubl:schema:xsd:Invoice-2"
  xmlns:cac="urn:oasis:names:specification:ubl:schema:xsd:CommonAggregateComponents-2"
  xmlns:cbc="urn:oasis:names:specification:ubl:schema:xsd:CommonBasicComponents-2">
  <cbc:CustomizationID>urn:cen.eu:en16931:2017#compliant#urn:xeinkauf.de:kosit:xrechnung_3.0</cbc:CustomizationID>
  <cbc:ID>2026-032</cbc:ID>
  <cbc:IssueDate>2026-11-20</cbc:IssueDate>
  <cbc:DueDate>2026-12-04</cbc:DueDate>
  <cbc:InvoiceTypeCode>380</cbc:InvoiceTypeCode>
  <cbc:DocumentCurrencyCode>EUR</cbc:DocumentCurrencyCode>
  <cbc:BuyerReference>04011000-12345-06</cbc:BuyerReference>
  <cac:AccountingSupplierParty><cac:Party>
    <cac:PostalAddress><cbc:StreetName>Musterweg 3</cbc:StreetName><cbc:CityName>Beispielstadt</cbc:CityName>
      <cbc:PostalZone>54321</cbc:PostalZone></cac:PostalAddress>
    <cac:PartyTaxScheme><cbc:CompanyID>DE123456788</cbc:CompanyID>
      <cac:TaxScheme><cbc:ID>VAT</cbc:ID></cac:TaxScheme></cac:PartyTaxScheme>
    <cac:PartyLegalEntity><cbc:RegistrationName>Beispiel Fahrradwerkstatt</cbc:RegistrationName></cac:PartyLegalEntity>
  </cac:Party></cac:AccountingSupplierParty>
  <cac:AccountingCustomerParty><cac:Party>
    <cac:PostalAddress><cbc:StreetName>Rathausplatz 1</cbc:StreetName><cbc:CityName>Beispielstadt</cbc:CityName>
      <cbc:PostalZone>54321</cbc:PostalZone></cac:PostalAddress>
    <cac:PartyLegalEntity><cbc:RegistrationName>Stadt Beispielstadt</cbc:RegistrationName></cac:PartyLegalEntity>
  </cac:Party></cac:AccountingCustomerParty>
  <cac:TaxTotal><cbc:TaxAmount currencyID="EUR">57.00</cbc:TaxAmount></cac:TaxTotal>
  <cac:LegalMonetaryTotal>
    <cbc:TaxExclusiveAmount currencyID="EUR">300.00</cbc:TaxExclusiveAmount>
    <cbc:TaxInclusiveAmount currencyID="EUR">357.00</cbc:TaxInclusiveAmount>
    <cbc:PayableAmount currencyID="EUR">357.00</cbc:PayableAmount>
  </cac:LegalMonetaryTotal>
</Invoice>
"""

ZUGFERD_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rsm:CrossIndustryInvoice
  xmlns:rsm="urn:un:unece:uncefact:data:standard:CrossIndustryInvoice:100"
  xmlns:ram="urn:un:unece:uncefact:data:standard:ReusableAggregateBusinessInformationEntity:100"
  xmlns:udt="urn:un:unece:uncefact:data:standard:UnqualifiedDataType:100">
  <rsm:ExchangedDocumentContext><ram:GuidelineSpecifiedDocumentContextParameter>
    <ram:ID>urn:cen.eu:en16931:2017#conformant#urn:factur-x.eu:1p0:extended</ram:ID>
  </ram:GuidelineSpecifiedDocumentContextParameter></rsm:ExchangedDocumentContext>
  <rsm:ExchangedDocument><ram:ID>RT-2026-0902</ram:ID><ram:TypeCode>380</ram:TypeCode>
    <ram:IssueDateTime><udt:DateTimeString format="102">20261118</udt:DateTimeString></ram:IssueDateTime>
  </rsm:ExchangedDocument>
  <rsm:SupplyChainTradeTransaction>
    <ram:ApplicableHeaderTradeAgreement>
      <ram:SellerTradeParty><ram:Name>Radteile Muster GmbH</ram:Name>
        <ram:PostalTradeAddress><ram:PostcodeCode>10115</ram:PostcodeCode><ram:LineOne>Lagerstraße 5</ram:LineOne>
          <ram:CityName>Berlin</ram:CityName></ram:PostalTradeAddress>
        <ram:SpecifiedTaxRegistration><ram:ID schemeID="VA">DE136695976</ram:ID></ram:SpecifiedTaxRegistration>
      </ram:SellerTradeParty>
      <ram:BuyerTradeParty><ram:Name>Beispiel Fahrradwerkstatt</ram:Name></ram:BuyerTradeParty>
    </ram:ApplicableHeaderTradeAgreement>
    <ram:ApplicableHeaderTradeSettlement><ram:InvoiceCurrencyCode>EUR</ram:InvoiceCurrencyCode>
      <ram:SpecifiedTradePaymentTerms><ram:DueDateDateTime>
        <udt:DateTimeString format="102">20261202</udt:DateTimeString></ram:DueDateDateTime>
      </ram:SpecifiedTradePaymentTerms>
      <ram:SpecifiedTradeSettlementHeaderMonetarySummation>
        <ram:TaxBasisTotalAmount>200.00</ram:TaxBasisTotalAmount>
        <ram:TaxTotalAmount currencyID="EUR">38.00</ram:TaxTotalAmount>
        <ram:GrandTotalAmount>238.00</ram:GrandTotalAmount>
        <ram:DuePayableAmount>238.00</ram:DuePayableAmount>
      </ram:SpecifiedTradeSettlementHeaderMonetarySummation>
    </ram:ApplicableHeaderTradeSettlement>
  </rsm:SupplyChainTradeTransaction>
</rsm:CrossIndustryInvoice>
""".encode()


def zugferd_pdf() -> bytes:
    """A PDF invoice with its XML inside, as ZUGFeRD / Factur-X has it."""
    document = pymupdf.open()
    page = document.new_page()
    lines = ["Radteile Muster GmbH", "Rechnung RT-2026-0902", "SYNTHETISCH", "Gesamtbetrag: 238,00 EUR"]
    for number, line in enumerate(lines):
        page.insert_text((60, 60 + 14 * number), line, fontsize=10)
    document.embfile_add("factur-x.xml", ZUGFERD_XML)
    return document.tobytes()


# What the text recognition is given to "read" from the two pictures.
IMAGE_TEXTS = {"finanzamt.png": "\n".join(TAX_OFFICE_LINES), "betriebshaftpflicht.jpg": "\n".join(INSURANCE_LINES)}

# (filename, bytes, category, direction): one document for each category.
SAMPLES: list[tuple[str, bytes, str, str]] = [
    ("gewerbeanmeldung.pdf", pdf(REGISTRATION_LINES), REGISTRATION, INCOMING),
    ("finanzamt.png", image("PNG"), TAX_OFFICE, INCOMING),
    ("lieferantenrechnung.pdf", pdf(SUPPLIER_INVOICE_LINES), SUPPLIER_INVOICE, INCOMING),
    ("kundenrechnung.pdf", pdf(CUSTOMER_INVOICE_LINES), CUSTOMER_INVOICE, OUTGOING),
    ("xrechnung.xml", XRECHNUNG, E_INVOICE, OUTGOING),
    ("kontoauszug.pdf", pdf(BANK_LINES), BANK, INCOMING),
    ("gewerbemietvertrag.pdf", pdf(RENT_LINES), COMMERCIAL_RENT, UNKNOWN_DIRECTION),
    ("betriebshaftpflicht.jpg", image("JPEG"), LIABILITY_INSURANCE, INCOMING),
    ("rahmenvertrag.pdf", pdf(CONTRACT_LINES), CONTRACT, UNKNOWN_DIRECTION),
    ("stromliefervertrag.pdf", pdf(SUBSCRIPTION_LINES), SUBSCRIPTION, INCOMING),
    ("ihk-beitragsbescheid.eml", chamber_email(), AUTHORITY, INCOMING),
    ("mahnung.pdf", pdf(REMINDER_LINES), REMINDER_OR_CREDIT, INCOMING),
]
