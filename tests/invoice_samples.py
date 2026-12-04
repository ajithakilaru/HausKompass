"""Synthetic invoices of the fictional bicycle workshop of business_samples.py.

Five make up the set the tests add together: a supplier invoice, a second
file of the same invoice (a possible duplicate), a credit note for it, an
outgoing XRechnung, and an outgoing PDF invoice. The rest are single
cases: a reminder, a small-business invoice, invoices with mistakes.
Nothing here is real, and every document says SYNTHETISCH.
"""

from business_samples import US, letter, pdf

SUPPLIER = ("Radteile Muster GmbH", "Lagerstraße 5 · 10115 Berlin")
OURS = ("Beispiel Fahrradwerkstatt", "Musterweg 3 · 54321 Beispielstadt")
CUSTOMER = ["Kurierdienst Flink GmbH", "Hafenallee 2", "20095 Hamburg"]

SUPPLIER_BODY = [
    "Rechnung",
    "Rechnungsnummer: RT-2026-0815",
    "Rechnungsdatum: 03.11.2026",
    "Lieferdatum: 02.11.2026",
    "Bestellnummer: B-7781",
    "20 Fahrradketten",
    "Nettobetrag: 400,00 EUR",
    "Umsatzsteuer 19 %: 76,00 EUR",
    "Gesamtbetrag: 476,00 EUR",
    "Zahlbar bis 17.11.2026",
    "Verwendungszweck: RT-2026-0815 K-4471",
    "USt-IdNr.: DE136695976",
]
SUPPLIER_LINES = letter(*SUPPLIER, US, SUPPLIER_BODY)
# The same invoice again, as another file: sent a second time as a copy.
DUPLICATE_LINES = letter(*SUPPLIER, US, ["Kopie", *SUPPLIER_BODY])
CREDIT_NOTE_LINES = letter(
    *SUPPLIER,
    US,
    [
        "Gutschrift Nr. GS-2026-0042 zur Rechnung RT-2026-0815",
        "Gutschriftsdatum: 10.11.2026",
        "2 Fahrradketten zurückgegeben",
        "Nettobetrag: 40,00 EUR",
        "Umsatzsteuer 19 %: 7,60 EUR",
        "Gutschriftsbetrag: 47,60 EUR",
        "USt-IdNr.: DE136695976",
    ],
)
CUSTOMER_LINES = letter(
    *OURS,
    CUSTOMER,
    [
        "Rechnung",
        "Rechnungsnummer: 2026-031",
        "Rechnungsdatum: 12.11.2026",
        "Leistungszeitraum: 01.11.2026 bis 10.11.2026",
        "Vertragsnummer: RV-2026-07",
        "Inspektion von 6 Lastenrädern",
        "Nettobetrag: 540,00 EUR",
        "Umsatzsteuer 19 %: 102,60 EUR",
        "Gesamtbetrag: 642,60 EUR",
        "Zahlbar innerhalb von 14 Tagen ohne Abzug",
        "Steuernummer: 000/000/00000",
    ],
)
REMINDER_LINES = letter(
    *SUPPLIER,
    US,
    [
        "Mahnung",
        "Unsere Rechnung RT-2026-0815 ist noch nicht beglichen.",
        "Offener Betrag: 476,00 EUR",
        "Mahngebühr: 5,00 EUR",
        "Bitte zahlen Sie spätestens bis zum 30.11.2026.",
    ],
)
# An outgoing invoice as a small business writes it: no VAT, and the note that says why.
SMALL_BUSINESS_LINES = letter(
    *OURS,
    CUSTOMER,
    [
        "Rechnung",
        "Rechnungsnummer: 2026-040",
        "Rechnungsdatum: 20.11.2026",
        "Leistungsdatum: 19.11.2026",
        "Reparatur eines Lastenrads",
        "Rechnungsbetrag: 180,00 EUR",
        "Gemäß § 19 Abs. 1 UStG wird keine Umsatzsteuer berechnet.",
        "Zahlbar bis 04.12.2026",
        "Steuernummer: 000/000/00000",
    ],
)
# Net and tax do not add up to the total, the tax does not fit the rate, and the due date is too early.
WRONG_SUMS_LINES = letter(
    *SUPPLIER,
    US,
    [
        "Rechnung",
        "Rechnungsnummer: RT-2026-0999",
        "Rechnungsdatum: 03.11.2026",
        "Nettobetrag: 100,00 EUR",
        "Umsatzsteuer 19 %: 21,00 EUR",
        "Gesamtbetrag: 125,00 EUR",
        "Zahlbar bis 01.11.2026",
        "USt-IdNr.: DE136695977",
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
        "Buchungstag 16.11.2026 Valuta 16.11.2026 Radteile Muster GmbH -476,00",
        "Buchungstag 18.11.2026 Valuta 18.11.2026 Miete November -1.476,00",
        "Neuer Kontostand: 1.258,45 EUR",
    ],
)

_UBL_HEAD = """<?xml version="1.0" encoding="UTF-8"?>
<Invoice xmlns="urn:oasis:names:specification:ubl:schema:xsd:Invoice-2"
  xmlns:cac="urn:oasis:names:specification:ubl:schema:xsd:CommonAggregateComponents-2"
  xmlns:cbc="urn:oasis:names:specification:ubl:schema:xsd:CommonBasicComponents-2">
  <cbc:CustomizationID>urn:cen.eu:en16931:2017#compliant#urn:xeinkauf.de:kosit:xrechnung_3.0</cbc:CustomizationID>
"""
_SELLER = """  <cac:AccountingSupplierParty><cac:Party>
    <cac:PostalAddress><cbc:StreetName>Musterweg 3</cbc:StreetName><cbc:CityName>Beispielstadt</cbc:CityName>
      <cbc:PostalZone>54321</cbc:PostalZone>
      <cac:Country><cbc:IdentificationCode>DE</cbc:IdentificationCode></cac:Country></cac:PostalAddress>
    <cac:PartyTaxScheme><cbc:CompanyID>DE123456788</cbc:CompanyID>
      <cac:TaxScheme><cbc:ID>VAT</cbc:ID></cac:TaxScheme></cac:PartyTaxScheme>
    <cac:PartyLegalEntity><cbc:RegistrationName>Beispiel Fahrradwerkstatt</cbc:RegistrationName></cac:PartyLegalEntity>
  </cac:Party></cac:AccountingSupplierParty>
"""
_BUYER = """  <cac:AccountingCustomerParty><cac:Party>
    <cac:PostalAddress><cbc:StreetName>Rathausplatz 1</cbc:StreetName><cbc:CityName>Beispielstadt</cbc:CityName>
      <cbc:PostalZone>54321</cbc:PostalZone>
      <cac:Country><cbc:IdentificationCode>DE</cbc:IdentificationCode></cac:Country></cac:PostalAddress>
    <cac:PartyLegalEntity><cbc:RegistrationName>Stadt Beispielstadt</cbc:RegistrationName></cac:PartyLegalEntity>
  </cac:Party></cac:AccountingCustomerParty>
"""

# An outgoing XRechnung with everything the checks of this app ask for.
XRECHNUNG = (
    _UBL_HEAD
    + """  <cbc:ID>2026-032</cbc:ID>
  <cbc:IssueDate>2026-11-20</cbc:IssueDate>
  <cbc:DueDate>2026-12-04</cbc:DueDate>
  <cbc:InvoiceTypeCode>380</cbc:InvoiceTypeCode>
  <cbc:DocumentCurrencyCode>EUR</cbc:DocumentCurrencyCode>
  <cbc:BuyerReference>04011000-12345-06</cbc:BuyerReference>
  <cac:OrderReference><cbc:ID>BEST-2026-118</cbc:ID></cac:OrderReference>
  <cac:ContractDocumentReference><cbc:ID>RV-2026-07</cbc:ID></cac:ContractDocumentReference>
"""
    + _SELLER
    + _BUYER
    + """  <cac:Delivery><cbc:ActualDeliveryDate>2026-11-18</cbc:ActualDeliveryDate></cac:Delivery>
  <cac:PaymentMeans><cbc:PaymentMeansCode>58</cbc:PaymentMeansCode><cbc:PaymentID>2026-032</cbc:PaymentID>
    <cac:PayeeFinancialAccount><cbc:ID>DE02120300000000202051</cbc:ID></cac:PayeeFinancialAccount>
  </cac:PaymentMeans>
  <cac:TaxTotal><cbc:TaxAmount currencyID="EUR">57.00</cbc:TaxAmount>
    <cac:TaxSubtotal><cbc:TaxableAmount currencyID="EUR">300.00</cbc:TaxableAmount>
      <cbc:TaxAmount currencyID="EUR">57.00</cbc:TaxAmount>
      <cac:TaxCategory><cbc:ID>S</cbc:ID><cbc:Percent>19</cbc:Percent>
        <cac:TaxScheme><cbc:ID>VAT</cbc:ID></cac:TaxScheme></cac:TaxCategory></cac:TaxSubtotal></cac:TaxTotal>
  <cac:LegalMonetaryTotal>
    <cbc:LineExtensionAmount currencyID="EUR">300.00</cbc:LineExtensionAmount>
    <cbc:TaxExclusiveAmount currencyID="EUR">300.00</cbc:TaxExclusiveAmount>
    <cbc:TaxInclusiveAmount currencyID="EUR">357.00</cbc:TaxInclusiveAmount>
    <cbc:PayableAmount currencyID="EUR">357.00</cbc:PayableAmount>
  </cac:LegalMonetaryTotal>
  <cac:InvoiceLine><cbc:ID>1</cbc:ID><cbc:InvoicedQuantity unitCode="C62">4</cbc:InvoicedQuantity>
    <cbc:LineExtensionAmount currencyID="EUR">300.00</cbc:LineExtensionAmount>
    <cac:Item><cbc:Name>Inspektion Dienstfahrrad (SYNTHETISCH)</cbc:Name></cac:Item>
    <cac:Price><cbc:PriceAmount currencyID="EUR">75.00</cbc:PriceAmount></cac:Price></cac:InvoiceLine>
</Invoice>
"""
).encode()

# An XRechnung that breaks rules: no buyer reference, no payment instructions,
# no line, and 19 % of 300.00 is not 60.00 (though the totals add up).
XRECHNUNG_BROKEN = (
    _UBL_HEAD
    + """  <cbc:ID>2026-033</cbc:ID>
  <cbc:IssueDate>2026-11-21</cbc:IssueDate>
  <cbc:InvoiceTypeCode>380</cbc:InvoiceTypeCode>
  <cbc:DocumentCurrencyCode>EUR</cbc:DocumentCurrencyCode>
"""
    + _SELLER
    + _BUYER
    + """  <cac:TaxTotal><cbc:TaxAmount currencyID="EUR">60.00</cbc:TaxAmount>
    <cac:TaxSubtotal><cbc:TaxableAmount currencyID="EUR">300.00</cbc:TaxableAmount>
      <cbc:TaxAmount currencyID="EUR">60.00</cbc:TaxAmount>
      <cac:TaxCategory><cbc:ID>S</cbc:ID><cbc:Percent>19</cbc:Percent>
        <cac:TaxScheme><cbc:ID>VAT</cbc:ID></cac:TaxScheme></cac:TaxCategory></cac:TaxSubtotal></cac:TaxTotal>
  <cac:LegalMonetaryTotal>
    <cbc:TaxExclusiveAmount currencyID="EUR">300.00</cbc:TaxExclusiveAmount>
    <cbc:TaxInclusiveAmount currencyID="EUR">360.00</cbc:TaxInclusiveAmount>
    <cbc:PayableAmount currencyID="EUR">360.00</cbc:PayableAmount>
  </cac:LegalMonetaryTotal>
</Invoice>
"""
).encode()

# An XRechnung of a small business: tax category E with the reason, no tax.
XRECHNUNG_SMALL_BUSINESS = (
    XRECHNUNG.decode()
    .replace("<cbc:ID>2026-032</cbc:ID>", "<cbc:ID>2026-041</cbc:ID>")
    .replace('"EUR">57.00</cbc:TaxAmount>', '"EUR">0.00</cbc:TaxAmount>')
    .replace(
        "<cbc:ID>S</cbc:ID><cbc:Percent>19</cbc:Percent>",
        "<cbc:ID>E</cbc:ID><cbc:Percent>0</cbc:Percent>"
        "<cbc:TaxExemptionReason>Kein Ausweis von Umsatzsteuer, da Kleinunternehmer gemäß § 19 UStG"
        "</cbc:TaxExemptionReason>",
    )
    .replace("357.00", "300.00")
    .encode()
)

# (filename, bytes): the five invoices of the test, one a duplicate, one a credit note, one an XRechnung.
FIVE: list[tuple[str, bytes]] = [
    ("lieferantenrechnung.pdf", pdf(SUPPLIER_LINES)),
    ("lieferantenrechnung-kopie.pdf", pdf(DUPLICATE_LINES)),
    ("gutschrift.pdf", pdf(CREDIT_NOTE_LINES)),
    ("xrechnung-2026-032.xml", XRECHNUNG),
    ("kundenrechnung.pdf", pdf(CUSTOMER_LINES)),
]
