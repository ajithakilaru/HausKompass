"""Read structured invoices: XRechnung and ZUGFeRD / Factur-X.

An e-invoice is XML in one of two syntaxes of the European standard
EN 16931: UBL (most XRechnung files) or UN/CEFACT CII (XRechnung too, and
the XML inside every ZUGFeRD / Factur-X PDF). The values are read from the
elements the standard names, so nothing is guessed and no model is asked.

This reads an invoice; it does not validate it. Whether a file meets every
rule of the standard is for a validator. What is checked is arithmetic:
net plus tax must be the total.

The XML comes from outside. A file with a document type definition is
refused before it is parsed, which leaves no entity to expand and nothing
external to fetch; that is why the standard library's parser is enough.
"""

import re
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

import pymupdf

MAX_XML_BYTES = 5_000_000
UBL = "UBL"
CII = "CII"
XRECHNUNG = "XRechnung"
ZUGFERD = "ZUGFeRD / Factur-X"
EN16931 = "EN 16931"
# UNTDID 1001 codes of a credit note; every other code is an invoice.
CREDIT_NOTE_CODES = {"381", "383", "261", "262", "296", "308", "396", "420", "458", "532"}
# The names the XML has inside a ZUGFeRD / Factur-X PDF.
EMBEDDED_NAMES = ("factur-x.xml", "zugferd-invoice.xml", "xrechnung.xml")

_CBC = "{urn:oasis:names:specification:ubl:schema:xsd:CommonBasicComponents-2}"
_CAC = "{urn:oasis:names:specification:ubl:schema:xsd:CommonAggregateComponents-2}"
_UBL_ROOTS = {
    "{urn:oasis:names:specification:ubl:schema:xsd:Invoice-2}Invoice": False,
    "{urn:oasis:names:specification:ubl:schema:xsd:CreditNote-2}CreditNote": True,
}
_RSM = "{urn:un:unece:uncefact:data:standard:CrossIndustryInvoice:100}"
_RAM = "{urn:un:unece:uncefact:data:standard:ReusableAggregateBusinessInformationEntity:100}"
_UDT = "{urn:un:unece:uncefact:data:standard:UnqualifiedDataType:100}"
_DTD = re.compile(rb"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)
_DTD_TEXT = re.compile(r"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)


class EInvoiceError(ValueError):
    """The file is not an e-invoice this app can read."""


@dataclass(frozen=True)
class Party:
    name: str = ""
    vat_id: str = ""
    tax_number: str = ""
    address: str = ""
    country: str = ""


@dataclass(frozen=True)
class TaxLine:
    """One group of the VAT breakdown: what is taxed at one rate."""

    # UNCL 5305: S standard rate, E exempt, AE reverse charge, Z zero rate, O outside the scope.
    category: str = ""
    rate: Decimal | None = None
    taxable: Decimal | None = None
    tax: Decimal | None = None
    exemption_reason: str = ""


@dataclass(frozen=True)
class EInvoice:
    syntax: str
    # XRECHNUNG, ZUGFERD, or EN16931 when the file names neither.
    standard: str
    # The specification the file says it follows, as written in it.
    specification: str
    number: str
    type_code: str
    is_credit_note: bool
    issue_date: str
    due_date: str
    currency: str
    seller: Party
    buyer: Party
    buyer_reference: str
    net: Decimal | None
    tax: Decimal | None
    total: Decimal | None
    payable: Decimal | None
    # What does not add up; empty when the amounts are consistent.
    problems: list[str] = field(default_factory=list)
    # The day or the period of the delivery or service, ISO; a period as start/end.
    service_date: str = ""
    tax_lines: list[TaxLine] = field(default_factory=list)
    payment_reference: str = ""
    payment_terms: str = ""
    # Whether the invoice says how it is to be paid at all.
    has_payment_means: bool = False
    iban: str = ""
    order_reference: str = ""
    contract_reference: str = ""
    # The invoice a credit note or a correction is about.
    preceding_invoice: str = ""
    line_count: int = 0
    prepaid: Decimal | None = None


def _text(node: ElementTree.Element | None, path: str) -> str:
    if node is None:
        return ""
    found = node.find(path)
    return " ".join((found.text or "").split()) if found is not None else ""


def _amount(text: str) -> Decimal | None:
    if not text:
        return None
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def _iso_date(text: str) -> str:
    """ISO form of a date written as 2026-11-30 or 20261130; empty if neither."""
    digits = text.strip()
    if re.fullmatch(r"\d{8}", digits):
        digits = f"{digits[:4]}-{digits[4:6]}-{digits[6:]}"
    return digits[:10] if re.fullmatch(r"\d{4}-\d{2}-\d{2}.*", digits) else ""


def _standard(specification: str) -> str:
    lowered = specification.lower()
    if "xrechnung" in lowered:
        return XRECHNUNG
    if "factur-x" in lowered or "zugferd" in lowered:
        return ZUGFERD
    return EN16931


def _ubl_party(node: ElementTree.Element | None) -> Party:
    if node is None:
        return Party()
    vat_id = tax_number = ""
    for scheme in node.findall(f"{_CAC}PartyTaxScheme"):
        company_id = _text(scheme, f"{_CBC}CompanyID")
        if _text(scheme, f"{_CAC}TaxScheme/{_CBC}ID").upper() == "VAT":
            vat_id = company_id
        else:
            tax_number = company_id
    address = node.find(f"{_CAC}PostalAddress")
    parts = [
        _text(address, f"{_CBC}StreetName"),
        " ".join(part for part in (_text(address, f"{_CBC}PostalZone"), _text(address, f"{_CBC}CityName")) if part),
    ]
    return Party(
        name=_text(node, f"{_CAC}PartyLegalEntity/{_CBC}RegistrationName")
        or _text(node, f"{_CAC}PartyName/{_CBC}Name"),
        vat_id=vat_id,
        tax_number=tax_number,
        address=", ".join(part for part in parts if part),
        country=_text(address, f"{_CAC}Country/{_CBC}IdentificationCode"),
    )


def _period(start: str, end: str) -> str:
    start, end = _iso_date(start), _iso_date(end)
    return f"{start}/{end}" if start and end and start != end else start or end


def _ubl_tax_lines(root: ElementTree.Element) -> list[TaxLine]:
    return [
        TaxLine(
            category=_text(subtotal, f"{_CAC}TaxCategory/{_CBC}ID"),
            rate=_amount(_text(subtotal, f"{_CAC}TaxCategory/{_CBC}Percent")),
            taxable=_amount(_text(subtotal, f"{_CBC}TaxableAmount")),
            tax=_amount(_text(subtotal, f"{_CBC}TaxAmount")),
            exemption_reason=_text(subtotal, f"{_CAC}TaxCategory/{_CBC}TaxExemptionReason"),
        )
        for subtotal in root.findall(f"{_CAC}TaxTotal/{_CAC}TaxSubtotal")
    ]


def _read_ubl(root: ElementTree.Element, credit_note: bool) -> EInvoice:
    specification = _text(root, f"{_CBC}CustomizationID")
    type_code = _text(root, f"{_CBC}InvoiceTypeCode") or _text(root, f"{_CBC}CreditNoteTypeCode")
    totals = root.find(f"{_CAC}LegalMonetaryTotal")
    return EInvoice(
        syntax=UBL,
        standard=_standard(specification),
        specification=specification,
        number=_text(root, f"{_CBC}ID"),
        type_code=type_code,
        is_credit_note=credit_note or type_code in CREDIT_NOTE_CODES,
        issue_date=_iso_date(_text(root, f"{_CBC}IssueDate")),
        due_date=_iso_date(
            _text(root, f"{_CBC}DueDate") or _text(root, f"{_CAC}PaymentMeans/{_CBC}PaymentDueDate")
        ),
        currency=_text(root, f"{_CBC}DocumentCurrencyCode"),
        seller=_ubl_party(root.find(f"{_CAC}AccountingSupplierParty/{_CAC}Party")),
        buyer=_ubl_party(root.find(f"{_CAC}AccountingCustomerParty/{_CAC}Party")),
        buyer_reference=_text(root, f"{_CBC}BuyerReference"),
        net=_amount(_text(totals, f"{_CBC}TaxExclusiveAmount")),
        tax=_amount(_text(root, f"{_CAC}TaxTotal/{_CBC}TaxAmount")),
        total=_amount(_text(totals, f"{_CBC}TaxInclusiveAmount")),
        payable=_amount(_text(totals, f"{_CBC}PayableAmount")),
        service_date=_iso_date(_text(root, f"{_CAC}Delivery/{_CBC}ActualDeliveryDate"))
        or _period(
            _text(root, f"{_CAC}InvoicePeriod/{_CBC}StartDate"), _text(root, f"{_CAC}InvoicePeriod/{_CBC}EndDate")
        ),
        tax_lines=_ubl_tax_lines(root),
        payment_reference=_text(root, f"{_CAC}PaymentMeans/{_CBC}PaymentID"),
        payment_terms=_text(root, f"{_CAC}PaymentTerms/{_CBC}Note"),
        has_payment_means=root.find(f"{_CAC}PaymentMeans") is not None,
        iban=_text(root, f"{_CAC}PaymentMeans/{_CAC}PayeeFinancialAccount/{_CBC}ID"),
        order_reference=_text(root, f"{_CAC}OrderReference/{_CBC}ID"),
        contract_reference=_text(root, f"{_CAC}ContractDocumentReference/{_CBC}ID"),
        preceding_invoice=_text(root, f"{_CAC}BillingReference/{_CAC}InvoiceDocumentReference/{_CBC}ID"),
        line_count=len(root.findall(f"{_CAC}InvoiceLine")) + len(root.findall(f"{_CAC}CreditNoteLine")),
        prepaid=_amount(_text(totals, f"{_CBC}PrepaidAmount")),
    )


def _cii_party(node: ElementTree.Element | None) -> Party:
    if node is None:
        return Party()
    vat_id = tax_number = ""
    for registration in node.findall(f"{_RAM}SpecifiedTaxRegistration/{_RAM}ID"):
        value = " ".join((registration.text or "").split())
        if registration.get("schemeID") == "VA":
            vat_id = value
        else:
            tax_number = value
    address = node.find(f"{_RAM}PostalTradeAddress")
    parts = [
        _text(address, f"{_RAM}LineOne"),
        " ".join(part for part in (_text(address, f"{_RAM}PostcodeCode"), _text(address, f"{_RAM}CityName")) if part),
    ]
    return Party(
        name=_text(node, f"{_RAM}Name"),
        vat_id=vat_id,
        tax_number=tax_number,
        address=", ".join(part for part in parts if part),
        country=_text(address, f"{_RAM}CountryID"),
    )


def _cii_tax_lines(settlement: ElementTree.Element | None) -> list[TaxLine]:
    if settlement is None:
        return []
    return [
        TaxLine(
            category=_text(tax, f"{_RAM}CategoryCode"),
            rate=_amount(_text(tax, f"{_RAM}RateApplicablePercent")),
            taxable=_amount(_text(tax, f"{_RAM}BasisAmount")),
            tax=_amount(_text(tax, f"{_RAM}CalculatedAmount")),
            exemption_reason=_text(tax, f"{_RAM}ExemptionReason"),
        )
        for tax in settlement.findall(f"{_RAM}ApplicableTradeTax")
    ]


def _read_cii(root: ElementTree.Element) -> EInvoice:
    specification = _text(
        root, f"{_RSM}ExchangedDocumentContext/{_RAM}GuidelineSpecifiedDocumentContextParameter/{_RAM}ID"
    )
    document = root.find(f"{_RSM}ExchangedDocument")
    transaction = root.find(f"{_RSM}SupplyChainTradeTransaction")
    agreement = transaction.find(f"{_RAM}ApplicableHeaderTradeAgreement") if transaction is not None else None
    settlement = transaction.find(f"{_RAM}ApplicableHeaderTradeSettlement") if transaction is not None else None
    totals = (
        settlement.find(f"{_RAM}SpecifiedTradeSettlementHeaderMonetarySummation")
        if settlement is not None
        else None
    )
    type_code = _text(document, f"{_RAM}TypeCode")
    delivery = transaction.find(f"{_RAM}ApplicableHeaderTradeDelivery") if transaction is not None else None
    means = settlement.find(f"{_RAM}SpecifiedTradeSettlementPaymentMeans") if settlement is not None else None
    period = settlement.find(f"{_RAM}BillingSpecifiedPeriod") if settlement is not None else None
    lines = transaction.findall(f"{_RAM}IncludedSupplyChainTradeLineItem") if transaction is not None else []
    return EInvoice(
        syntax=CII,
        standard=_standard(specification),
        specification=specification,
        number=_text(document, f"{_RAM}ID"),
        type_code=type_code,
        is_credit_note=type_code in CREDIT_NOTE_CODES,
        issue_date=_iso_date(_text(document, f"{_RAM}IssueDateTime/{_UDT}DateTimeString")),
        due_date=_iso_date(
            _text(settlement, f"{_RAM}SpecifiedTradePaymentTerms/{_RAM}DueDateDateTime/{_UDT}DateTimeString")
        ),
        currency=_text(settlement, f"{_RAM}InvoiceCurrencyCode"),
        seller=_cii_party(agreement.find(f"{_RAM}SellerTradeParty") if agreement is not None else None),
        buyer=_cii_party(agreement.find(f"{_RAM}BuyerTradeParty") if agreement is not None else None),
        buyer_reference=_text(agreement, f"{_RAM}BuyerReference"),
        net=_amount(_text(totals, f"{_RAM}TaxBasisTotalAmount")),
        tax=_amount(_text(totals, f"{_RAM}TaxTotalAmount")),
        total=_amount(_text(totals, f"{_RAM}GrandTotalAmount")),
        payable=_amount(_text(totals, f"{_RAM}DuePayableAmount")),
        service_date=_iso_date(
            _text(delivery, f"{_RAM}ActualDeliverySupplyChainEvent/{_RAM}OccurrenceDateTime/{_UDT}DateTimeString")
        )
        or _period(
            _text(period, f"{_RAM}StartDateTime/{_UDT}DateTimeString"),
            _text(period, f"{_RAM}EndDateTime/{_UDT}DateTimeString"),
        ),
        tax_lines=_cii_tax_lines(settlement),
        payment_reference=_text(settlement, f"{_RAM}PaymentReference"),
        payment_terms=_text(settlement, f"{_RAM}SpecifiedTradePaymentTerms/{_RAM}Description"),
        has_payment_means=means is not None,
        iban=_text(means, f"{_RAM}PayeePartyCreditorFinancialAccount/{_RAM}IBANID"),
        order_reference=_text(agreement, f"{_RAM}BuyerOrderReferencedDocument/{_RAM}IssuerAssignedID"),
        contract_reference=_text(agreement, f"{_RAM}ContractReferencedDocument/{_RAM}IssuerAssignedID"),
        preceding_invoice=_text(settlement, f"{_RAM}InvoiceReferencedDocument/{_RAM}IssuerAssignedID"),
        line_count=len(lines),
        prepaid=_amount(_text(totals, f"{_RAM}TotalPrepaidAmount")),
    )


def _problems(invoice: EInvoice) -> list[str]:
    problems = []
    if not invoice.number:
        problems.append("The invoice has no number.")
    if not invoice.issue_date:
        problems.append("The invoice has no readable issue date.")
    if not invoice.seller.name or not invoice.buyer.name:
        problems.append("The seller or the buyer has no name.")
    if invoice.total is None:
        problems.append("The invoice states no total.")
    elif (
        invoice.net is not None
        and invoice.tax is not None
        and invoice.net + invoice.tax != invoice.total
    ):
        problems.append("Net and tax do not add up to the total.")
    return problems


def _has_dtd(xml_bytes: bytes) -> bool:
    """Whether the XML declares a document type or an entity, in any encoding the parser reads.

    UTF-8 and the single-byte encodings show "<!DOCTYPE" in the bytes; in UTF-16
    and UTF-32 every character has zero bytes between, so the text is read in
    each of them too. Nothing with a DTD reaches the parser.
    """
    if _DTD.search(xml_bytes):
        return True
    return any(
        _DTD_TEXT.search(xml_bytes.decode(codec, errors="ignore"))
        for codec in ("utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be")
    )


def parse_einvoice(xml_bytes: bytes) -> EInvoice:
    """Read an XRechnung or the XML of a ZUGFeRD invoice.

    Raises EInvoiceError for anything else, including XML that is not an
    invoice and XML with a document type definition.
    """
    if len(xml_bytes) > MAX_XML_BYTES:
        raise EInvoiceError("The XML file is too large for an invoice.")
    if _has_dtd(xml_bytes):
        raise EInvoiceError("XML with a document type definition is not accepted.")
    try:
        root = ElementTree.fromstring(xml_bytes)
    except ElementTree.ParseError as error:
        raise EInvoiceError(f"The file is not well-formed XML: {error}") from error
    if root.tag in _UBL_ROOTS:
        invoice = _read_ubl(root, _UBL_ROOTS[root.tag])
    elif root.tag == f"{_RSM}CrossIndustryInvoice":
        invoice = _read_cii(root)
    else:
        raise EInvoiceError("The XML is not an invoice in the UBL or CII syntax (XRechnung, ZUGFeRD).")
    invoice.problems.extend(_problems(invoice))
    return invoice


def embedded_invoice_xml(pdf_bytes: bytes) -> bytes | None:
    """The invoice XML inside a ZUGFeRD / Factur-X PDF; None for any other PDF."""
    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
            if document.needs_pass:
                return None
            for name in document.embfile_names():
                if name.lower() in EMBEDDED_NAMES:
                    return document.embfile_get(name)
    except (pymupdf.FileDataError, RuntimeError, ValueError):
        return None
    return None


def invoice_lines(invoice: EInvoice) -> list[tuple[str, str]]:
    """The values of an invoice as (label, value), for a page a person can read."""

    def party(who: Party) -> str:
        return ", ".join(part for part in (who.name, who.address) if part)

    def money(amount: Decimal | None) -> str:
        return f"{amount} {invoice.currency}".strip() if amount is not None else ""

    rates = [f"{line.rate.normalize():f} %" for line in invoice.tax_lines if line.rate is not None]
    reasons = [line.exemption_reason for line in invoice.tax_lines if line.exemption_reason]
    lines = [
        ("Document", "Credit note" if invoice.is_credit_note else "Invoice"),
        ("Format", f"{invoice.standard} ({invoice.syntax})"),
        ("Invoice number", invoice.number),
        ("Invoice date", invoice.issue_date),
        ("Service date", invoice.service_date),
        ("Due date", invoice.due_date),
        ("Original invoice number", invoice.preceding_invoice),
        ("Seller", party(invoice.seller)),
        ("Seller VAT ID", invoice.seller.vat_id),
        ("Seller tax number", invoice.seller.tax_number),
        ("Buyer", party(invoice.buyer)),
        ("Buyer VAT ID", invoice.buyer.vat_id),
        ("Buyer reference", invoice.buyer_reference),
        ("Order number", invoice.order_reference),
        ("Contract number", invoice.contract_reference),
        ("Net amount", money(invoice.net)),
        ("VAT rate", ", ".join(dict.fromkeys(rates))),
        ("Tax exemption reason", "; ".join(dict.fromkeys(reasons))),
        ("Tax amount", money(invoice.tax)),
        ("Total amount", money(invoice.total)),
        ("Amount due", money(invoice.payable)),
        ("Payment reference", invoice.payment_reference),
        ("Payment terms", invoice.payment_terms),
        ("IBAN", invoice.iban),
    ]
    return [(label, value) for label, value in lines if value]
