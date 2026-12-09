"""Check invoices in code: what is missing, what does not fit, what belongs together.

Every check is a comparison or a sum of decimal numbers; no model is
asked and nothing is estimated. A finding says what the app saw on the
invoice. It is not a verdict on whether the invoice is valid: that is
for a person, a tax advisor, or a validator.

The checks of a structured invoice are a part of the rules of the
standard EN 16931 and of XRechnung, named by their rule numbers. They
are not the official validation (KoSIT); an invoice that passes here can
still fail there.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from document_assistant.business_classifier import _lines
from document_assistant.business_documents import (
    BANK,
    COMMERCIAL_RENT,
    CONTRACT,
    INCOMING,
    LIABILITY_INSURANCE,
    OUTGOING,
    PAYMENT_RECORD,
    PROPERTY_INSURANCE,
    SUBSCRIPTION,
    BusinessDocument,
)
from document_assistant.business_profile import NO, YES, BusinessProfile, vat_id_check_digit_fits
from document_assistant.einvoice import XRECHNUNG, EInvoice
from document_assistant.invoices import (
    CENT,
    CREDIT_NOTE,
    DISPUTED,
    INVOICE,
    NOT_STATED,
    OPEN,
    PAID,
    PARTLY_PAID,
    REMINDER,
    SMALL_BUSINESS,
    UNKNOWN_STATUS,
    Invoice,
    money,
)

MISSING = "missing"
SUSPICIOUS = "suspicious"
RULE = "rule"
# How far a tax amount may be from rate x net on an invoice with several lines, each rounded.
ROUNDING = Decimal("0.02")

# In English; translated where they are shown.
NO_NUMBER = "No invoice number was found."
NO_DATE = "No invoice date was found."
NO_SUPPLIER = "No supplier was found."
NO_CUSTOMER = "No customer was found."
NO_SERVICE_DATE = "No service or delivery date was found."
NO_TOTAL = "No total amount was found."
NO_DUE_DATE = "No due date or payment term was found."
NO_TAX_ID = "No tax number or VAT ID of the supplier was found."
NO_ORIGINAL_NAMED = "The document does not name the invoice it is about."
ORIGINAL_NOT_HERE = "The invoice it names ({number}) is not in this workspace."
SUM_WRONG = "Net amount and tax do not add up to the total: {net} + {tax} is {sum}, but the total is {total}."
RATE_WRONG = "The tax does not fit the rate: {rate} % of {net} is {expected}, but the invoice says {tax}."
DUE_BEFORE_DATE = "The due date is before the invoice date."
DATE_IN_FUTURE = "The invoice date is in the future."
NEGATIVE_TOTAL = "The total of this invoice is negative; it may be a credit note."
VAT_ID_TYPO = "The VAT ID {vat_id} has a check digit that does not fit."
OWN_ID_MISSING = "Neither your tax number nor your VAT ID was found on this outgoing invoice."
SMALL_WITH_TAX = "The invoice refers to the small-business rule (§ 19 UStG) but shows tax of {tax}."
SMALL_NET_DIFFERS = "The invoice refers to the small-business rule (§ 19 UStG), but its net amount and total differ."
PROFILE_SMALL_BUT_TAX = (
    "Your business profile says you use the small-business rule (§ 19 UStG), "
    "but this outgoing invoice shows tax of {tax}."
)
PROFILE_SMALL_NO_NOTE = (
    "Your business profile says you use the small-business rule, but no "
    "reference to § 19 UStG was found on this outgoing invoice."
)
PROFILE_NOT_SMALL = (
    "This outgoing invoice refers to the small-business rule (§ 19 UStG), but "
    "your business profile says you do not use it."
)
NO_TAX_NO_REASON = "No tax is shown, and no reason for that was found on the invoice."
REMINDER_AFTER_PAID = "A payment reminder arrived for this invoice, although it is marked as paid."
RULE_MISSING = "{rule}: {term} is missing."
RULE_TOTAL = "{rule}: the total with VAT ({total}) is not the total without VAT plus the VAT ({net} + {tax})."
RULE_BREAKDOWN = "{rule}: the VAT total ({tax}) is not the sum of the VAT breakdown ({sum})."
RULE_RATE = "{rule}: at the rate of {rate} %, the tax on {taxable} is {expected}, but the invoice says {tax}."
RULE_PAYMENT = "{rule}: an amount is due, but neither a due date nor payment terms are given."
RULE_SELLER_ID = "{rule}: the seller has neither a VAT ID nor a tax number."
FINDING_MESSAGES = (
    NO_NUMBER,
    NO_DATE,
    NO_SUPPLIER,
    NO_CUSTOMER,
    NO_SERVICE_DATE,
    NO_TOTAL,
    NO_DUE_DATE,
    NO_TAX_ID,
    NO_ORIGINAL_NAMED,
    ORIGINAL_NOT_HERE,
    SUM_WRONG,
    RATE_WRONG,
    DUE_BEFORE_DATE,
    DATE_IN_FUTURE,
    NEGATIVE_TOTAL,
    VAT_ID_TYPO,
    OWN_ID_MISSING,
    SMALL_WITH_TAX,
    SMALL_NET_DIFFERS,
    PROFILE_SMALL_BUT_TAX,
    PROFILE_SMALL_NO_NOTE,
    PROFILE_NOT_SMALL,
    NO_TAX_NO_REASON,
    REMINDER_AFTER_PAID,
    RULE_MISSING,
    RULE_TOTAL,
    RULE_BREAKDOWN,
    RULE_RATE,
    RULE_PAYMENT,
    RULE_SELLER_ID,
)


@dataclass(frozen=True)
class Finding:
    severity: str
    # One of FINDING_MESSAGES, with the values for its placeholders.
    message: str
    params: dict[str, str] = field(default_factory=dict)
    # The field of the invoice it is about, if one.
    field: str = ""

    def text(self) -> str:
        """The finding in English."""
        return self.message.format(**self.params)


def _key(text: str) -> str:
    """A name or number as it is compared: letters and digits only, in one case."""
    return re.sub(r"[\W_]", "", text.casefold())


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def _originals(invoice: Invoice, invoices: Sequence[Invoice]) -> list[Invoice]:
    """The invoices whose number a reminder or a credit note names; of its supplier, if any are."""
    number = _key(invoice.value("related_number"))
    if not number or invoice.kind == INVOICE:
        return []
    named = [
        other
        for other in invoices
        if other.kind == INVOICE and other.document_id != invoice.document_id and _key(other.value("number")) == number
    ]
    same_supplier = [other for other in named if _key(other.value("supplier")) == _key(invoice.value("supplier"))]
    return same_supplier or named


def original_of(invoice: Invoice, invoices: Sequence[Invoice]) -> Invoice | None:
    """The invoice a reminder or a credit note is about, if it is in the workspace.

    Of several files of that invoice (possible duplicates), the one added first.
    """
    return min(_originals(invoice, invoices), key=lambda other: (other.added_at, other.filename), default=None)


def follow_ups(invoice: Invoice, invoices: Sequence[Invoice]) -> list[Invoice]:
    """The reminders and credit notes that name this invoice."""
    return [other for other in invoices if invoice in _originals(other, invoices)]


def _own_id_on(invoice: Invoice, profile: BusinessProfile) -> bool:
    ours = {_digits(profile.vat_id), _digits(profile.tax_number)} - {""}
    return bool(ours & {_digits(invoice.value("vat_id")), _digits(invoice.value("tax_number"))})


def _missing(invoice: Invoice) -> list[Finding]:
    needed = [("supplier", NO_SUPPLIER), ("customer", NO_CUSTOMER)]
    if invoice.kind != REMINDER:
        needed = [("number", NO_NUMBER), ("invoice_date", NO_DATE), *needed]
    if invoice.kind == INVOICE:
        needed += [("service_date", NO_SERVICE_DATE), ("due_date", NO_DUE_DATE)]
    findings = [Finding(MISSING, message, field=name) for name, message in needed if not invoice.value(name)]
    if invoice.total is None:
        findings.append(Finding(MISSING, NO_TOTAL, field="gross"))
    return findings


def _arithmetic(invoice: Invoice) -> list[Finding]:
    net, tax, gross = invoice.amount("net"), invoice.amount("vat_amount"), invoice.amount("gross")
    currency = invoice.currency
    findings = []
    if net is not None and tax is not None and gross is not None and net + tax != gross:
        findings.append(
            Finding(
                SUSPICIOUS,
                SUM_WRONG,
                {
                    "net": money(net, currency),
                    "tax": money(tax, currency),
                    "sum": money(net + tax, currency),
                    "total": money(gross, currency),
                },
                "gross",
            )
        )
    rate_text = invoice.value("vat_rate")
    if net is not None and tax is not None and re.fullmatch(r"\d+(\.\d+)?", rate_text):
        expected = (net * Decimal(rate_text) / 100).quantize(CENT, ROUND_HALF_UP)
        if abs(expected - tax) > ROUNDING:
            findings.append(
                Finding(
                    SUSPICIOUS,
                    RATE_WRONG,
                    {
                        "rate": rate_text,
                        "net": money(net, currency),
                        "expected": money(expected, currency),
                        "tax": money(tax, currency),
                    },
                    "vat_amount",
                )
            )
    return findings


def _vat_treatment(invoice: Invoice, profile: BusinessProfile | None) -> list[Finding]:
    """Small-business invoices and invoices with VAT are checked by different rules."""
    if invoice.kind == REMINDER:
        return []
    tax, net, gross = invoice.amount("vat_amount"), invoice.amount("net"), invoice.amount("gross")
    shown = money(tax, invoice.currency)
    small = invoice.vat_treatment == SMALL_BUSINESS
    answer = profile.small_business if profile is not None and invoice.direction == OUTGOING else ""
    findings = []
    if small and tax:
        findings.append(Finding(SUSPICIOUS, SMALL_WITH_TAX, {"tax": shown}, "vat_amount"))
    if small and net is not None and gross is not None and net != gross:
        findings.append(Finding(SUSPICIOUS, SMALL_NET_DIFFERS, field="gross"))
    if answer == YES:
        if tax and not small:
            findings.append(Finding(SUSPICIOUS, PROFILE_SMALL_BUT_TAX, {"tax": shown}, "vat_amount"))
        elif not small:
            findings.append(Finding(SUSPICIOUS, PROFILE_SMALL_NO_NOTE))
    elif answer == NO and small:
        findings.append(Finding(SUSPICIOUS, PROFILE_NOT_SMALL))
    elif invoice.vat_treatment == NOT_STATED and not tax and gross is not None:
        findings.append(Finding(SUSPICIOUS, NO_TAX_NO_REASON, field="vat_amount"))
    return findings


def field_findings(
    invoice: Invoice,
    invoices: Sequence[Invoice],
    profile: BusinessProfile | None,
    today: date | None = None,
) -> list[Finding]:
    """What is missing on an invoice and what does not fit, in the order to read it."""
    today = today or date.today()
    findings = _missing(invoice)
    if invoice.kind != INVOICE:
        if not invoice.value("related_number"):
            if invoice.kind == REMINDER:
                findings.append(Finding(MISSING, NO_ORIGINAL_NAMED, field="related_number"))
        elif original_of(invoice, invoices) is None:
            findings.append(
                Finding(MISSING, ORIGINAL_NOT_HERE, {"number": invoice.value("related_number")}, "related_number")
            )
    if invoice.kind != REMINDER:
        findings += _arithmetic(invoice)
    findings += _vat_treatment(invoice, profile)
    issued, due = invoice.day("invoice_date"), invoice.day("due_date")
    if issued and due and due < issued:
        findings.append(Finding(SUSPICIOUS, DUE_BEFORE_DATE, field="due_date"))
    if issued and issued > today:
        findings.append(Finding(SUSPICIOUS, DATE_IN_FUTURE, field="invoice_date"))
    gross = invoice.amount("gross")
    if invoice.kind == INVOICE and gross is not None and gross < 0:
        findings.append(Finding(SUSPICIOUS, NEGATIVE_TOTAL, field="gross"))
    vat_id = invoice.value("vat_id").replace(" ", "").upper()
    if re.fullmatch(r"DE\d{9}", vat_id) and not vat_id_check_digit_fits(vat_id):
        findings.append(Finding(SUSPICIOUS, VAT_ID_TYPO, {"vat_id": vat_id}, "vat_id"))
    if invoice.kind != REMINDER:
        if invoice.direction == OUTGOING and profile and (profile.vat_id or profile.tax_number):
            if not _own_id_on(invoice, profile):
                findings.append(Finding(SUSPICIOUS, OWN_ID_MISSING))
        elif invoice.direction == INCOMING and not (invoice.value("vat_id") or invoice.value("tax_number")):
            findings.append(Finding(MISSING, NO_TAX_ID, field="vat_id"))
    if invoice.payment_status == PAID and any(other.kind == REMINDER for other in follow_ups(invoice, invoices)):
        findings.append(Finding(SUSPICIOUS, REMINDER_AFTER_PAID))
    return findings


# (rule, term of the standard, whether the invoice has it). The terms are
# the standard's own English names and are shown as they are.
def _required(invoice: EInvoice) -> list[tuple[str, str, bool]]:
    rules = [
        ("BR-01", "Specification identifier (BT-24)", bool(invoice.specification)),
        ("BR-02", "Invoice number (BT-1)", bool(invoice.number)),
        ("BR-03", "Invoice issue date (BT-2)", bool(invoice.issue_date)),
        ("BR-04", "Invoice type code (BT-3)", bool(invoice.type_code)),
        ("BR-05", "Invoice currency code (BT-5)", bool(invoice.currency)),
        ("BR-06", "Seller name (BT-27)", bool(invoice.seller.name)),
        ("BR-07", "Buyer name (BT-44)", bool(invoice.buyer.name)),
        ("BR-08", "Seller postal address (BG-5)", bool(invoice.seller.address or invoice.seller.country)),
        ("BR-09", "Seller country code (BT-40)", bool(invoice.seller.country)),
        ("BR-10", "Buyer postal address (BG-8)", bool(invoice.buyer.address or invoice.buyer.country)),
        ("BR-11", "Buyer country code (BT-55)", bool(invoice.buyer.country)),
        ("BR-13", "Invoice total amount without VAT (BT-109)", invoice.net is not None),
        ("BR-14", "Invoice total amount with VAT (BT-112)", invoice.total is not None),
        ("BR-15", "Amount due for payment (BT-115)", invoice.payable is not None),
        ("BR-16", "Invoice line (BG-25)", invoice.line_count > 0),
        ("BR-CO-18", "VAT breakdown (BG-23)", bool(invoice.tax_lines)),
    ]
    if invoice.standard == XRECHNUNG:
        rules += [
            ("BR-DE-1", "Payment instructions (BG-16)", invoice.has_payment_means),
            ("BR-DE-15", "Buyer reference (BT-10)", bool(invoice.buyer_reference)),
        ]
    return rules


def einvoice_findings(invoice: EInvoice) -> list[Finding]:
    """What a structured invoice breaks of the rules this app checks; empty if none."""
    findings = [
        Finding(RULE, RULE_MISSING, {"rule": rule, "term": term})
        for rule, term, present in _required(invoice)
        if not present
    ]
    currency = invoice.currency
    tax = invoice.tax or Decimal(0)
    if invoice.net is not None and invoice.total is not None and invoice.net + tax != invoice.total:
        findings.append(
            Finding(
                RULE,
                RULE_TOTAL,
                {
                    "rule": "BR-CO-15",
                    "total": money(invoice.total, currency),
                    "net": money(invoice.net, currency),
                    "tax": money(tax, currency),
                },
            )
        )
    stated = [line.tax for line in invoice.tax_lines if line.tax is not None]
    if invoice.tax is not None and stated and sum(stated, Decimal(0)) != invoice.tax:
        findings.append(
            Finding(
                RULE,
                RULE_BREAKDOWN,
                {
                    "rule": "BR-CO-14",
                    "tax": money(invoice.tax, currency),
                    "sum": money(sum(stated, Decimal(0)), currency),
                },
            )
        )
    for line in invoice.tax_lines:
        if line.rate is None or line.taxable is None or line.tax is None:
            continue
        expected = (line.taxable * line.rate / 100).quantize(CENT, ROUND_HALF_UP)
        if expected != line.tax:
            findings.append(
                Finding(
                    RULE,
                    RULE_RATE,
                    {
                        "rule": "BR-CO-17",
                        "rate": f"{line.rate.normalize():f}",
                        "taxable": money(line.taxable, currency),
                        "expected": money(expected, currency),
                        "tax": money(line.tax, currency),
                    },
                )
            )
    if invoice.payable and invoice.payable > 0 and not (invoice.due_date or invoice.payment_terms):
        findings.append(Finding(RULE, RULE_PAYMENT, {"rule": "BR-CO-25"}))
    if invoice.standard == XRECHNUNG and not (invoice.seller.vat_id or invoice.seller.tax_number):
        findings.append(Finding(RULE, RULE_SELLER_ID, {"rule": "BR-DE-16"}))
    return findings


def possible_duplicates(invoices: Sequence[Invoice]) -> list[list[Invoice]]:
    """Groups of different files that look like the same invoice.

    The same file uploaded twice never gets here: it is found by its hash
    when it is added. Two files are a possible duplicate when they are of
    one kind and from one supplier and have the same number, or, where a
    number is missing, the same date and total. A file whose supplier was
    not read (a PDF view of an XRechnung, say) goes with the files of the
    one supplier that has its number, if their totals do not differ; when
    two suppliers have that number, it is not known which, and it goes with
    neither. Reminders are left out: they repeat an invoice on purpose.
    """
    groups: dict[tuple[str, ...], list[Invoice]] = {}
    for invoice in invoices:
        if invoice.kind == REMINDER:
            continue
        supplier, number = _key(invoice.value("supplier")), _key(invoice.value("number"))
        if number:
            key: tuple[str, ...] = (invoice.kind, supplier, number)
        elif invoice.value("invoice_date") and invoice.value("gross"):
            key = (invoice.kind, supplier, invoice.value("invoice_date"), invoice.value("gross"))
        else:
            continue
        groups.setdefault(key, []).append(invoice)
    for key in [key for key in groups if len(key) == 3 and not key[1]]:
        kind, _, number = key
        named = [other for other in groups if len(other) == 3 and other[0] == kind and other[1] and other[2] == number]
        if len(named) == 1 and all(
            _same_total(unnamed, known) for unnamed in groups[key] for known in groups[named[0]]
        ):
            groups[named[0]].extend(groups.pop(key))
    return [
        sorted(group, key=lambda invoice: (invoice.added_at, invoice.filename))
        for group in groups.values()
        if len(group) > 1
    ]


def _same_total(first: Invoice, second: Invoice) -> bool:
    """The totals do not differ: they are equal, or one of them was not read."""
    return first.total is None or second.total is None or first.total == second.total


def duplicates_of(invoice: Invoice, invoices: Sequence[Invoice]) -> list[Invoice]:
    for group in possible_duplicates(invoices):
        if invoice in group:
            return [other for other in group if other != invoice]
    return []


def open_amount(invoice: Invoice) -> Decimal | None:
    """What is still to be paid, as the person set the status; None when that is not known.

    A credit note counts against the invoices of its direction. A reminder
    restates an invoice and is not counted.
    """
    total = invoice.total
    if invoice.kind == REMINDER or total is None or invoice.payment_status == UNKNOWN_STATUS:
        return None
    if invoice.payment_status == PAID:
        return Decimal(0)
    total = abs(total)
    if invoice.payment_status == PARTLY_PAID and invoice.paid_amount:
        total -= Decimal(invoice.paid_amount)
    return -total if invoice.kind == CREDIT_NOTE else total


def amount_to_pay(invoice: Invoice, invoices: Sequence[Invoice]) -> Decimal | None:
    """What is still to be paid for an invoice: one figure for the Invoices page, the Action center, and the dashboard.

    The open amount after the payments a person recorded, or the total
    while its status is not known. While nothing is paid, a reminder of it
    that asks for more (its fees) sets the amount. Of a reminder for an
    invoice that is not here, what the reminder asks for.
    """
    if invoice.kind == REMINDER:
        return invoice.amount("amount_due") or invoice.total
    still_open = open_amount(invoice)
    if still_open is None:
        still_open = invoice.total
    if invoice.payment_status in (PAID, PARTLY_PAID) or still_open is None:
        return still_open
    asked = [
        amount
        for other in follow_ups(invoice, invoices)
        if other.kind == REMINDER and (amount := other.amount("amount_due")) is not None
    ]
    return max([still_open, *asked])


@dataclass(frozen=True)
class Totals:
    """The invoices of one direction, counted and added up."""

    count: int = 0
    # Open, partially paid, and disputed, by currency.
    open: dict[str, Decimal] = field(default_factory=dict)
    # Invoices nobody has said anything about: their totals are not "open".
    unknown_count: int = 0
    unknown: dict[str, Decimal] = field(default_factory=dict)


def totals(invoices: Sequence[Invoice], direction: str) -> Totals:
    count = unknown_count = 0
    still_open: dict[str, Decimal] = {}
    unknown: dict[str, Decimal] = {}
    for invoice in invoices:
        if invoice.direction != direction or invoice.kind == REMINDER:
            continue
        count += 1
        if invoice.payment_status == UNKNOWN_STATUS:
            unknown_count += 1
            if invoice.total is not None:
                signed = -abs(invoice.total) if invoice.kind == CREDIT_NOTE else invoice.total
                unknown[invoice.currency] = unknown.get(invoice.currency, Decimal(0)) + signed
        elif invoice.payment_status in (OPEN, PARTLY_PAID, DISPUTED):
            amount = open_amount(invoice)
            if amount is not None:
                still_open[invoice.currency] = still_open.get(invoice.currency, Decimal(0)) + amount
    return Totals(count, still_open, unknown_count, unknown)


def upcoming_due(invoices: Sequence[Invoice], today: date | None = None) -> list[tuple[Invoice, int]]:
    """(invoice, days until it is due) for invoices not marked paid, the most urgent first."""
    today = today or date.today()
    due = [
        (invoice, (day - today).days)
        for invoice in invoices
        if invoice.kind == INVOICE and invoice.payment_status != PAID and (day := invoice.day("due_date"))
    ]
    return sorted(due, key=lambda item: item[1])


@dataclass(frozen=True)
class Evidence:
    """A line of a bank record that may show the payment of an invoice."""

    document_id: str
    filename: str
    page: int
    quote: str


def payment_evidence(invoice: Invoice, bank_records: Sequence[tuple[str, str, str]]) -> list[Evidence]:
    """Lines of bank records (document ID, file name, text) that name the invoice or its party and amount.

    This is something to look at, never a proof the app acts on: the
    status changes only when the person confirms it.
    """
    number = _key(invoice.value("number"))
    party = _key(invoice.value("customer" if invoice.direction == OUTGOING else "supplier"))
    total = invoice.total
    # The digits of the amount, not as the end of a larger one.
    amount = (
        re.compile(r"(?<![\d.])" + re.escape(money(abs(total)).rsplit(" ", 1)[0]) + r"(?!\d)")
        if total is not None
        else None
    )
    found = []
    for document_id, filename, text in bank_records:
        for page, line in _lines(text):
            key = _key(line)
            names_number = len(number) >= 4 and number in key
            names_party_and_amount = bool(party) and amount is not None and party in key and bool(amount.search(line))
            if names_number or names_party_and_amount:
                found.append(Evidence(document_id, filename, page, line))
    return found


def linked_contracts(invoice: Invoice, documents: Sequence[BusinessDocument]) -> list[BusinessDocument]:
    """The contracts in the workspace whose number the invoice names."""
    named = {_key(invoice.value("contract_reference")), _key(invoice.value("order_reference"))} - {""}
    if not named:
        return []
    return [
        document
        for document in documents
        if document.category in (CONTRACT, COMMERCIAL_RENT, SUBSCRIPTION, LIABILITY_INSURANCE, PROPERTY_INSURANCE)
        and any(_key(reference.value) in named for reference in document.metadata.references)
    ]


def is_bank_record(document: BusinessDocument) -> bool:
    """A bank statement, or a payment advice, receipt, or cash report: records of payments."""
    return document.category in (BANK, PAYMENT_RECORD)
