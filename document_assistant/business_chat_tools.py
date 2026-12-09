"""The tools the chat has in a business workspace, and what it is told about them.

The assistant of a business workspace is the same graph as everywhere
else (chat_graph.py): it searches the workspace's own documents by
meaning and may call tools. These tools add the structured data of the
business modules, so that the model never has to add up, compare dates,
or guess a status itself:

- list_business_invoices: invoices with due dates, amounts, and totals.
- sum_business_spending: what suppliers invoiced in a period, by supplier.
- list_business_deadlines: the events of the Action center.
- review_business_contracts: contracts, what changed, coverage findings.
- business_form_data: what is known for forms, and what is missing.

Every figure a tool returns is computed in code, with decimal
arithmetic, and every entry names its document, page, and passage, so an
answer can cite it. The payment status of an invoice is what the person
set in the app; lines of bank records that may show a payment are given
apart from it, as something to look at.

The tools read the database they are built for, which is the open
workspace's (document_store.resolve_database_path refuses any other
account's). Nothing of the Personal workspace is in it. Every result is
masked like the results of all other tools before the model sees it.
"""

import json
from collections.abc import Callable
from datetime import date
from decimal import Decimal
from pathlib import Path

from langchain_core.tools import BaseTool, tool

from document_assistant.business_documents import BANK, INCOMING, OUTGOING, PAYMENT_RECORD, list_business_documents
from document_assistant.business_event_detection import sync_business_events
from document_assistant.business_events import (
    ACTION_KIND_LABELS,
    BASIS_LABELS,
    PRIORITY_LABELS,
    TYPE_LABELS,
    list_events,
)
from document_assistant.business_events import STATUS_LABELS as EVENT_STATUS_LABELS
from document_assistant.business_form_facts import gather_facts
from document_assistant.business_form_specs import FORMS
from document_assistant.business_forms import STATUS_LABELS as FIELD_STATUS_LABELS
from document_assistant.business_forms import distinct, evaluate, export_blockers
from document_assistant.business_profile import load_profile
from document_assistant.business_rules import rule_version
from document_assistant.contract_reading import sync_contracts
from document_assistant.contracts import (
    CHANGE_LABELS,
    CONTRACT_TYPE_LABELS,
    COST,
    COST_LABELS,
    COVER_LABELS,
    DATE,
    DATE_LABELS,
    DEDUCTIBLE,
    DOCUMENT_KIND_LABELS,
    EXCLUSION,
    INCLUDED,
    LIMIT,
    PARTY,
    PARTY_LABELS,
    PERIOD_LABELS,
    REQUIREMENT,
    RISK_LABELS,
    TERM,
    TERM_LABELS,
    Contract,
    Stated,
    list_contracts,
)
from document_assistant.coverage_checks import NOTES, coverage_findings, describe
from document_assistant.coverage_checks import STATUS_LABELS as FINDING_STATUS_LABELS
from document_assistant.document_store import DATABASE_PATH, get_document
from document_assistant.invoice_checks import duplicates_of, open_amount, payment_evidence
from document_assistant.invoice_reading import sync_invoices
from document_assistant.invoices import (
    CREDIT_NOTE,
    KIND_LABELS,
    PAID,
    REMINDER,
    STATUS_LABELS,
    UNKNOWN_STATUS,
    Invoice,
    list_invoices,
)
from document_assistant.overlap_reviews import split_verified
from document_assistant.pdf_reader import PdfDocumentError, extract_pdf_text
from document_assistant.pii_masking import PiiMasker

# An event due within this many days is due soon, as in the Action center.
SOON_DAYS = 7
# A tool of the Personal workspace that a business workspace has another one for.
NOT_IN_BUSINESS = ("review_my_insurance",)

STATUS_NOTE = (
    "payment_status is what the user set in the app. It is not a bank payment. "
    "possible_bank_lines are lines of the workspace's bank records that name the invoice or "
    "its party and amount: something to check, not a confirmed payment."
)
SPENDING_NOTE = (
    "These are amounts suppliers invoiced, by invoice date, not payments made. Invoices carry "
    "no spending category: the totals are by supplier, so say which suppliers you counted. "
    "Credit notes are subtracted. Possible duplicates are counted once."
)
# Which document would state a fact that no source has.
_WOULD_STATE = {
    "iban": "a business bank record (Kontoauszug)",
    "tax_number": "a letter of the tax office that names the Steuernummer, or the business profile",
    "site_address": "the Gewerbeanmeldung, or the business profile",
    "activity": "the Gewerbeanmeldung, or the business profile",
    "start_date": "the Gewerbeanmeldung, or the business profile",
    "insurer": "the insurance policy (Versicherungsschein)",
    "policy_number": "the insurance policy (Versicherungsschein)",
    "policyholder": "the insurance policy (Versicherungsschein)",
    "vat_id": "the business profile",
    "email": "the business profile",
    "phone": "the business profile",
}
BUSINESS_NOTES = (
    "This is a business workspace of a German Einzelunternehmen. Only its own documents and "
    "data exist here: nothing of the user's Personal workspace is available, so never answer "
    "from it or suggest that you looked there. The tool review_my_insurance does not exist "
    "here. Besides the excerpts you have business tools; their figures are computed in code: "
    "(a) which invoices are due, overdue, or without a confirmed payment, and any total "
    "of invoices: call list_business_invoices; (b) what suppliers invoiced in a period, by "
    "supplier: call sum_business_spending (money actually paid is in the cash flow tools below); "
    "(c) deadlines, renewals, cancellation dates, and what a letter "
    "of the tax office or an authority asks for by when: call list_business_deadlines, and "
    "take what the letter asks for from the excerpts or search_saved_documents; (d) contracts, "
    "insurance, premiums, what changed between versions, coverage gaps: call "
    "review_business_contracts; (e) what business data can be reused in forms, and what is "
    "missing for a form or another action: call business_form_data. Never add, subtract, or "
    "compare amounts or dates yourself: state totals, differences, and counts only as a tool "
    "returned them. Cite for every figure and fact the document and page a tool or an excerpt "
    "names. An invoice's payment status is what the user set in the app, not a payment seen "
    "at the bank: say 'marked as paid' or 'no payment confirmed', never that money arrived or "
    "left, unless a bank record line says so, and then cite that line and say it still needs "
    "the user's confirmation. Never mark anything as paid and never say you did. Where a tool "
    "or a document does not state something, say that it is not in the documents and name the "
    "document or the entry that would be needed; do not fill the gap with an assumption. Do "
    "not draw tax or legal conclusions: do not say what tax is owed, whether a rule applies, "
    "whether a clause is valid, or whether an insurance covers a damage. Give what the "
    "documents state, name what is unsure, and say that a tax adviser, the tax office, or the "
    "insurer decides. Findings of review_business_contracts are comparisons of lines of "
    "documents: repeat their wording and the note that says what they do not mean. "
)


def _iso(day: date | None) -> str | None:
    return day.isoformat() if day else None


def _amount(value: Decimal | None) -> str | None:
    return f"{value:.2f}" if value is not None else None


def _in_range(day: date | None, start: date | None, end: date | None) -> bool:
    if start is None and end is None:
        return True
    return day is not None and (start is None or day >= start) and (end is None or day <= end)


def _day(text: str) -> date | None:
    return date.fromisoformat(text) if text.strip() else None


def _source(invoice: Invoice, name: str) -> dict | None:
    source = invoice.sources.get(name)
    return {"page": source.page, "passage": source.quote} if source else None


def _bank_records(database_path: Path) -> list[tuple[str, str, str]]:
    records = []
    for document in list_business_documents(database_path):
        if document.category not in (BANK, PAYMENT_RECORD):
            continue
        saved = get_document(document.document_id, database_path)
        try:
            records.append(
                (document.document_id, document.filename, extract_pdf_text(saved.pdf_bytes) if saved else "")
            )
        except PdfDocumentError:
            continue
    return records


def _signed(invoice: Invoice, name: str) -> Decimal | None:
    """An amount of an invoice as it counts in a sum: a credit note takes away."""
    amount = invoice.amount(name)
    if amount is None:
        return None
    return -abs(amount) if invoice.kind == CREDIT_NOTE else amount


def is_later_copy(invoice: Invoice, invoices: list[Invoice]) -> bool:
    """Whether another file of the same invoice was added before this one: that one is counted."""
    return any(
        (other.added_at, other.filename) < (invoice.added_at, invoice.filename)
        for other in duplicates_of(invoice, invoices)
    )


def invoice_overview(
    today: date,
    direction: str = "all",
    due_from: str = "",
    due_to: str = "",
    payment: str = "all",
    database_path: Path = DATABASE_PATH,
) -> dict:
    """The invoices that match, with what is due and what the person said about their payment."""
    if direction not in ("all", INCOMING, OUTGOING):
        raise ValueError("direction must be incoming, outgoing, or all.")
    if payment not in ("all", "not_confirmed_paid", "marked_paid"):
        raise ValueError("payment must be all, not_confirmed_paid, or marked_paid.")
    start, end = _day(due_from), _day(due_to)
    sync_invoices(database_path)
    invoices = list_invoices(database_path)
    records = _bank_records(database_path)
    listed = []
    total = still_open = Decimal(0)
    for invoice in invoices:
        if invoice.kind == REMINDER or direction not in ("all", invoice.direction):
            continue
        if not _in_range(invoice.day("due_date"), start, end):
            continue
        marked_paid = invoice.payment_status == PAID
        if (payment == "marked_paid" and not marked_paid) or (payment == "not_confirmed_paid" and marked_paid):
            continue
        due = invoice.day("due_date")
        copies = [other.filename for other in duplicates_of(invoice, invoices)]
        # A second file of the same invoice is listed, and counted once.
        repeated = is_later_copy(invoice, invoices)
        # What is to be paid: the amount due if the invoice states one, else its total.
        amount, unpaid = invoice.total, open_amount(invoice)
        if invoice.kind == CREDIT_NOTE and amount is not None:
            amount = -abs(amount)
        if not repeated:
            total += amount or Decimal(0)
            still_open += unpaid or Decimal(0)
        listed.append(
            {
                "document": invoice.filename,
                "kind": KIND_LABELS[invoice.kind],
                "direction": invoice.direction,
                "number": invoice.value("number"),
                "supplier": invoice.value("supplier"),
                "customer": invoice.value("customer"),
                "invoice_date": invoice.value("invoice_date") or None,
                "due_date": _iso(due),
                "due_date_source": _source(invoice, "due_date"),
                "days_until_due": (due - today).days if due else None,
                "overdue": bool(due and due < today and not marked_paid),
                "amount": _amount(amount),
                "amount_source": _source(invoice, "amount_due") or _source(invoice, "gross"),
                "currency": invoice.currency,
                "payment_status": STATUS_LABELS[invoice.payment_status],
                "payment_status_set_by_user": invoice.payment_status != UNKNOWN_STATUS,
                "open_amount": _amount(unpaid),
                "possible_bank_lines": [
                    {"document": found.filename, "page": found.page, "passage": found.quote}
                    for found in payment_evidence(invoice, records)
                ],
                "possible_duplicate_of": copies,
                "counted_in_totals": not repeated,
            }
        )
    listed.sort(key=lambda item: (item["due_date"] or "9999", item["document"]))
    return {
        "today": today.isoformat(),
        "filter": {"direction": direction, "due_from": _iso(start), "due_to": _iso(end), "payment": payment},
        "count": len(listed),
        "total_amount": _amount(total),
        "total_open_amount_of_those_with_a_status": _amount(still_open),
        "without_due_date": sum(1 for item in listed if item["due_date"] is None),
        "note": STATUS_NOTE,
        "invoices": listed,
    }


def spending_summary(
    from_date: str,
    to_date: str,
    supplier: str = "",
    database_path: Path = DATABASE_PATH,
) -> dict:
    """What suppliers invoiced between two days, added up by supplier."""
    start, end = date.fromisoformat(from_date), date.fromisoformat(to_date)
    wanted = supplier.casefold().strip()
    sync_invoices(database_path)
    invoices = list_invoices(database_path)
    by_supplier: dict[str, dict] = {}
    net = tax = gross = Decimal(0)
    counted: set[str] = set()
    undated, without_amount, duplicates = [], [], []
    for invoice in invoices:
        name = invoice.value("supplier") or "(supplier not found)"
        if invoice.direction != INCOMING or invoice.kind == REMINDER or (wanted and wanted not in name.casefold()):
            continue
        issued = invoice.day("invoice_date")
        if issued is None:
            undated.append(invoice.filename)
            continue
        if not start <= issued <= end:
            continue
        if is_later_copy(invoice, invoices):
            duplicates.append(invoice.filename)
            continue
        amount = _signed(invoice, "gross")
        if amount is None:
            without_amount.append(invoice.filename)
            continue
        counted.add(invoice.document_id)
        entry = by_supplier.setdefault(name, {"supplier": name, "net": Decimal(0), "gross": Decimal(0), "invoices": []})
        entry["net"] += _signed(invoice, "net") or Decimal(0)
        entry["gross"] += amount
        net += _signed(invoice, "net") or Decimal(0)
        tax += _signed(invoice, "vat_amount") or Decimal(0)
        gross += amount
        entry["invoices"].append(
            {
                "document": invoice.filename,
                "kind": KIND_LABELS[invoice.kind],
                "number": invoice.value("number"),
                "invoice_date": issued.isoformat(),
                "gross": _amount(amount),
                "source": _source(invoice, "gross"),
                "payment_status": STATUS_LABELS[invoice.payment_status],
            }
        )
    suppliers = [
        entry | {"net": _amount(entry["net"]), "gross": _amount(entry["gross"])}
        for entry in sorted(by_supplier.values(), key=lambda entry: -entry["gross"])
    ]
    return {
        "from": start.isoformat(),
        "to": end.isoformat(),
        "supplier_filter": supplier,
        "invoice_count": len(counted),
        "total_net": _amount(net),
        "total_vat": _amount(tax),
        "total_gross": _amount(gross),
        "currency": "EUR",
        "by_supplier": suppliers,
        "left_out_no_invoice_date": undated,
        "left_out_no_amount": without_amount,
        "left_out_possible_duplicates": duplicates,
        "note": SPENDING_NOTE,
    }


def deadline_overview(
    today: date,
    from_date: str = "",
    to_date: str = "",
    database_path: Path = DATABASE_PATH,
) -> dict:
    """The events of the Action center between two days; without days, all that are open."""
    start, end = _day(from_date), _day(to_date)
    profile = load_profile(database_path)
    sync_business_events(profile.owner_name if profile else "", today, database_path)
    listed = []
    for event in list_events(database_path):
        if not _in_range(event.due_date, start, end):
            continue
        rule = rule_version(event.rule_id, event.rule_version) if event.rule_id else None
        days = event.days_until(today)
        listed.append(
            {
                "what": TYPE_LABELS[event.event_type],
                "about": event.subject,
                "due_date": _iso(event.due_date),
                "days_from_today": days,
                "due_within_7_days": days is not None and 0 <= days <= SOON_DAYS,
                "overdue": days is not None and days < 0,
                "how_the_date_came_about": BASIS_LABELS[event.date_basis] if event.due_date else "No date found",
                "action": f"{ACTION_KIND_LABELS[event.action_kind]}: {event.action}",
                "priority": PRIORITY_LABELS[event.priority],
                "status": EVENT_STATUS_LABELS[event.status_on(today)],
                "unsure": list(event.flags),
                "legal_rule": rule.citation if rule else None,
                "document": event.filename,
                "page": event.page,
                "passage": event.passage,
            }
        )
    listed.sort(key=lambda item: (item["due_date"] or "9999", item["document"]))
    return {
        "today": today.isoformat(),
        "from": _iso(start),
        "to": _iso(end),
        "count": len(listed),
        "events": listed,
        "note": (
            "Dates are found by rules on German wording; a deadline a letter words differently may be "
            "missing here, so also read the excerpts. A date marked calculated or unsure is to be said as such."
        ),
    }


def _stated(held: Stated) -> dict:
    fact = held.fact
    labels = {PARTY: PARTY_LABELS, DATE: DATE_LABELS, TERM: TERM_LABELS, COST: COST_LABELS}
    if fact.kind in labels:
        what = labels[fact.kind][fact.name]
    elif fact.kind == REQUIREMENT:
        what = f"Insurance required: {COVER_LABELS[fact.name]}"
    elif fact.kind in (LIMIT, INCLUDED, EXCLUSION):
        what = {LIMIT: "Coverage limit", INCLUDED: "Named as insured", EXCLUSION: "Exclusion"}[fact.kind]
        what += f": {RISK_LABELS[fact.name]}"
    else:
        what = "Deductible" if fact.kind == DEDUCTIBLE else fact.name
    entry: dict = {
        "what": what,
        "value": fact.value,
        "document": held.source.filename,
        "page": fact.page,
        "passage": fact.quote,
    }
    if fact.kind == COST:
        entry["period"] = PERIOD_LABELS[fact.period]
    if fact.kind == REQUIREMENT:
        entry["risks"] = [RISK_LABELS[risk] for risk in fact.risks]
        entry["obliges"] = PARTY_LABELS.get(fact.party, "not known")
    return entry


def _contract(contract: Contract) -> dict:
    number = contract.number
    kinds = (PARTY, DATE, TERM, COST, LIMIT, INCLUDED, DEDUCTIBLE, EXCLUSION, REQUIREMENT)
    return {
        "type": CONTRACT_TYPE_LABELS[contract.contract_type],
        "with": contract.other_party,
        "number": number.fact.value if number else None,
        "insurance_kinds": [COVER_LABELS[cover] for cover in contract.covers],
        "documents": [
            {
                "document": version.filename,
                "is": DOCUMENT_KIND_LABELS[version.document_kind],
                "applies_from": _iso(version.applies_from),
            }
            for version in contract.versions
        ],
        "stated_now": [_stated(held) for kind in kinds for held in contract.of(kind)],
        "changes_between_versions": [
            {
                "change": CHANGE_LABELS[change.what],
                "what": _stated(change.new or change.old)["what"],  # type: ignore[arg-type]
                "before": _stated(change.old) if change.old else None,
                "after": _stated(change.new) if change.new else None,
                "applies_from": _iso(change.version.applies_from),
            }
            for change in contract.changes
        ],
    }


def contract_overview(database_path: Path = DATABASE_PATH) -> dict:
    """The contracts and policies, what changed between their versions, and the coverage findings."""
    sync_contracts(database_path)
    contracts = list_contracts(database_path)
    findings, verified = split_verified(coverage_findings(contracts, load_profile(database_path)), database_path)
    return {
        "note": (
            "General information, not insurance or legal advice. Only what the documents of this "
            "workspace state; a policy's general terms (AVB) are known only if they were added."
        ),
        "contracts": [_contract(contract) for contract in contracts],
        "findings": [
            {
                "result": FINDING_STATUS_LABELS[finding.status],
                "says": " ".join(describe(finding)),
                "does_not_mean": NOTES[finding.status],
                "sources": [
                    {"document": citation.filename, "page": citation.page, "passage": citation.quote}
                    for citation in finding.citations
                ],
            }
            for finding in findings
        ],
        # Possible overlaps the person compared and marked as verified on the Contracts & insurance page.
        "overlaps_verified_by_the_user": [" ".join(describe(finding)) for finding in verified],
    }


def form_data(today: date, form: str = "", database_path: Path = DATABASE_PATH) -> dict:
    """What is known about the business for its forms; for one form, the state of every field."""
    if form and form not in FORMS:
        raise ValueError(f"form must be empty or one of: {', '.join(FORMS)}.")
    facts = gather_facts(today, database_path)
    known = {
        name: [
            {
                "value": candidate.value,
                "source": candidate.source or "the app",
                "page": candidate.page,
                "passage": candidate.quote,
                "confirmed_by_the_user": candidate.confirmed,
            }
            for candidate in candidates
        ]
        for name, candidates in facts.items()
        if name != "today"
    }
    result: dict = {
        "note": (
            "Values of the business profile were entered by the user and are not officially verified. "
            "A value of a document the user has not confirmed must be confirmed before it is used. "
            "Nothing here may be completed by guessing: a missing number stays missing."
        ),
        "reusable_facts": known,
        "facts_with_different_values": sorted(name for name, found in facts.items() if len(distinct(found)) > 1),
        "forms": {key: spec.title for key, spec in FORMS.items()},
    }
    if form:
        spec = FORMS[form]
        states = evaluate(spec, facts)
        result["form"] = {
            "title": spec.title,
            "worksheet_only": spec.worksheet_only,
            "fields": [
                {
                    "field": state.spec.official or state.spec.label,
                    "state": FIELD_STATUS_LABELS[state.status],
                    "value": state.value,
                    "needed": state.spec.required,
                    "sources": sorted({candidate.source for candidate in state.candidates if candidate.source}),
                    "a_document_that_would_state_it": _WOULD_STATE.get(state.spec.fact) if not state.value else None,
                }
                for state in states
            ],
            "in_the_way_of_an_export": [
                message.format(fields=", ".join(fields)) for message, fields in export_blockers(states, reviewed=True)
            ],
        }
    return result


def build_business_tools(
    pii_masker: PiiMasker,
    today: date,
    database_path: Path = DATABASE_PATH,
) -> list[BaseTool]:
    def masked(build: Callable[[], dict]) -> str:
        return pii_masker.mask(json.dumps(build(), ensure_ascii=False, default=str))

    @tool
    def list_business_invoices(
        direction: str = "all", due_from: str = "", due_to: str = "", payment: str = "all"
    ) -> str:
        """List the invoices of this business workspace with due dates, amounts, and totals.

        Use this for "Which supplier invoices are due this month?", "Which
        customer invoices have no confirmed payment?", or what is overdue.
        Totals are computed by the tool. payment_status is what the user
        set in the app, not a bank payment.

        Args:
            direction: incoming (supplier invoices), outgoing (customer invoices), or all.
            due_from: First due date to include, YYYY-MM-DD; empty for no limit.
            due_to: Last due date to include, YYYY-MM-DD; empty for no limit.
            payment: all, not_confirmed_paid (everything not marked as paid), or marked_paid.
        """
        return masked(lambda: invoice_overview(today, direction, due_from, due_to, payment, database_path))

    @tool
    def sum_business_spending(from_date: str, to_date: str, supplier: str = "") -> str:
        """Add up what suppliers invoiced between two dates, by supplier.

        Use this for "How much did I spend on supplies?". Invoices have no
        spending category: choose the suppliers that fit from the result,
        or give part of a supplier's name.

        Args:
            from_date: First invoice date to include, YYYY-MM-DD.
            to_date: Last invoice date to include, YYYY-MM-DD.
            supplier: Part of a supplier's name; empty for all suppliers.
        """
        return masked(lambda: spending_summary(from_date, to_date, supplier, database_path))

    @tool
    def list_business_deadlines(from_date: str = "", to_date: str = "") -> str:
        """List what the business documents ask to be done by when.

        Payments, replies to the tax office and authorities, objection
        periods, insurance renewals, last days to cancel, ends of terms,
        price changes. Use this for "Which contracts renew soon?" or what
        a letter asks for by when. Each entry says whether its date is
        stated in the document or calculated, and what is unsure.

        Args:
            from_date: First due date to include, YYYY-MM-DD; empty for no limit.
            to_date: Last due date to include, YYYY-MM-DD; empty for no limit.
        """
        return masked(lambda: deadline_overview(today, from_date, to_date, database_path))

    @tool
    def review_business_contracts() -> str:
        """Give the contracts and insurance policies of this workspace.

        Parties, dates, renewal and notice terms, recurring costs, coverage
        limits, deductibles, exclusions, what changed between the versions
        of a contract (for example a premium after a change notice), and
        the findings of comparing insurance clauses with the policies. Use
        this for "What changed in my insurance premium?".
        """
        return masked(lambda: contract_overview(database_path))

    @tool
    def business_form_data(form: str = "") -> str:
        """Say what business information can be reused in forms, and what is missing.

        Use this for "What business information can be reused in forms?"
        and "Which documents are missing for ...?". With a form, returns
        the state of each of its fields (prefilled, missing, conflicting,
        awaiting confirmation) and which document would state a missing
        value.

        Args:
            form: Empty, or one of gewa1 (Gewerbe-Anmeldung), gewa2 (Gewerbe-Ummeldung), supplier
                (supplier onboarding), claim (insurance claim notification), elster (Fragebogen
                zur steuerlichen Erfassung, preparation only).
        """
        return masked(lambda: form_data(today, form, database_path))

    return [
        list_business_invoices,
        sum_business_spending,
        list_business_deadlines,
        review_business_contracts,
        business_form_data,
    ]
