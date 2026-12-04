"""Run the business test dataset through HausKompass Business and compare with the answer keys.

The fifteen documents are added to the inbox of a business workspace in a
temporary folder, with the scenario's profile, exactly as an upload is
(business_intake.py). No model is asked and nothing leaves the computer:
the classification, the invoice values, the deadlines, and the insurance
comparison are the app's code.

Each row says what the answer key expects, what the app found, and
whether they agree. A row that does not agree is a finding about the
app, not an error of the dataset: the dataset is checked against its own
scenario in business_dataset_export.py.
"""

import os
import tempfile
from datetime import date
from decimal import Decimal
from pathlib import Path
from unittest import mock

from document_assistant import business_dataset as ds
from document_assistant import business_dataset_truth as truth
from document_assistant import document_store
from document_assistant.app_log import LOG_VARIABLE
from document_assistant.business_event_detection import sync_business_events
from document_assistant.business_events import list_events
from document_assistant.business_form_facts import gather_facts
from document_assistant.business_intake import add_to_inbox
from document_assistant.business_profile import save_profile
from document_assistant.contracts import list_contracts
from document_assistant.coverage_checks import coverage_findings
from document_assistant.database import KEY_VARIABLE, generate_key
from document_assistant.invoice_checks import NO_SERVICE_DATE, field_findings, original_of, possible_duplicates
from document_assistant.invoices import Invoice, list_invoices
from document_assistant.workspaces import create_business_workspace

_USER = "business-dataset|check"
_INVOICES = {"D03": ds.PAINTS_INVOICE, "D04": ds.SUPPLIES_INVOICE, "D05": ds.EVENT_INVOICE, "D06": ds.WEDDING_INVOICE}


def _row(check: str, expected: object, found: object) -> dict:
    return {"check": check, "expected": expected, "found": found, "agrees": expected == found}


def _figures(invoice: Invoice | None) -> dict | None:
    """Number, dates, and amounts of an invoice as the app read them."""
    if invoice is None:
        return None
    net = invoice.amount("net")
    return {
        "number": invoice.value("number"),
        "invoice_date": invoice.value("invoice_date"),
        "due_date": invoice.value("due_date"),
        # A small-business invoice has one amount: no net beside it and no tax.
        "net": str(net if net is not None else invoice.amount("gross")),
        "vat": str(invoice.amount("vat_amount") or Decimal("0.00")),
        "total": str(invoice.amount("gross")),
    }


def _expected_figures(invoice: ds.Invoice) -> dict:
    return {
        "number": invoice.number,
        "invoice_date": invoice.issued.isoformat(),
        "due_date": invoice.due.isoformat(),
        "net": str(invoice.net.quantize(ds.CENT)),
        "vat": str(invoice.vat.quantize(ds.CENT)),
        "total": str(invoice.total.quantize(ds.CENT)),
    }


def _compare() -> list[dict]:
    """Add the documents to the open workspace and compare what the app holds with the answer keys."""
    profile = ds.profile()
    save_profile(profile)
    rows = []
    doc_id_of = {}
    for document in ds.DOCUMENTS:
        saved = add_to_inbox(document.filename, ds.file_bytes(document), profile).document
        doc_id_of[saved.document_id] = document.doc_id
        rows.append(
            _row(
                f"{document.doc_id} category and direction",
                [document.category, document.direction],
                [saved.category, saved.direction],
            )
        )

    invoices = list_invoices()
    by_doc = {doc_id_of[invoice.document_id]: invoice for invoice in invoices}
    for doc_id, scenario in (*_INVOICES.items(), ("D07", ds.SUPPLIES_INVOICE)):
        rows.append(_row(f"{doc_id} invoice figures", _expected_figures(scenario), _figures(by_doc.get(doc_id))))
    for doc_id in ("D03", "D05", "D06"):
        found = by_doc.get(doc_id)
        messages = (
            [finding.message for finding in field_findings(found, invoices, profile, ds.AS_OF)] if found else None
        )
        wanted = [NO_SERVICE_DATE] if doc_id == "D06" else []
        rows.append(_row(f"{doc_id} invoice findings", wanted, messages))
    groups = sorted(
        sorted(doc_id_of[invoice.document_id] for invoice in group) for group in possible_duplicates(invoices)
    )
    rows.append(_row("possible duplicates", [["D04", "D07"]], groups))
    reminder = by_doc.get("D08")
    original = original_of(reminder, invoices) if reminder else None
    rows.append(
        _row(
            "D08 reminds of, and the open amount",
            ["D03", str(ds.PAINTS_INVOICE.total + ds.REMINDER_FEE)],
            [
                doc_id_of.get(original.document_id) if original else None,
                reminder.value("amount_due") if reminder else None,
            ],
        )
    )

    sync_business_events(ds.OWNER, ds.AS_OF)
    events = {(doc_id_of.get(event.document_id), event.due_date) for event in list_events()}
    for deadline in truth.deadlines():
        if deadline["due_date"] is None:
            continue
        due = date.fromisoformat(deadline["due_date"])
        detected = any((source["doc_id"], due) in events for source in deadline["sources"])
        if deadline["replaced_by"]:
            # A day a later document replaced is not shown beside the new one.
            rows.append(
                _row(f"{deadline['deadline_id']} deadline {deadline['due_date']}: replaced, not shown", False, detected)
            )
            continue
        rows.append(
            _row(f"{deadline['deadline_id']} deadline {deadline['due_date']}: {deadline['what']}", True, detected)
        )

    by_risk: dict[str, str] = {}
    for finding in coverage_findings(list_contracts(), profile):
        for risk in finding.risks or ("sum_insured",):
            by_risk.setdefault(risk, finding.status)
    for case in truth.insurance_cases():
        if case["sources"]:
            rows.append(
                _row(f"{case['case_id']} insurance: {case['risk']}", case["expected_result"], by_risk.get(case["risk"]))
            )

    facts = gather_facts(ds.AS_OF)
    for fact, value in (
        ("tax_number", ds.TAX_NUMBER),
        ("site_street", ds.NEW_STREET),
        ("start_date", ds.day(ds.STARTED_ON)),
    ):
        values = [candidate.value for candidate in facts.get(fact, [])]
        rows.append(_row(f"form fact {fact}, first candidate", value, values[0] if values else None))
    return rows


def app_cross_check() -> list[dict]:
    """What HausKompass Business reads from the dataset, beside what the answer keys expect."""
    # A temporary database needs a key like any other; the app's own log stays out of it.
    environment = {KEY_VARIABLE: os.environ.get(KEY_VARIABLE) or generate_key(), LOG_VARIABLE: "0"}
    workspace: list[str | None] = [None]
    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder,
        mock.patch.dict(os.environ, environment),
        mock.patch.object(document_store, "USERS_DIRECTORY", Path(folder) / "users"),
        mock.patch.object(document_store, "_user_id_provider", lambda: _USER),
        mock.patch.object(document_store, "_workspace_provider", lambda: workspace[0]),
    ):
        workspace[0] = create_business_workspace(_USER, ds.BUSINESS).workspace_id
        return _compare()
