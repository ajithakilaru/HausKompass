"""One invoice: its values with their sources, the findings, the payment status, corrections.

Everything shown is read from the workspace's own database and checked in
code. The page changes two things, both only on a click of the person:
the payment status and corrected values. Each change is noted in the
history shown at the bottom.
"""

from datetime import date
from functools import partial
from pathlib import Path

import streamlit as st

from document_assistant import database
from document_assistant.app_log import log_error
from document_assistant.business_documents import (
    DIRECTION_LABELS,
    SourcedValue,
    list_business_documents,
)
from document_assistant.business_inbox_ui import _invoice_xml, _uploaded_file
from document_assistant.business_intake import XML
from document_assistant.business_profile import BusinessProfile
from document_assistant.document_store import DATABASE_PATH, get_document, resolve_database_path
from document_assistant.i18n import t
from document_assistant.invoice_checks import (
    SUSPICIOUS,
    Evidence,
    Finding,
    duplicates_of,
    einvoice_findings,
    field_findings,
    follow_ups,
    is_bank_record,
    linked_contracts,
    original_of,
    payment_evidence,
)
from document_assistant.invoice_payments import SETTLEMENT_LABELS
from document_assistant.invoice_payments_ui import NOTICES_KEY, render_invoice_payments
from document_assistant.invoice_reading import CALCULATED, saved_einvoice
from document_assistant.invoices import (
    AMOUNT,
    CHANGED_MEANWHILE,
    DATE,
    DIRECTION,
    FIELD_BY_NAME,
    FIELDS,
    KIND,
    KIND_LABELS,
    OTHER_LABELS,
    PAID,
    PAID_AMOUNT,
    PARTLY_PAID,
    PAYMENT_STATUS,
    PERIOD,
    RATE,
    REMINDER,
    STATUS_LABELS,
    TREATMENT_LABELS,
    VAT_TREATMENT,
    Invoice,
    InvoiceError,
    correct_invoice,
    invoice_history,
    invoice_version,
    money,
    parse_amount,
    set_payment_status,
)
from document_assistant.pdf_reader import PdfDocumentError, extract_pdf_text
from document_assistant.source_preview import render_document_preview, source_link

# Session state: the invoice that is open, and what the last click did.
SELECTED_KEY = "invoice_open"
NO_EVIDENCE = -1
_CHOICES: dict[str, dict[str, str]] = {
    KIND: KIND_LABELS,
    DIRECTION: DIRECTION_LABELS,
    VAT_TREATMENT: TREATMENT_LABELS,
    PAYMENT_STATUS: STATUS_LABELS,
}


def invoice_title(invoice: Invoice) -> str:
    """What an invoice is called in lists: its kind and its number, or its file."""
    return f"{t(KIND_LABELS[invoice.kind])} {invoice.value('number') or invoice.filename}"


def _day(text: str) -> str:
    try:
        return f"{date.fromisoformat(text):%d.%m.%Y}"
    except ValueError:
        return text


def shown_value(name: str, value: str, currency: str = "") -> str:
    """A stored value as a person reads and types it."""
    if not value:
        return ""
    kind = FIELD_BY_NAME[name].kind if name in FIELD_BY_NAME else AMOUNT if name == PAID_AMOUNT else ""
    if name in _CHOICES:
        return t(_CHOICES[name].get(value, value))
    if kind == AMOUNT:
        whole = money(parse_amount(value), currency or "EUR")
        return whole if currency else whole.rsplit(" ", 1)[0]
    if kind in (DATE, PERIOD):
        return " – ".join(_day(part) for part in value.split("/"))
    if kind == RATE:
        return f"{value.replace('.', ',')} %" if currency else value.replace(".", ",")
    return value


def _open(document_id: str | None) -> None:
    if document_id is None:
        st.session_state.pop(SELECTED_KEY, None)
    else:
        st.session_state[SELECTED_KEY] = document_id


def _show_source(document_id: str, page: int | None, quote: str, key: str) -> None:
    render_document_preview(document_id, page, quote, key=key, highlights=[quote])


def _render_findings(findings: list[Finding]) -> None:
    st.subheader(t("Findings"), anchor=False)
    if not findings:
        st.success(t("The checks of this app found nothing missing or suspicious."), icon=":material/check:")
    for finding in findings:
        text = t(finding.message, **finding.params)
        if finding.severity == SUSPICIOUS:
            st.warning(text, icon=":material/warning:")
        else:
            st.info(text, icon=":material/help:")
    st.caption(
        t(
            "Findings say what the app saw on the document. They do not "
            "decide whether an invoice is valid, and they are not tax advice."
        )
    )


def _render_source(invoice: Invoice, name: str, source: SourcedValue | None) -> None:
    if name in invoice.corrected:
        st.caption(t("Corrected by you"))
    elif source and source.page and source.quote:
        key = f"invoice_source_{invoice.document_id}_{name}"
        source_link(
            t("Calculated from page {page}", page=source.page)
            if source.label == CALCULATED
            else t("Source: page {page}", page=source.page),
            key,
            partial(_show_source, invoice.document_id, source.page, source.quote, f"{key}_preview"),
        )


def _render_values(invoice: Invoice) -> None:
    st.subheader(t("Values"), anchor=False)
    missing = []
    for invoice_field in FIELDS:
        value = invoice.value(invoice_field.name)
        if not value:
            missing.append(t(invoice_field.label))
            continue
        text, source = st.columns([3, 2])
        text.markdown(f"{t(invoice_field.label)}: **{shown_value(invoice_field.name, value, invoice.currency)}**")
        with source:
            _render_source(invoice, invoice_field.name, invoice.sources.get(invoice_field.name))
    if missing:
        st.caption(t("Not found in the document: {fields}", fields=", ".join(missing)))


def _render_links(invoice: Invoice, invoices: list[Invoice]) -> None:
    """What belongs to this invoice: the invoice it is about, what names it, copies, contracts."""
    related = [(t("About: {document}"), [found] if (found := original_of(invoice, invoices)) else [])]
    related.append((t("Names this invoice: {document}"), follow_ups(invoice, invoices)))
    related.append((t("Possible duplicate: {document}"), duplicates_of(invoice, invoices)))
    for number, (label, others) in enumerate(related):
        for other in others:
            text, button = st.columns([5, 1], vertical_alignment="center")
            text.markdown(label.format(document=f"{invoice_title(other)} ({other.filename})"))
            button.button(
                t("Open"),
                key=f"invoice_link_{number}_{other.document_id}",
                on_click=_open,
                args=(other.document_id,),
            )
    try:
        contracts = linked_contracts(invoice, list_business_documents())
    except database.Error:
        contracts = []
    for contract in contracts:
        st.markdown(t("Contract in this workspace with the number it names: {document}", document=contract.filename))


def _render_rules(invoice: Invoice) -> None:
    einvoice = saved_einvoice(invoice.document_id) if invoice.has_invoice_xml else None
    if einvoice is None:
        return
    st.subheader(t("Checks of the structured invoice"), anchor=False)
    findings = einvoice_findings(einvoice)
    if not findings:
        st.success(t("None of the rules this app checks is broken."), icon=":material/check:")
    for finding in findings:
        st.warning(t(finding.message, **finding.params), icon=":material/rule:")
    st.caption(
        t(
            "The app checks a part of the rules of EN 16931 and XRechnung, "
            "named by their numbers. This is not the official validation: an "
            "invoice that passes here can still fail there."
        )
    )


def _bank_evidence(invoice: Invoice) -> list[Evidence]:
    """Lines of the workspace's bank records that may show the payment."""
    records = []
    try:
        for document in list_business_documents():
            if is_bank_record(document) and (saved := get_document(document.document_id)):
                records.append((document.document_id, document.filename, extract_pdf_text(saved.pdf_bytes)))
    except (database.Error, PdfDocumentError) as error:
        log_error("payment evidence", error)
    return payment_evidence(invoice, records)


def _problem_texts(error: InvoiceError) -> list[tuple[str, str]]:
    labels = {**{name: invoice_field.label for name, invoice_field in FIELD_BY_NAME.items()}, **OTHER_LABELS}
    return [
        ("error", f"{t(labels[name])}: {t(problem)}" if name in labels else t(problem))
        for name, problem in error.problems.items()
    ]


def _save_status(document_id: str, evidence: list[Evidence]) -> None:
    state = st.session_state
    status = state[f"invoice_status_{document_id}"]
    note = state.get(f"invoice_status_note_{document_id}", "").strip()
    chosen = state.get(f"invoice_evidence_{document_id}", NO_EVIDENCE)
    if chosen != NO_EVIDENCE and chosen < len(evidence):
        found = evidence[chosen]
        note = " · ".join(part for part in (note, f"{found.filename}: {found.quote}") if part)
    try:
        set_payment_status(
            document_id,
            status,
            confirmed_by_user=bool(state.get(f"invoice_paid_confirmed_{document_id}")),
            paid_amount=state.get(f"invoice_paid_amount_{document_id}", ""),
            note=note,
        )
    except InvoiceError as error:
        state[NOTICES_KEY] = _problem_texts(error)
        return
    except database.Error as error:
        log_error("payment status", error)
        state[NOTICES_KEY] = [("error", str(error))]
        return
    state[NOTICES_KEY] = [("success", t("Payment status saved."))]
    state.pop(f"invoice_paid_confirmed_{document_id}", None)


def _render_payment(invoice: Invoice) -> None:
    st.subheader(t("Payment status"), anchor=False)
    identifier = invoice.document_id
    st.caption(
        t(
            "The app never decides that an invoice was paid. You set the "
            "status; “paid” needs your confirmation, and the change is "
            "noted in the history."
        )
    )
    status = st.selectbox(
        t("Payment status"),
        list(STATUS_LABELS),
        index=list(STATUS_LABELS).index(invoice.payment_status),
        format_func=lambda value: t(STATUS_LABELS[value]),
        key=f"invoice_status_{identifier}",
    )
    evidence = _bank_evidence(invoice)
    if status == PARTLY_PAID:
        st.text_input(
            t("Part paid"),
            value=shown_value(PAID_AMOUNT, invoice.paid_amount),
            key=f"invoice_paid_amount_{identifier}",
            placeholder="100,00",
        )
    if evidence:
        st.markdown(t("Lines of your bank records that may show the payment:"))
        for number, found in enumerate(evidence):
            text, source = st.columns([3, 2])
            text.caption(f"{found.filename}: {found.quote}")
            key = f"invoice_evidence_source_{identifier}_{number}"
            with source:
                source_link(
                    t("Source: page {page}", page=found.page),
                    key,
                    partial(_show_source, found.document_id, found.page, found.quote, f"{key}_preview"),
                )
        st.caption(t("Check them yourself: a line like these changes nothing until you save the status."))
        st.selectbox(
            t("Evidence to note with the status"),
            [NO_EVIDENCE, *range(len(evidence))],
            format_func=lambda number: t("None") if number == NO_EVIDENCE else evidence[number].quote,
            key=f"invoice_evidence_{identifier}",
        )
    if status in (PAID, PARTLY_PAID):
        st.checkbox(
            t("I confirm that this was paid as I state here."),
            key=f"invoice_paid_confirmed_{identifier}",
        )
    st.text_input(t("Note (optional)"), key=f"invoice_status_note_{identifier}", max_chars=200)
    st.button(
        t("Save payment status"),
        key=f"invoice_save_status_{identifier}",
        on_click=_save_status,
        args=(identifier, evidence),
        type="primary",
    )


def _choose(name: str, current: str, identifier: str) -> str:
    options = _CHOICES[name]
    chosen = st.selectbox(
        t(OTHER_LABELS[name]),
        list(options),
        index=list(options).index(current),
        format_func=lambda value: t(options[value]),
        key=f"invoice_set_{name}_{identifier}",
    )
    return chosen or current


def _render_correction(invoice: Invoice) -> None:
    identifier = invoice.document_id
    choices = {KIND: invoice.kind, DIRECTION: invoice.direction, VAT_TREATMENT: invoice.vat_treatment}
    # The version of the invoice the entries of the form were made for. If it
    # was changed elsewhere since, the entries start again from the latest
    # values, so an entry left untouched cannot undo the other change.
    seen_key = f"invoice_seen_{identifier}"
    version = invoice_version(invoice)
    seen = st.session_state.setdefault(seen_key, version)
    stale = seen != version
    if stale:
        for name in (*choices, *(invoice_field.name for invoice_field in FIELDS), "note"):
            st.session_state.pop(f"invoice_set_{name}_{identifier}", None)
        st.session_state[seen_key] = version
    with st.expander(t("Correct values"), icon=":material/edit:"):
        st.caption(
            t(
                "What you enter replaces what was read. The value before and "
                "after is kept in the history; the document itself is never changed."
            )
        )
        with st.form(f"invoice_correct_{identifier}", border=False):
            chosen = {name: _choose(name, current, identifier) for name, current in choices.items()}
            before = {
                invoice_field.name: shown_value(invoice_field.name, invoice.value(invoice_field.name))
                for invoice_field in FIELDS
            }
            entered = {
                invoice_field.name: st.text_input(
                    t(invoice_field.label),
                    value=before[invoice_field.name],
                    key=f"invoice_set_{invoice_field.name}_{identifier}",
                )
                for invoice_field in FIELDS
            }
            note = st.text_input(t("Why (optional)"), key=f"invoice_set_note_{identifier}", max_chars=200)
            if not st.form_submit_button(t("Save corrections"), icon=":material/save:"):
                return
        if stale:
            st.warning(t(CHANGED_MEANWHILE))
            return
        # Only what was changed is sent: an untouched entry or choice stays as it is saved.
        entries = {name: value for name, value in entered.items() if value.strip() != before[name]}
        changed_choices = {name: value for name, value in chosen.items() if value != choices[name]}
        try:
            changed = correct_invoice(identifier, {**changed_choices, **entries}, note.strip(), expected_version=seen)
        except InvoiceError as error:
            for _, text in _problem_texts(error):
                st.error(text)
            return
        except database.Error as error:
            log_error("correct invoice", error)
            st.error(str(error))
            return
        # The form now shows what was saved here.
        st.session_state.pop(seen_key, None)
        st.session_state[NOTICES_KEY] = [
            ("success", t("Saved {count} correction(s).", count=len(changed)))
            if changed
            else ("info", t("Nothing was changed."))
        ]
        st.rerun()


def _render_history(invoice: Invoice) -> None:
    with st.expander(t("History of changes"), icon=":material/history:"):
        try:
            changes = invoice_history(invoice.document_id)
        except database.Error as error:
            st.error(t("Could not read your data: {error}", error=error))
            return
        if not changes:
            st.caption(t("Nothing was changed since this was read from the document."))
        labels = {
            **{name: invoice_field.label for name, invoice_field in FIELD_BY_NAME.items()},
            **OTHER_LABELS,
            **SETTLEMENT_LABELS,
        }
        for change in changes:
            old = shown_value(change.field, change.old_value) or "—"
            new = shown_value(change.field, change.new_value) or "—"
            when = change.changed_at[:16].replace("T", " ")
            line = f"{when} UTC · {t(labels.get(change.field, change.field))}: {old} → **{new}**"
            st.markdown(line + (f" · {change.note}" if change.note else ""))


def _render_downloads(invoice: Invoice, database_path: Path) -> None:
    original, structured = st.columns(2)
    original.download_button(
        t("Download the uploaded file"),
        data=partial(_uploaded_file, invoice.document_id, invoice.media_type, database_path),
        file_name=invoice.filename,
        mime=invoice.media_type,
        key=f"invoice_original_{invoice.document_id}",
        on_click="ignore",
        icon=":material/download:",
    )
    if invoice.has_invoice_xml and invoice.media_type != XML:
        structured.download_button(
            t("Download the invoice XML"),
            data=partial(_invoice_xml, invoice.document_id, database_path),
            file_name=Path(invoice.filename).stem + ".xml",
            mime=XML,
            key=f"invoice_xml_{invoice.document_id}",
            on_click="ignore",
            icon=":material/data_object:",
        )


def render_invoice_detail(
    invoice: Invoice,
    invoices: list[Invoice],
    profile: BusinessProfile | None,
    today: date | None = None,
) -> None:
    st.button(t("Back to all invoices"), on_click=_open, args=(None,), icon=":material/arrow_back:")
    st.header(invoice_title(invoice), anchor=False)
    parts = [t(DIRECTION_LABELS[invoice.direction]), t(TREATMENT_LABELS[invoice.vat_treatment])]
    if invoice.kind != REMINDER:
        parts.insert(1, t(STATUS_LABELS[invoice.payment_status]))
    st.markdown(" · ".join([*parts, invoice.filename, *([invoice.invoice_format] if invoice.invoice_format else [])]))
    for kind, text in st.session_state.pop(NOTICES_KEY, []):
        getattr(st, kind)(text)
    _render_findings(field_findings(invoice, invoices, profile, today))
    _render_values(invoice)
    _render_links(invoice, invoices)
    _render_rules(invoice)
    # Recorded payments decide the status; it is set by hand only while there are none.
    if invoice.kind != REMINDER and not render_invoice_payments(invoice, invoices, today or date.today()):
        _render_payment(invoice)
    _render_correction(invoice)
    _render_history(invoice)
    _render_downloads(invoice, resolve_database_path(DATABASE_PATH))
