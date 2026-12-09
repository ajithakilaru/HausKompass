"""The tax page: possible deductions found in saved documents, for review."""

import streamlit as st
from langchain_openai import ChatOpenAI

from document_assistant import database
from document_assistant.ai_errors import READ_ERRORS
from document_assistant.document_store import get_document, list_documents
from document_assistant.i18n import current_language, t
from document_assistant.pdf_reader import PdfDocumentError
from document_assistant.tax_deductions import (
    claims_csv,
    counted_amount,
    scan_saved_document,
    year_totals,
)
from document_assistant.tax_rules import (
    NOT_DEDUCTIBLE,
    RULES_CHECKED_FOR,
    TAX_RULES,
    TaxRule,
)
from document_assistant.tax_store import (
    ACCEPTED,
    REJECTED,
    SUGGESTED,
    YEAR_FROM_PERIOD,
    TaxClaim,
    list_tax_claims,
    list_tax_scans,
    save_tax_scan,
    set_tax_claim_status,
    set_tax_claim_year,
)
from document_assistant.usage_limit import use_ai_requests

_REPORT_KEY = "tax_scan_report"


def _eur(value: float) -> str:
    """An amount the German way, as in the documents: 1.020,50 EUR."""
    return f"{value:,.2f} EUR".replace(",", "\0").replace(".", ",").replace("\0", ".")


def _scan(model: ChatOpenAI, documents: list) -> None:
    if not use_ai_requests("tax scan", len(documents)):
        return
    added = 0
    unreadable, failed = [], []
    progress = st.progress(0.0, text=t("Scanning your documents..."))
    for number, record in enumerate(documents, start=1):
        document = get_document(record.document_id)
        if document is not None:
            try:
                scanned = scan_saved_document(model, document, current_language())
            except PdfDocumentError:
                unreadable.append(record.filename)
            except READ_ERRORS as error:
                failed.append(f"{record.filename} ({error})")
            else:
                added += save_tax_scan(
                    document.document_id,
                    document.filename,
                    scanned.claims,
                    scanned.unstated_categories,
                    scanned.removed_items,
                )
        progress.progress(number / len(documents), text=t("Scanning your documents..."))
    st.session_state[_REPORT_KEY] = (len(documents), added, unreadable, failed)
    st.rerun()


def _render_scan_report() -> None:
    report = st.session_state.pop(_REPORT_KEY, None)
    if report is None:
        return
    scanned, added, unreadable, failed = report
    st.success(
        t(
            "Scanned {count} document(s) and found {found} possible item(s).",
            count=scanned,
            found=added,
        )
    )
    if unreadable:
        st.warning(
            t("No text could be read from: {files}", files=", ".join(unreadable))
        )
    if failed:
        st.error(t("Could not scan: {files}", files="; ".join(failed)))


def _render_scanning(model: ChatOpenAI | None) -> None:
    st.subheader(t("Scan your saved documents"))
    documents = list_documents()
    if not documents:
        st.info(t("Save documents on the Documents page first, then scan them here."))
        return
    scanned_ids = {scan.document_id for scan in list_tax_scans()}
    new_documents = [doc for doc in documents if doc.document_id not in scanned_ids]
    st.caption(
        t(
            "{scanned} of {total} saved document(s) scanned. Only masked text "
            "is sent to the AI model, which sorts the costs it finds; amounts "
            "are checked against the document and all sums are calculated "
            "here.",
            scanned=len(documents) - len(new_documents),
            total=len(documents),
        )
    )
    if model is None:
        st.info(t("Add your OpenRouter API key to the `.env` file to start."))
        return
    if st.button(
        t("Scan {count} new document(s)", count=len(new_documents)),
        type="primary",
        disabled=not new_documents,
        icon=":material/search:",
    ):
        _scan(model, new_documents)
    scanned_documents = [doc for doc in documents if doc.document_id in scanned_ids]
    if scanned_documents:
        with st.expander(t("Scan a document again")):
            chosen = st.selectbox(
                t("Document"),
                scanned_documents,
                format_func=lambda doc: doc.filename,
                key="tax_rescan_document",
            )
            st.caption(
                t(
                    "Open suggestions from this document are replaced; items you "
                    "accepted or rejected are kept."
                )
            )
            if st.button(t("Scan again"), key="tax_rescan"):
                _scan(model, [chosen])


def _year_label(year: int | None) -> str:
    return str(year) if year is not None else t("Year not stated")


def _render_claim(claim: TaxClaim, rule: TaxRule) -> None:
    text_column, amount_column, action_column = st.columns([5, 2, 3])
    page = ", " + t("page {page}", page=claim.page) if claim.page else ""
    notes = []
    counted = counted_amount(claim)
    if rule.labour_only and claim.labour_cost is None:
        notes.append(f":orange[{t('Labour costs not stated.')} {t(rule.missing_proof)}]")
    if claim.payments_per_year > 1:
        notes.append(
            ":gray["
            + t(
                "Paid {count} times a year, so a full year of payments is "
                "counted. Check it against your bank statements.",
                count=claim.payments_per_year,
            )
            + "]"
        )
    if claim.year_source == YEAR_FROM_PERIOD:
        notes.append(
            ":gray["
            + t(
                "The year comes from the billing period. Costs count in the "
                "year you paid them."
            )
            + "]"
        )
    text_column.markdown(
        f"{claim.description}  \n:gray[{claim.filename}{page}]"
        + "".join(f"  \n{note}" for note in notes)
    )
    amount_column.markdown(
        f"**{_eur(claim.amount)}**"
        + (
            f"  \n:gray[{t('counts: {amount}', amount=_eur(counted))}]"
            if counted is not None and counted != claim.amount
            else ""
        )
    )
    if claim.status == SUGGESTED:
        accept, reject = action_column.columns(2)
        accept.button(
            t("Accept"),
            key=f"tax_accept_{claim.claim_id}",
            on_click=set_tax_claim_status,
            args=(claim.claim_id, ACCEPTED),
            type="primary",
        )
        reject.button(
            t("Reject"),
            key=f"tax_reject_{claim.claim_id}",
            on_click=set_tax_claim_status,
            args=(claim.claim_id, REJECTED),
        )
    else:
        status, undo = action_column.columns(2)
        status.markdown(
            f"✅ {t('Accepted')}" if claim.status == ACCEPTED else f"✖️ {t('Rejected')}"
        )
        undo.button(
            t("Undo"),
            key=f"tax_undo_{claim.claim_id}",
            on_click=set_tax_claim_status,
            args=(claim.claim_id, SUGGESTED),
        )
    with action_column.popover(t("Details")):
        st.caption(t("Quoted from the document:"))
        st.markdown(f"> {claim.quote}")
        year = st.number_input(
            t("Tax year"),
            min_value=2000,
            max_value=2100,
            value=claim.tax_year or RULES_CHECKED_FOR[-1],
            step=1,
            key=f"tax_year_{claim.claim_id}",
        )
        st.button(
            t("Change year"),
            key=f"tax_set_year_{claim.claim_id}",
            on_click=set_tax_claim_year,
            args=(claim.claim_id, int(year)),
        )


def _render_summary(claims: list[TaxClaim], year: int) -> None:
    totals = year_totals(claims, year)
    if not totals:
        st.caption(t("Accept items below to add them to the summary."))
        return
    reduction = sum(total.tax_reduction or 0.0 for total in totals)
    deductions = sum(
        total.counted for total in totals if total.tax_reduction is None
    )
    reduction_column, deduction_column = st.columns(2)
    reduction_column.metric(
        t("Tax reduction (estimate)"),
        _eur(reduction),
        help=t("Comes straight off your income tax (§ 35a EStG)."),
    )
    deduction_column.metric(
        t("Deductions from taxable income"),
        _eur(deductions),
        help=t(
            "Lowers the income your tax is calculated on. How much tax this "
            "saves depends on your tax rate and the limits of each category."
        ),
    )
    lines = []
    for total in totals:
        effect = (
            t("{amount} off your tax", amount=_eur(total.tax_reduction))
            if total.tax_reduction is not None
            else t("{amount} deducted", amount=_eur(total.counted))
        )
        lines.append(
            f"- **{t(total.rule.label)}** ({total.rule.form}): {effect}"
            + (f" · :orange[{t('limit reached')}]" if total.capped else "")
        )
    st.markdown("\n".join(lines))
    st.download_button(
        t("Download accepted items (.csv)"),
        data=claims_csv(claims, year).encode("utf-8-sig"),
        file_name=f"hauskompass-tax-{year}.csv",
        mime="text/csv",
        icon=":material/download:",
    )


def _render_missing_proof() -> None:
    missing = [
        (scan.filename, TAX_RULES[category])
        for scan in list_tax_scans()
        for category in scan.unstated_categories
        if category in TAX_RULES
    ]
    if not missing:
        return
    st.subheader(t("Proof still needed"))
    st.caption(
        t(
            "These documents concern a deduction but do not state an amount "
            "that can be claimed."
        )
    )
    st.markdown(
        "\n".join(
            f"- **{filename}** · {t(rule.label)}: {t(rule.missing_proof)}"
            for filename, rule in missing
        )
    )


def render_tax_page(model: ChatOpenAI | None) -> None:
    st.title(t("Tax deductions"))
    st.caption(
        t(
            "Find costs in your saved documents that you may be able to claim "
            "on your German income tax return. Nothing counts until you "
            "accept it."
        )
    )
    st.info(
        t(
            "General information, not tax advice. The rules were checked for "
            "the tax years {years}. If you are unsure, ask a tax advisor or an "
            "income tax assistance association (Lohnsteuerhilfeverein).",
            years=", ".join(str(year) for year in RULES_CHECKED_FOR),
        ),
        icon="ℹ️",
    )
    _render_scan_report()
    try:
        _render_scanning(model)
        claims = list_tax_claims()
    except database.Error as error:
        st.error(t("Could not open your tax items: {error}", error=error))
        return

    deductible = [claim for claim in claims if claim.category in TAX_RULES]
    if deductible:
        years = sorted(
            {claim.tax_year for claim in deductible},
            key=lambda year: (year is None, -(year or 0)),
        )
        st.subheader(t("Your possible deductions"))
        year = st.selectbox(
            t("Tax year"), years, format_func=_year_label, key="tax_year_choice"
        )
        if year is not None and year not in RULES_CHECKED_FOR:
            st.warning(
                t(
                    "The limits shown were checked for {years}. For {year}, "
                    "check them with the tax office or an advisor.",
                    years=", ".join(str(checked) for checked in RULES_CHECKED_FOR),
                    year=year,
                )
            )
        if year is not None:
            _render_summary(claims, year)
        for rule in TAX_RULES.values():
            rule_claims = [
                claim
                for claim in deductible
                if claim.category == rule.rule_id and claim.tax_year == year
            ]
            if not rule_claims:
                continue
            with st.container(border=True):
                st.markdown(f"**{t(rule.label)}** · {rule.form} · {rule.legal_basis}")
                st.caption(t(rule.condition))
                for claim in rule_claims:
                    _render_claim(claim, rule)
    elif claims or list_tax_scans():
        st.info(t("No possible deductions were found in the scanned documents."))

    _render_missing_proof()

    if not_deductible := [claim for claim in claims if claim.category == NOT_DEDUCTIBLE]:
        with st.expander(t("Checked and not deductible ({count})", count=len(not_deductible))):
            st.markdown(
                "\n".join(
                    f"- {claim.description}: {_eur(claim.amount)} · "
                    f":gray[{claim.filename}"
                    + (", " + t("page {page}", page=claim.page) if claim.page else "")
                    + "]"
                    for claim in not_deductible
                )
            )
