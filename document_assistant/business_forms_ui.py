"""The Business forms page: prefill a form from the workspace, check it, review it, export it.

The fields of each form are fixed in code (business_forms.py) and filled
from the business profile and the workspace's documents
(business_form_facts.py). Every field shows where its value comes from
and whether it is prefilled, missing, conflicting, or waiting for the
person. No AI model is asked, and nothing is sent anywhere: the person
downloads a worksheet or a filled-in copy of a PDF they uploaded, after
saying they reviewed it, and hands the form in themselves.
"""

from datetime import date
from functools import partial
from pathlib import Path

import streamlit as st

from document_assistant import database
from document_assistant.business_form_facts import PROFILE_SOURCE, gather_facts
from document_assistant.business_form_specs import (
    CHOICE,
    FORMS,
    GEWA_READ_ON,
    GEWA_SOURCE,
    OFFICIAL_WORDING,
    FormSpec,
)
from document_assistant.business_forms import (
    AWAITING,
    CONFIRMED,
    CONFLICTING,
    ENTERED,
    MISSING,
    PREFILLED,
    STATUS_LABELS,
    Candidate,
    FieldState,
    FormNotReady,
    distinct,
    evaluate,
    export_blockers,
    fill_official_pdf,
    worksheet,
)
from document_assistant.business_profile import FREELANCE, load_profile
from document_assistant.i18n import t
from document_assistant.pdf_reader import PdfDocumentError
from document_assistant.source_preview import render_document_preview, source_link

_COLOURS = {
    PREFILLED: "green",
    MISSING: "gray",
    CONFLICTING: "red",
    AWAITING: "orange",
    CONFIRMED: "green",
    ENTERED: "blue",
}
NOT_CHOSEN = ""


def _option(label: str) -> str:
    return label if label in OFFICIAL_WORDING else t(label)


def _key(form: FormSpec, field: str) -> str:
    return f"bform_{form.key}_{field}"


def _confirm_key(form: FormSpec, field: str) -> str:
    return f"bform_ok_{form.key}_{field}"


def entries_of(form: FormSpec) -> tuple[dict[str, str], list[str]]:
    """What the person has entered and confirmed so far, from the widgets of the page."""
    state = st.session_state
    entries = {
        spec.key: str(state[_key(form, spec.key)] or "") for spec in form.fields if _key(form, spec.key) in state
    }
    confirmed = [spec.key for spec in form.fields if state.get(_confirm_key(form, spec.key))]
    return entries, confirmed


def _show_source(candidate: Candidate, key: str) -> None:
    render_document_preview(
        candidate.document_id, candidate.page, candidate.quote, key=key, highlights=[candidate.quote]
    )


def _render_sources(state: FieldState, key: str) -> None:
    for number, candidate in enumerate(state.candidates):
        if not candidate.source:
            continue
        if not candidate.document_id:
            st.caption(f"{t(PROFILE_SOURCE)}: {candidate.value} · {t('entered by you, not officially verified')}")
            continue
        text, link = st.columns([4, 1])
        mark = t("confirmed document") if candidate.confirmed else t("document not confirmed yet")
        text.caption(f"📄 {candidate.source} ({mark}): {candidate.value} · “{candidate.quote}”")
        if candidate.page:
            with link:
                source_link(
                    t("Source: page {page}", page=candidate.page),
                    f"{key}_source_{number}",
                    partial(_show_source, candidate, f"{key}_view_{number}"),
                )


def _render_field(form: FormSpec, state: FieldState) -> None:
    spec, key = state.spec, _key(form, state.spec.key)
    label = f"{spec.official} · {t(spec.label)}" if spec.official else t(spec.label)
    if spec.required:
        label += " *"
    help_text = t(spec.help) if spec.help else None
    with st.container(border=True):
        if spec.kind == CHOICE:
            values = [NOT_CHOSEN, *(value for value, _ in spec.options)]
            labels = dict(spec.options)
            if key not in st.session_state and state.value in values:
                st.session_state[key] = state.value
            st.selectbox(
                label,
                values,
                format_func=lambda value: _option(labels[value]) if value else t("Please choose"),
                key=key,
                help=help_text,
            )
        elif state.status == CONFLICTING or len(distinct(state.candidates)) > 1:
            # The sources differ: choose one of their values, or type another.
            st.selectbox(
                label,
                [candidate.value for candidate in distinct(state.candidates)],
                index=None,
                placeholder=t("The sources differ: choose a value"),
                key=key,
                help=help_text,
                accept_new_options=True,
            )
        else:
            if key not in st.session_state:
                st.session_state[key] = state.value
            st.text_input(label, key=key, help=help_text)
        st.markdown(f":{_COLOURS[state.status]}[**{t(STATUS_LABELS[state.status])}**]")
        if state.problem:
            st.caption(f":red[{t(state.problem)}]")
        _render_sources(state, key)
        if state.status in (AWAITING, CONFLICTING, CONFIRMED):
            st.checkbox(
                t("I confirm this value."),
                key=_confirm_key(form, spec.key),
                disabled=state.status == CONFLICTING and not state.value,
            )


def _render_summary(states: list[FieldState]) -> None:
    def count(*statuses: str) -> int:
        return sum(1 for state in states if state.status in statuses)

    first, second, third, fourth = st.columns(4)
    first.metric(t("Prefilled"), count(PREFILLED, CONFIRMED, ENTERED))
    second.metric(t("Missing"), sum(1 for state in states if state.status == MISSING and state.spec.required))
    third.metric(t("Conflicting"), count(CONFLICTING))
    fourth.metric(t("Awaiting confirmation"), count(AWAITING))


def _render_export(form: FormSpec, states: list[FieldState]) -> None:
    st.subheader(t("Review and export"), anchor=False)
    reviewed = st.checkbox(
        t("I have checked every value against my documents. I will sign and hand in the form myself."),
        key=f"bform_reviewed_{form.key}",
    )
    blockers = export_blockers(states, reviewed)
    for message, fields in blockers:
        st.warning(t(message, fields=", ".join(t(label) for label in fields)), icon=":material/block:")
    template = None
    if form.takes_pdf:
        template = st.file_uploader(
            t("Official PDF form of your Gewerbeamt (optional)"),
            type=["pdf"],
            key=f"bform_pdf_{form.key}",
            help=t(
                "If the PDF has fillable fields, the app writes the text values into a copy. "
                "The file you upload is not changed and not saved."
            ),
        )
    try:
        sheet = worksheet(form, states, reviewed)
    except FormNotReady:
        sheet = ""
    stem = f"hauskompass-{form.key}"
    left, right = st.columns(2)
    left.download_button(
        t("Download the worksheet (text)"),
        data=sheet,
        file_name=f"{stem}.txt",
        mime="text/plain",
        disabled=not sheet,
        icon=":material/download:",
        key=f"bform_sheet_{form.key}",
    )
    if form.worksheet_only:
        right.caption(t("ELSTER only: there is no PDF to fill in or to submit."))
    elif template is not None and sheet:
        try:
            filled = fill_official_pdf(template.getvalue(), form, states, reviewed)
        except (PdfDocumentError, FormNotReady) as error:
            right.error(str(error))
            return
        if not filled.written:
            right.caption(t("No fillable field of this PDF could be matched. Use the worksheet."))
            return
        right.download_button(
            t("Download the filled-in PDF"),
            data=filled.pdf_bytes,
            file_name=f"{Path(template.name).stem}-filled.pdf",
            mime="application/pdf",
            type="primary",
            icon=":material/picture_as_pdf:",
            key=f"bform_filled_{form.key}",
        )
        right.caption(
            t(
                "{written} value(s) written into the PDF. Boxes to tick and {missing} value(s) "
                "without a matching field are on the worksheet.",
                written=len(filled.written),
                missing=len(filled.not_found),
            )
        )


def render_business_forms_page(today: date | None = None) -> None:
    st.title(t("Business forms"))
    st.caption(
        t(
            "Prefill a form from your business profile and your documents. The fields are fixed "
            "in code and no AI is asked. Every value shows its source. The app submits nothing: "
            "you review, sign, and hand in the form yourself."
        )
    )
    try:
        profile = load_profile()
        facts = gather_facts(today)
    except database.Error as error:
        st.error(t("Could not read your data: {error}", error=error))
        return
    if profile is None:
        st.info(t("Set up your business profile first: the forms are filled from it."), icon=":material/badge:")
        return
    form = FORMS[st.selectbox(t("Form"), list(FORMS), format_func=lambda key: t(FORMS[key].title), key="bform_choice")]
    st.caption(t(form.note))
    if form.trade_only:
        st.caption(
            t(
                "Field numbers and labels as in {source}, read on {date}. Your Gewerbeamt may use its own print.",
                source=GEWA_SOURCE,
                date=f"{GEWA_READ_ON:%d.%m.%Y}",
            )
        )
        if profile.business_type == FREELANCE:
            st.warning(
                t(
                    "According to your profile you are a Freiberufler. A liberal profession is not "
                    "registered as a trade, so this form does not apply. Change the profile if that is wrong."
                ),
                icon=":material/info:",
            )
            return
    entries, confirmed = entries_of(form)
    states = evaluate(form, facts, entries, confirmed)
    _render_summary(states)
    for state in states:
        _render_field(form, state)
    if form.not_covered:
        st.caption(t("Fields of the official form the app leaves to you: {fields}", fields=form.not_covered))
    # What the widgets hold now, for the checks below them.
    entries, confirmed = entries_of(form)
    _render_export(form, evaluate(form, facts, entries, confirmed))
