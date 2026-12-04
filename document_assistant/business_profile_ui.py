"""The business profile of a business workspace: the form, its history, its documents.

The form asks for the type of business first and then shows only the
entries that apply to it. Entries are checked one by one when the profile
is saved; what is wrong is said under the entry. Nothing on this page is
sent to the AI model.
"""

from dataclasses import fields, replace
from datetime import date

import streamlit as st

from document_assistant import database
from document_assistant.app_log import log_error
from document_assistant.business_profile import (
    ANSWER_LABELS,
    ANSWERS,
    BUSINESS_TYPES,
    EARLIEST_START,
    FIELD_BY_NAME,
    LEGAL_FORM_LABEL,
    LONGEST_TEXT,
    MOST_EMPLOYEES,
    TRADE,
    TYPE_LABELS,
    BusinessProfile,
    ProfileError,
    ProfileLinkError,
    changed_fields,
    fictional_profile,
    fields_for,
    link_document,
    linked_documents,
    load_profile,
    profile_history,
    save_profile,
    unlink_document,
)
from document_assistant.conversation_store import local_time
from document_assistant.document_extraction import load_extraction
from document_assistant.document_store import (
    DEMO_USER_ID,
    list_documents,
    list_saved_extractions,
    user_database_path,
)
from document_assistant.form_filling import split_address
from document_assistant.i18n import t
from document_assistant.key_data_ui import group_by_person

# Session state: the entries of the form, one key per field.
_PREFIX = "profile_"
LOADED_KEY = "profile_loaded"
PROBLEMS_KEY = "profile_problems"
NOTICE_KEY = "profile_notice"
FICTIONAL_KEY = "profile_fictional"
# Session state: the user asked to see the data of the Personal workspace.
PERSONAL_SHOWN_KEY = "profile_personal_shown"
PERSON_KEY = "profile_person"
LINK_FIELD_KEY = "profile_link_field"
LINK_DOCUMENT_KEY = "profile_link_document"
_DATES = ("start_date", "trade_registered_on")
_CHOICES = ("business_type", "small_business", "commercial_register")


def _key(name: str) -> str:
    return _PREFIX + name


def _fill_form(profile: BusinessProfile) -> None:
    """Put a profile into the entries of the form."""
    for field in fields(BusinessProfile):
        value = getattr(profile, field.name)
        if field.name in _DATES:
            value = date.fromisoformat(value) if value else None
        elif field.name in _CHOICES:
            value = value or None
        st.session_state[_key(field.name)] = value
    st.session_state[FICTIONAL_KEY] = profile.fictional


def _profile_from_form() -> BusinessProfile:
    values: dict = {}
    for field in fields(BusinessProfile):
        value = st.session_state.get(_key(field.name))
        if field.name in _DATES:
            value = value.isoformat() if isinstance(value, date) else ""
        elif field.name == "employees":
            value = int(value) if value is not None else None
        elif field.name == "fictional":
            value = bool(st.session_state.get(FICTIONAL_KEY, False))
        else:
            value = value or ""
        values[field.name] = value
    return replace(BusinessProfile(), **{**values, "legal_form": BusinessProfile().legal_form})


def _save() -> None:
    try:
        changed = save_profile(_profile_from_form())
    except ProfileError as error:
        st.session_state[PROBLEMS_KEY] = error.problems
        return
    except database.Error as error:
        log_error("save business profile", error)
        st.session_state[NOTICE_KEY] = (
            "error",
            t("Could not save the business profile: {error}", error=error),
        )
        return
    st.session_state.pop(PROBLEMS_KEY, None)
    st.session_state[NOTICE_KEY] = (
        "success",
        t("Business profile saved.") if changed else t("Nothing has changed."),
    )


def _fill_fictional() -> None:
    _fill_form(fictional_profile())
    st.session_state.pop(PROBLEMS_KEY, None)


def _label(name: str) -> str:
    field = FIELD_BY_NAME[name]
    label = t(field.label)
    return label if field.required else t("{label} (optional)", label=label)


def _problem(name: str) -> None:
    if problem := st.session_state.get(PROBLEMS_KEY, {}).get(name):
        st.caption(f":red[:material/error: {t(problem)}]")


def _text(name: str, help_text: str | None = None) -> None:
    st.text_input(_label(name), key=_key(name), max_chars=LONGEST_TEXT, help=help_text)
    _problem(name)


def _date(name: str) -> None:
    st.date_input(
        _label(name),
        value=None,
        key=_key(name),
        min_value=EARLIEST_START,
        format="DD.MM.YYYY",
        help=t("Leave empty if you do not know it."),
    )
    _problem(name)


def _answer(name: str, help_text: str | None = None) -> None:
    st.radio(
        _label(name),
        ANSWERS,
        index=None,
        key=_key(name),
        format_func=lambda answer: t(ANSWER_LABELS[answer]),
        horizontal=True,
        help=help_text,
    )
    _problem(name)


def household_identities(user_id: str) -> list[tuple[str, str]]:
    """(name, address) of the people in the letters of the Personal workspace.

    Read from the account's own Personal database, and only when the user
    asked for it.
    """
    documents = [
        (filename, load_extraction(extraction_json))
        for _, filename, extraction_json in list_saved_extractions(user_database_path(user_id))
    ]
    return [
        (person.name, address)
        for person in group_by_person(documents)
        if person.name
        for address in (person.addresses or [""])
    ]


def _show_personal() -> None:
    st.session_state[PERSONAL_SHOWN_KEY] = True


def _take_over(identities: list[tuple[str, str]]) -> None:
    chosen = st.session_state.get(PERSON_KEY)
    if chosen is None or not 0 <= chosen < len(identities):
        return
    name, address = identities[chosen]
    st.session_state[_key("owner_name")] = name
    if parts := split_address(address):
        for field, part in zip(("street", "postal_code", "city"), parts, strict=True):
            st.session_state[_key(field)] = part
    st.session_state[NOTICE_KEY] = (
        "info",
        t(
            "Taken over. Check it before you save: your private address may "
            "not be your business address."
        ),
    )


def _render_personal_data(user_id: str) -> None:
    with st.expander(t("Use data from my Personal workspace"), icon=":material/home:"):
        st.caption(
            t(
                "Nothing is taken over unless you ask for it. Only names and "
                "addresses from your saved personal letters are offered; your "
                "personal tax ID is not, because a business has other numbers."
            )
        )
        if not st.session_state.get(PERSONAL_SHOWN_KEY):
            st.button(t("Look up my personal data"), on_click=_show_personal)
            return
        try:
            identities = household_identities(user_id)
        except database.Error as error:
            st.error(t("Could not read your data: {error}", error=error))
            return
        if not identities:
            st.caption(t("No name or address was found in your personal letters."))
            return
        st.selectbox(
            t("Person"),
            range(len(identities)),
            key=PERSON_KEY,
            format_func=lambda number: ", ".join(part for part in identities[number] if part),
        )
        st.button(t("Use this name and address"), on_click=_take_over, args=(identities,))


def render_profile_form(user_id: str) -> None:
    """The form of the profile, filled with what is saved."""
    if not st.session_state.get(LOADED_KEY):
        try:
            saved = load_profile()
        except database.Error as error:
            st.error(t("Could not read your data: {error}", error=error))
            return
        _fill_form(saved or BusinessProfile(small_business=""))
        st.session_state[LOADED_KEY] = True
    st.caption(
        t(
            "What you enter here is your own information. HausKompass does "
            "not check it with any authority, and a linked document supports "
            "an entry without proving it. It is stored in this workspace's "
            "encrypted database."
        )
    )
    if notice := st.session_state.pop(NOTICE_KEY, None):
        getattr(st, notice[0])(notice[1])
    if st.session_state.get(PROBLEMS_KEY):
        st.error(t("Check the marked entries."))
    if st.session_state.get(FICTIONAL_KEY):
        st.info(
            t("This is a fictional example profile, not a real business."),
            icon=":material/theater_comedy:",
        )
    if user_id == DEMO_USER_ID:
        st.button(
            t("Fill in a fictional example"),
            on_click=_fill_fictional,
            icon=":material/theater_comedy:",
        )
    else:
        _render_personal_data(user_id)

    st.text_input(t("Legal form"), value=t(LEGAL_FORM_LABEL), disabled=True)
    st.radio(
        _label("business_type"),
        BUSINESS_TYPES,
        index=None,
        key=_key("business_type"),
        format_func=lambda business_type: t(TYPE_LABELS[business_type]),
        help=t(
            "A Gewerbetreibender registers a trade (Gewerbeanmeldung). A "
            "Freiberufler practises a liberal profession, such as translator, "
            "engineer, or doctor, and registers no trade. If you are unsure, "
            "ask your tax office or a tax adviser; HausKompass cannot decide it."
        ),
    )
    _problem("business_type")
    business_type = st.session_state.get(_key("business_type"))
    if business_type not in BUSINESS_TYPES:
        st.caption(t("Choose the type of business to see the entries that apply to it."))
        return
    shown = {field.name for field in fields_for(business_type)}

    _text("owner_name")
    _text("business_name", t("Leave empty if you work under your own name."))
    _text("street")
    postal_code, city = st.columns([1, 2])
    with postal_code:
        _text("postal_code")
    with city:
        _text("city")
    _text("activity")
    _date("start_date")
    if business_type == TRADE:
        _date("trade_registered_on")
        _answer("commercial_register")
    if "professional_chamber" in shown:
        _text("professional_chamber")
    _answer(
        "small_business",
        t(
            "Whether you use it is separate from the legal form and from the "
            "type of business. Choose “I don't know” if you are not sure."
        ),
    )
    _text("vat_id")
    _text("tax_number")
    _text("email")
    _text("phone")
    st.number_input(
        _label("employees"),
        min_value=0,
        max_value=MOST_EMPLOYEES,
        step=1,
        value=None,
        key=_key("employees"),
        help=t("Without yourself. Enter 0 if you work alone."),
    )
    _problem("employees")
    st.button(t("Save business profile"), on_click=_save, type="primary", icon=":material/save:")


def _shown_value(name: str, profile: BusinessProfile | None) -> str:
    value = getattr(profile, name) if profile else ""
    if value in ("", None):
        return t("(empty)")
    if name == "business_type":
        return t(TYPE_LABELS[value])
    if name == "legal_form":
        return t(LEGAL_FORM_LABEL)
    if name in ("small_business", "commercial_register"):
        return t(ANSWER_LABELS[value])
    if name in _DATES:
        return f"{date.fromisoformat(value):%d.%m.%Y}"
    return str(value)


def _render_history() -> None:
    try:
        versions = profile_history()
    except database.Error as error:
        st.error(t("Could not read your data: {error}", error=error))
        return
    if not versions:
        return
    with st.expander(t("History"), icon=":material/history:"):
        for position in range(len(versions) - 1, -1, -1):
            version = versions[position]
            before = versions[position - 1].profile if position else None
            st.markdown(
                "**"
                + t(
                    "Version {number}, saved {time}",
                    number=version.version,
                    time=local_time(version.saved_at),
                )
                + "**"
            )
            for name in changed_fields(before, version.profile):
                st.caption(
                    f"{t(FIELD_BY_NAME[name].label)}: {_shown_value(name, before)} → "
                    f"{_shown_value(name, version.profile)}"
                )


def _link() -> None:
    field = st.session_state.get(LINK_FIELD_KEY)
    document_id = st.session_state.get(LINK_DOCUMENT_KEY)
    if not field or not document_id:
        return
    try:
        link_document(field, document_id)
    except (ProfileLinkError, database.Error) as error:
        log_error("link profile document", error)
        st.session_state[NOTICE_KEY] = ("error", t("The document could not be linked."))


def _unlink(field: str, document_id: str) -> None:
    try:
        unlink_document(field, document_id)
    except database.Error as error:
        log_error("unlink profile document", error)


def _render_documents(profile: BusinessProfile) -> None:
    st.subheader(t("Supporting documents"), anchor=False)
    st.caption(
        t(
            "Link a saved document of this workspace to the entry it "
            "supports, such as the trade registration to the type of business."
        )
    )
    try:
        documents = list_documents()
        linked = linked_documents()
    except database.Error as error:
        st.error(t("Could not read your data: {error}", error=error))
        return
    for name, records in linked.items():
        for record in records:
            entry, remove = st.columns([4, 1])
            entry.markdown(f"**{t(FIELD_BY_NAME[name].label)}** · 📄 {record.filename}")
            remove.button(
                t("Remove link"),
                key=f"profile_unlink_{name}_{record.document_id}",
                on_click=_unlink,
                args=(name, record.document_id),
            )
    if not documents:
        st.caption(t("Save a document in this workspace first."))
        return
    names = {document.document_id: document.filename for document in documents}
    entry, document = st.columns(2)
    entry.selectbox(
        t("Entry"),
        [field.name for field in fields_for(profile.business_type)],
        key=LINK_FIELD_KEY,
        format_func=lambda name: t(FIELD_BY_NAME[name].label),
    )
    document.selectbox(
        t("Document"), list(names), key=LINK_DOCUMENT_KEY, format_func=lambda document_id: names[document_id]
    )
    st.button(t("Link document"), on_click=_link, icon=":material/link:")


def render_business_profile_page(user_id: str) -> None:
    st.title(t("Business profile"))
    render_profile_form(user_id)
    try:
        saved = load_profile()
    except database.Error:
        # Said by the form above.
        return
    if saved is None:
        return
    _render_history()
    _render_documents(saved)
