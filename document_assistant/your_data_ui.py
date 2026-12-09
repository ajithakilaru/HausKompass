"""The "Your data" page: download all of the account's data, or delete the account."""

from datetime import date

import streamlit as st

from document_assistant import database
from document_assistant.account_data import (
    AccountDeletionError,
    account_summary,
    delete_account,
    export_account,
)
from document_assistant.app_log import log_error
from document_assistant.document_store import DATABASE_PATH, resolve_database_path
from document_assistant.i18n import t
from document_assistant.observability import tracing_configured

# Session state: the account was deleted in this session.
ACCOUNT_DELETED_KEY = "account_deleted"
CONFIRM_KEY = "confirm_account_deletion"
NOTICE_KEY = "your_data_notice"
# Kept when the session is cleared after a deletion.
_KEEP = ("language",)


def _delete() -> None:
    if not st.session_state.get(CONFIRM_KEY):
        return
    try:
        delete_account(confirmed_by_user=True)
    except (AccountDeletionError, database.Error, OSError) as error:
        log_error("delete account", error)
        st.session_state[NOTICE_KEY] = str(error)
        return
    # Nothing of the account stays in this browser session either.
    kept = {key: st.session_state[key] for key in _KEEP if key in st.session_state}
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.session_state.update(kept)
    st.session_state[ACCOUNT_DELETED_KEY] = True


def render_account_deleted() -> bool:
    """After a deletion: say so, and for a signed-in account offer to sign out.

    Returns True when the page must stop here.
    """
    if not st.session_state.get(ACCOUNT_DELETED_KEY):
        return False
    st.success(
        t("Your account and all its data were deleted."),
        icon=":material/check_circle:",
    )
    if st.user.get("is_logged_in", False):
        st.caption(
            t(
                "If you sign in again, you start with a new, empty account."
            )
        )
        st.button(t("Sign out"), on_click=st.logout, icon=":material/logout:", type="primary")
        return True
    # Without sign-in the first page follows; the message is shown once.
    st.session_state.pop(ACCOUNT_DELETED_KEY)
    return False


def render_your_data_page(deletion_elsewhere: str = "", shared: bool = False) -> None:
    """The page. deletion_elsewhere, when given, says why the account cannot be deleted here, in place of the button.

    shared is the demo, one account that everyone uses: no visitor may take
    away or delete what the others uploaded, so the page only says what the
    account holds.
    """
    st.title(t("Your data"))
    st.caption(
        t(
            "Everything HausKompass keeps about you is stored in your account's "
            "encrypted database on the computer that runs the app. Here you can "
            "take all of it with you, or delete it."
        )
    )
    if notice := st.session_state.pop(NOTICE_KEY, None):
        st.error(t("Your account could not be deleted: {error}", error=notice))
    try:
        summary = account_summary()
    except database.Error as error:
        st.error(t("Could not read your data: {error}", error=error))
        return
    st.markdown(
        t(
            "Your account holds {documents} saved document(s), {conversations} "
            "conversation(s), {deadlines} deadline(s), {tax_items} tax item(s), and "
            "{memories} memory entry(ies).",
            documents=summary.documents,
            conversations=summary.conversations,
            deadlines=summary.deadlines,
            tax_items=summary.tax_items,
            memories=summary.memories,
        )
    )

    if shared:
        st.info(
            t(
                "The demo is one account that everyone shares. So that no visitor can take or delete "
                "what others uploaded, its data cannot be downloaded or deleted here."
            ),
            icon=":material/group:",
        )
        return

    st.subheader(t("Download all my data"))
    st.caption(
        t(
            "One zip file with your letters as PDF files and the details read from "
            "them, every conversation, your calendar, your accepted tax items, what "
            "the assistant remembers, and every table of your database. The file "
            "contains your real names and numbers and is not encrypted: keep it "
            "somewhere safe."
        )
    )
    # The zip is built only when the button is clicked, outside this page's
    # session, where the signed-in account is unknown: so the account's
    # database is resolved now.
    database_path = resolve_database_path(DATABASE_PATH)
    st.download_button(
        t("Download all my data"),
        data=lambda: export_account(database_path),
        file_name=f"hauskompass-data-{date.today().isoformat()}.zip",
        mime="application/zip",
        icon=":material/download:",
        key="download_all_data",
        on_click="ignore",
    )

    st.subheader(t("Delete my account"))
    if deletion_elsewhere:
        st.caption(deletion_elsewhere)
        return
    st.markdown(
        t(
            "This deletes your account with all its data at once: your saved "
            "letters and their details, conversations, calendar, tax items, "
            "memories, and settings. It cannot be undone. Download your data "
            "first if you want to keep anything."
        )
    )
    kept = [
        t(
            "Files you downloaded earlier stay on your device; delete them yourself "
            "if you no longer need them."
        ),
        t(
            "The number of AI requests you made today is kept until midnight, "
            "under an anonymous code, so the daily limit still applies."
        ),
    ]
    if tracing_configured():
        kept.append(
            t(
                "Tracing is on: what the AI received for your questions (masked "
                "text, under an anonymous code) is in the tracing service of whoever "
                "runs the app. Ask them to delete it there."
            )
        )
    st.caption("  \n".join(f"• {line}" for line in kept))
    st.checkbox(t("I want to delete my account and all its data"), key=CONFIRM_KEY)
    st.button(
        t("Delete my account"),
        on_click=_delete,
        disabled=not st.session_state.get(CONFIRM_KEY),
        type="primary",
        icon=":material/delete_forever:",
    )
