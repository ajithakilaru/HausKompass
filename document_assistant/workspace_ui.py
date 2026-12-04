"""Choosing a workspace: the first question, the switch in the sidebar, removal.

Which workspace is open is kept in the session on the server, together with
the account it was opened for, and is checked against the account's own
workspaces on every run. Opening another workspace empties the session
first, so no letter, chat, or form of one workspace is still on screen, or
in a question to the AI model, in the other.
"""

from collections.abc import Sequence

import streamlit as st

from document_assistant import database
from document_assistant.account_data import AccountDeletionError, delete_workspace
from document_assistant.app_log import log_error
from document_assistant.developer_access import MODE_KEY
from document_assistant.document_store import WorkspaceAccessError
from document_assistant.i18n import LANGUAGE_KEY, t
from document_assistant.workspaces import (
    LONG_NAME,
    LONGEST_NAME,
    MOST_BUSINESS_WORKSPACES,
    NO_NAME,
    PERSONAL_WORKSPACE,
    SAME_NAME,
    Workspace,
    WorkspaceError,
    complete_onboarding,
    create_business_workspace,
    is_onboarded,
    list_workspaces,
    remember_open_workspace,
    remembered_workspace,
    workspace_of_account,
)

# Session state: (account, workspace ID) of the open workspace.
OPEN_KEY = "open_workspace"
# Session state: another workspace was just opened; start on its first page.
SWITCHED_KEY = "workspace_switched"
NOTICE_KEY = "workspace_notice"
CHOICE_KEY = "workspace_choice"
NEW_NAME_KEY = "new_workspace_name"
FIRST_NAME_KEY = "first_workspace_name"
CONFIRM_KEY = "confirm_workspace_deletion"
# What a session keeps when another workspace is opened: how the app is
# shown, nothing of what a workspace holds.
_KEEP = (LANGUAGE_KEY, MODE_KEY)


def session_workspace_id(user_id: str | None) -> str | None:
    """The ID of the workspace this session has open for the account.

    None, the Personal workspace, unless the session opened one for this
    very account.
    """
    opened = st.session_state.get(OPEN_KEY)
    if not user_id or not isinstance(opened, tuple) or opened[0] != user_id:
        return None
    return opened[1]


def _open(user_id: str, workspace: Workspace, keep: Sequence[str]) -> None:
    """Open a workspace in this session, with nothing left of the one before."""
    kept = {key: st.session_state[key] for key in (*_KEEP, *keep) if key in st.session_state}
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.session_state.update(kept)
    st.session_state[OPEN_KEY] = (user_id, workspace.workspace_id)
    st.session_state[SWITCHED_KEY] = True
    try:
        remember_open_workspace(user_id, workspace.workspace_id)
    except (database.Error, WorkspaceAccessError) as error:
        # The workspace is open all the same; only the next visit starts elsewhere.
        log_error("remember workspace", error)


def open_workspace(user_id: str) -> Workspace:
    """The workspace of this run, checked against the account's own workspaces."""
    opened = st.session_state.get(OPEN_KEY)
    if isinstance(opened, tuple) and opened[0] == user_id:
        try:
            return workspace_of_account(user_id, opened[1])
        except WorkspaceAccessError:
            # Removed in another session, or never this account's.
            workspace = PERSONAL_WORKSPACE
    else:
        workspace = remembered_workspace(user_id)
    st.session_state[OPEN_KEY] = (user_id, workspace.workspace_id)
    return workspace


def _error_text(error: WorkspaceError) -> str:
    if error.reason == NO_NAME:
        return t("Give the workspace a name.")
    if error.reason == LONG_NAME:
        return t("The name can have at most {count} characters.", count=LONGEST_NAME)
    if error.reason == SAME_NAME:
        return t("You already have a workspace with this name.")
    return t(
        "An account can have at most {count} business workspaces.",
        count=MOST_BUSINESS_WORKSPACES,
    )


def _create(user_id: str, name_key: str, keep: Sequence[str]) -> None:
    try:
        workspace = create_business_workspace(user_id, st.session_state.get(name_key, ""))
        complete_onboarding(user_id)
    except WorkspaceError as error:
        st.session_state[NOTICE_KEY] = _error_text(error)
        return
    except (database.Error, OSError) as error:
        log_error("create workspace", error)
        st.session_state[NOTICE_KEY] = t("The workspace could not be created: {error}", error=error)
        return
    _open(user_id, workspace, keep)


def _choose_personal(user_id: str) -> None:
    try:
        complete_onboarding(user_id)
    except database.Error as error:
        log_error("onboarding", error)
        st.session_state[NOTICE_KEY] = str(error)


def _show_notice() -> None:
    if notice := st.session_state.pop(NOTICE_KEY, None):
        st.error(notice)


def render_onboarding(user_id: str, keep: Sequence[str] = ()) -> None:
    """Ask a new account how it wants to use the app; stop until it has chosen.

    An account that used the app before this question existed is not asked:
    it keeps its Personal workspace as it is.
    """
    try:
        if is_onboarded(user_id):
            return
    except database.Error as error:
        st.error(t("Could not read your data: {error}", error=error))
        st.stop()
    st.title(t("How would you like to use HausKompass?"))
    st.caption(
        t(
            "You can use both. A business workspace can be added later, and "
            "your Personal workspace is always there."
        )
    )
    _show_notice()
    personal, business = st.columns(2)
    with personal.container(border=True):
        st.subheader(t("Personal"), anchor=False)
        st.write(
            t(
                "For the paperwork of your household: letters, deadlines, "
                "insurance, forms, and tax deductions."
            )
        )
        st.button(
            t("Use it personally"),
            on_click=_choose_personal,
            args=(user_id,),
            type="primary",
            icon=":material/home:",
        )
    with business.container(border=True):
        st.subheader(t("Business"), anchor=False)
        st.write(
            t(
                "For the paperwork of a business you run alone. Its documents, "
                "deadlines, and conversations are kept apart from your personal ones."
            )
        )
        st.text_input(t("Name of the business"), key=FIRST_NAME_KEY, max_chars=LONGEST_NAME)
        st.button(
            t("Create business workspace"),
            on_click=_create,
            args=(user_id, FIRST_NAME_KEY, tuple(keep)),
            icon=":material/storefront:",
        )
    st.stop()


def workspace_label(workspace: Workspace) -> str:
    return workspace.name if workspace.is_business else t("Personal")


def _switch(user_id: str, keep: Sequence[str]) -> None:
    chosen = st.session_state.get(CHOICE_KEY)
    try:
        # The choice comes from the browser: only a workspace of this
        # account is opened.
        workspace = workspace_of_account(user_id, chosen or None)
    except (WorkspaceAccessError, database.Error) as error:
        log_error("switch workspace", error)
        st.session_state[NOTICE_KEY] = t("This workspace could not be opened.")
        return
    _open(user_id, workspace, keep)


def render_workspace_switch(user_id: str, workspace: Workspace, keep: Sequence[str] = ()) -> None:
    """In the sidebar: the open workspace, the others, and adding a business one."""
    try:
        workspaces = list_workspaces(user_id)
    except database.Error as error:
        st.sidebar.error(t("Could not read your data: {error}", error=error))
        return
    labels = {item.workspace_id or "": workspace_label(item) for item in workspaces}
    with st.sidebar:
        _show_notice()
        if len(workspaces) > 1:
            st.selectbox(
                t("Workspace"),
                list(labels),
                index=list(labels).index(workspace.workspace_id or ""),
                format_func=lambda workspace_id: labels[workspace_id],
                key=CHOICE_KEY,
                on_change=_switch,
                args=(user_id, tuple(keep)),
            )
        with st.expander(t("Add a business workspace"), icon=":material/storefront:"):
            st.caption(
                t(
                    "Its documents, deadlines, and conversations are kept apart "
                    "from your personal ones."
                )
            )
            st.text_input(t("Name of the business"), key=NEW_NAME_KEY, max_chars=LONGEST_NAME)
            st.button(
                t("Create business workspace"),
                on_click=_create,
                args=(user_id, NEW_NAME_KEY, tuple(keep)),
            )


def _delete(user_id: str, workspace: Workspace, keep: Sequence[str]) -> None:
    if not st.session_state.get(CONFIRM_KEY) or workspace.workspace_id is None:
        return
    try:
        delete_workspace(user_id, workspace.workspace_id, confirmed_by_user=True)
    except (AccountDeletionError, WorkspaceAccessError, database.Error, OSError) as error:
        log_error("delete workspace", error)
        st.session_state[NOTICE_KEY] = t("The workspace could not be deleted: {error}", error=error)
        return
    _open(user_id, PERSONAL_WORKSPACE, keep)


def render_delete_workspace(user_id: str, workspace: Workspace, keep: Sequence[str] = ()) -> None:
    """On the Your data page of a business workspace: remove this workspace only."""
    if not workspace.is_business:
        return
    st.subheader(t("Delete this business workspace"))
    st.markdown(
        t(
            "This deletes the workspace “{name}” with everything in it: its "
            "saved documents and their details, conversations, calendar, and "
            "memories. Your Personal workspace and your other workspaces stay. "
            "It cannot be undone.",
            name=workspace.name,
        )
    )
    st.checkbox(t("I want to delete this workspace and all its data"), key=CONFIRM_KEY)
    st.button(
        t("Delete this workspace"),
        on_click=_delete,
        args=(user_id, workspace, tuple(keep)),
        disabled=not st.session_state.get(CONFIRM_KEY),
        icon=":material/delete_forever:",
    )
