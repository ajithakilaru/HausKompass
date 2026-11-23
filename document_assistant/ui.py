import os
from pathlib import Path

import streamlit as st
from langchain_openai import ChatOpenAI

from document_assistant import database
from document_assistant.analytics_ui import render_analytics_page
from document_assistant.app_log import configure_logging
from document_assistant.app_settings import chat_model_id, load_settings
from document_assistant.calendar_ui import (
    render_calendar_page,
)
from document_assistant.conversations_ui import render_conversations_page
from document_assistant.developer_access import (
    account_entries,
    developer_mode,
    email_matches,
    render_mode_switch,
)
from document_assistant.developer_ui import render_developer_page
from document_assistant.document_ai import create_chat_model
from document_assistant.document_embeddings import (
    create_embeddings_model,
)
from document_assistant.document_store import (
    DATABASE_PATH,
    DEMO_USER_ID,
    set_user_id_provider,
)
from document_assistant.documents_ui import render_documents_page
from document_assistant.form_ui import render_form_page
from document_assistant.help_ui import render_guide_helper, render_help_page
from document_assistant.i18n import render_language_choice, t
from document_assistant.key_data_ui import render_key_data_page
from document_assistant.knowledge_ui import render_knowledge_page
from document_assistant.memory_ui import render_memory
from document_assistant.name_recognition import (
    NameRecognitionUnavailableError,
)
from document_assistant.name_recognition import (
    load_models as load_name_recognition_models,
)
from document_assistant.observability import (
    account_label,
    tracing_configured,
    tracing_scope,
)
from document_assistant.tax_ui import render_tax_page
from document_assistant.tools_ui import render_tools_page
from document_assistant.usage_ui import (
    render_usage,
    save_usage,
    tracing_callbacks,
    usage_tracker,
)
from document_assistant.workflow_ui import render_workflow_page
from document_assistant.your_data_ui import (
    render_account_deleted,
    render_your_data_page,
)

# Set to 1 in `.env`, the sign-in page offers a demo next to the sign-in
# button: one shared account that needs no sign-in. It is off unless switched
# on, so a server that other people can reach never offers it by accident.
DEMO_MODE_VARIABLE = "HAUSKOMPASS_DEMO_MODE"
# Session state key: this browser session chose the demo.
DEMO_SESSION_KEY = "demo_account"
# The e-mail addresses that may use the app after signing in, separated by
# commas; "@example.org" allows a whole domain. Without it, everyone who
# can sign in with the provider may use the app and its AI budget.
ALLOWED_ACCOUNTS_VARIABLE = "HAUSKOMPASS_ALLOWED_EMAILS"
ASSETS_DIRECTORY = Path(__file__).resolve().parent.parent / "assets"
API_KEY_PLACEHOLDER = "your_openrouter_api_key_here"


def _demo_is_offered() -> bool:
    return os.getenv(DEMO_MODE_VARIABLE, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _start_demo() -> None:
    st.session_state[DEMO_SESSION_KEY] = True


def _leave_demo() -> None:
    st.session_state.pop(DEMO_SESSION_KEY, None)


def _signed_in_user_id() -> str | None:
    """Identify the signed-in account; its data lives in its own database."""
    if not st.user.get("is_logged_in", False):
        in_demo = _demo_is_offered() and st.session_state.get(DEMO_SESSION_KEY, False)
        return DEMO_USER_ID if in_demo else None
    # "sub" is the provider's permanent ID for the account, unlike the email
    # address, which can change. The issuer keeps IDs of providers apart.
    subject = st.user.get("sub")
    if not subject:
        return None
    return f"{st.user.get('iss', '')}|{subject}"


def allowed_accounts() -> list[str]:
    """The e-mail addresses and domains that may use the app; empty for all."""
    return account_entries(os.getenv(ALLOWED_ACCOUNTS_VARIABLE, ""))


def email_is_allowed(email: str | None, allowed: list[str]) -> bool:
    """Whether an account with this e-mail address may use the app.

    An entry is a whole address, or a domain written as "@example.org".
    """
    if not allowed:
        return True
    return email_matches(email, allowed)


def _account_is_allowed() -> bool:
    allowed = allowed_accounts()
    if not allowed:
        return True
    # An address the provider has not confirmed proves nothing.
    if st.user.get("email_verified") is False:
        return False
    return email_is_allowed(st.user.get("email"), allowed)


def _sign_in_is_configured() -> bool:
    try:
        return "auth" in st.secrets
    except (FileNotFoundError, KeyError):
        return False


def _require_sign_in() -> None:
    """Show the sign-in page and stop the script until someone is signed in."""
    signed_in = st.user.get("is_logged_in", False)
    has_account = _signed_in_user_id() is not None
    if has_account and (not signed_in or _account_is_allowed()):
        return
    st.title(t("Sign in to HausKompass"))
    st.caption(
        t(
            "Your documents, deadlines, and conversations are private to your "
            "account. Nobody else who signs in can see them."
        )
    )
    if signed_in and has_account:
        # Whoever runs the app decides who may use it and its AI budget.
        st.error(
            t(
                "This account may not use this app. Ask the person who runs "
                "it to add your e-mail address."
            )
        )
        st.button(t("Sign out"), on_click=st.logout, icon=":material/logout:")
    elif signed_in:
        # Signed in, but the provider sent no permanent account ID.
        st.error(t("Your sign-in provider did not return an account ID."))
        st.button(t("Sign out"), on_click=st.logout, icon=":material/logout:")
    elif _sign_in_is_configured():
        st.button(
            t("Sign in"), on_click=st.login, type="primary", icon=":material/login:"
        )
    else:
        st.info(
            t(
                "Sign-in is not set up yet. Add an `[auth]` section to "
                "`.streamlit/secrets.toml`, as described in the README."
            )
        )
    if _demo_is_offered() and not signed_in:
        st.button(t("Try the demo"), on_click=_start_demo, icon=":material/play_circle:")
        st.caption(
            t(
                "The demo needs no sign-in. Everyone who uses it shares one "
                "account, so upload only the sample letters, not your own "
                "documents."
            )
        )
    st.stop()


def _require_privacy_setup() -> None:
    """Stop unless data can be stored encrypted and names can be masked.

    Both fail closed: without them the app would store documents in plain
    text or send unlabelled names to the AI model.
    """
    try:
        database.database_key()
        with st.spinner(t("Loading the local privacy models...")):
            load_name_recognition_models()
    except (database.DatabaseKeyError, NameRecognitionUnavailableError) as error:
        # A setup problem for whoever runs the server, so it is not translated.
        st.error(str(error))
        st.stop()


def _render_account() -> None:
    if not st.user.get("is_logged_in", False):
        st.sidebar.caption(
            t("Demo mode: no sign-in, one local account on this computer.")
        )
        st.sidebar.button(
            t("Leave the demo"), on_click=_leave_demo, icon=":material/logout:"
        )
        return
    st.sidebar.caption(
        t(
            "Signed in as {account}",
            account=st.user.get("email") or st.user.get("name") or "",
        )
    )
    st.sidebar.button(t("Sign out"), on_click=st.logout, icon=":material/logout:")


def run_app() -> None:
    st.set_page_config(
        page_title="HausKompass - Your personal document assistant",
        page_icon=str(ASSETS_DIRECTORY / "icon.svg"),
    )
    # The wide logo heads the sidebar; the icon shows when it is collapsed.
    st.logo(
        str(ASSETS_DIRECTORY / "logo.svg"),
        size="large",
        icon_image=str(ASSETS_DIRECTORY / "icon.svg"),
    )
    # Errors shown on screen are also written to a local log, without letter text.
    configure_logging(DATABASE_PATH.parent)
    # The language comes first: page titles and everything below use it.
    render_language_choice()
    # Every database access below is routed to the signed-in account.
    set_user_id_provider(_signed_in_user_id)
    if render_account_deleted():
        st.stop()
    _require_sign_in()
    _require_privacy_setup()
    _render_account()
    if tracing_configured():
        # Said to everyone, not only to developers.
        st.sidebar.caption(
            ":material/visibility: "
            + t(
                "Tracing is on: what the AI receives (masked text, without "
                "your real names or numbers) is also recorded, to find errors."
            )
        )
    render_mode_switch()
    pages = [
        st.Page(
            _render_documents_page,
            title=t("Documents"),
            icon=":material/description:",
            url_path="documents",
            default=True,
        ),
        st.Page(
            render_calendar_page, title=t("Calendar"), icon=":material/calendar_month:", url_path="calendar"
        ),
        st.Page(
            _render_key_data_page,
            title=t("Key data"),
            icon=":material/badge:",
            url_path="key-data",
        ),
        st.Page(
            _render_form_page,
            title=t("Form assistant"),
            icon=":material/edit_document:",
            url_path="forms",
        ),
        st.Page(
            _render_tax_page, title=t("Tax deductions"), icon=":material/receipt_long:", url_path="tax"
        ),
        st.Page(
            render_conversations_page,
            title=t("Conversations"),
            icon=":material/forum:",
            url_path="conversations",
        ),
        st.Page(
            render_knowledge_page,
            title=t("Reference notes"),
            icon=":material/menu_book:",
            url_path="reference-notes",
        ),
        st.Page(
            render_your_data_page,
            title=t("Your data"),
            icon=":material/shield_person:",
            url_path="your-data",
        ),
        st.Page(_render_help_page, title=t("Help"), icon=":material/help:", url_path="help"),
    ]
    in_developer_mode = developer_mode()
    if in_developer_mode:
        # What explains and tunes the machine is for whoever runs the app;
        # in user mode there are no such pages and no such menus.
        pages += [
            st.Page(
                _render_analytics_page,
                title=t("Analytics"),
                icon=":material/monitoring:",
                url_path="analytics",
            ),
            st.Page(
                render_tools_page,
                title=t("Tools"),
                icon=":material/build:",
                url_path="tools",
            ),
            st.Page(
                render_workflow_page,
                title=t("Workflow"),
                icon=":material/account_tree:",
                url_path="workflow",
            ),
            st.Page(
                render_developer_page,
                title=t("Developer settings"),
                icon=":material/terminal:",
                url_path="developer",
            ),
        ]
    # A top bar stays visible when the sidebar is collapsed, as on phones.
    page = st.navigation(pages, position="top")
    # With tracing on, traces name the account by a hash, never by its
    # e-mail address.
    account = account_label(_signed_in_user_id())
    with tracing_scope(account):
        _render_guide_helper(page.url_path)
    render_memory()
    usage_panel = st.sidebar.empty()
    _show_usage(usage_panel, in_developer_mode)
    try:
        with tracing_scope(account):
            page.run()
    finally:
        # Show what the page just used, also when it stops or reruns.
        if usage_tracker().pending():
            _show_usage(usage_panel, in_developer_mode)


def _show_usage(panel, in_developer_mode: bool) -> None:
    """Record what the AI model used; show it in developer mode."""
    if in_developer_mode:
        render_usage(panel)
    else:
        # Counted for the daily figures all the same.
        save_usage()


def _openrouter_api_key() -> str | None:
    api_key = os.getenv("OPENROUTER_API_KEY")
    # `.env.example` ships a placeholder; an unedited copy is not a key.
    if not api_key or API_KEY_PLACEHOLDER in api_key:
        return None
    return api_key


def _embedding_model() -> str:
    return os.getenv("OPENROUTER_EMBEDDING_MODEL", "openai/text-embedding-3-small")


def _chat_model(api_key: str) -> ChatOpenAI:
    # The model and how it writes are developer settings, the same for
    # every account.
    settings = load_settings()
    return create_chat_model(
        api_key,
        chat_model_id(settings),
        settings=settings.model_settings,
        # Every call of the model is counted: tokens and cost.
        # With tracing on, it is also recorded in Langfuse.
        callbacks=[usage_tracker(), *tracing_callbacks()],
    )


def _render_guide_helper(page: str) -> None:
    """The guide in the sidebar of every page but the Help page itself."""
    if page == "help":
        return
    api_key = _openrouter_api_key()
    embedding_model = _embedding_model()
    render_guide_helper(
        _chat_model(api_key) if api_key else None,
        create_embeddings_model(api_key, embedding_model) if api_key else None,
        embedding_model,
        # The first page has no address of its own.
        page or "documents",
    )


def _render_help_page() -> None:
    api_key = _openrouter_api_key()
    embedding_model = _embedding_model()
    render_help_page(
        _chat_model(api_key) if api_key else None,
        create_embeddings_model(api_key, embedding_model) if api_key else None,
        embedding_model,
    )


def _render_tax_page() -> None:
    api_key = _openrouter_api_key()
    render_tax_page(_chat_model(api_key) if api_key else None)


def _render_key_data_page() -> None:
    api_key = _openrouter_api_key()
    render_key_data_page(_chat_model(api_key) if api_key else None)


def _render_form_page() -> None:
    api_key = _openrouter_api_key()
    embedding_model = _embedding_model()
    render_form_page(
        _chat_model(api_key) if api_key else None,
        create_embeddings_model(api_key, embedding_model) if api_key else None,
        embedding_model,
    )


def _render_analytics_page() -> None:
    api_key = _openrouter_api_key()
    embedding_model = _embedding_model()
    render_analytics_page(
        api_key,
        embedding_model,
        chat_model_id(load_settings()),
    )


def _render_documents_page() -> None:
    api_key = _openrouter_api_key()
    embedding_model = _embedding_model()
    render_documents_page(
        _chat_model(api_key) if api_key else None,
        create_embeddings_model(api_key, embedding_model) if api_key else None,
        embedding_model,
    )
