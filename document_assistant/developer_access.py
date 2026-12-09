"""User mode and developer mode, and who may switch.

The app has two faces. User mode shows what someone needs to deal with
their letters: documents, the chat with its sources and warnings, the
calendar, forms, tax, conversations, help. Developer mode adds what
explains and tunes the machine: Analytics, Tools, Workflow, the Developer
settings, the answer graph, tokens and cost, and how each answer was
found. Everyone starts in user mode; a developer switches in the sidebar.

Developers are named in `.env`, like the accounts that may use the app:
e-mail addresses separated by commas, "@example.org" for a whole domain,
and the word "demo" for the demo account without sign-in. Without the
line, nobody is a developer and the app runs with the settings from `.env`.
"""

import os
import re

import streamlit as st

from document_assistant.i18n import t

DEVELOPER_VARIABLE = "HAUSKOMPASS_DEVELOPER_EMAILS"
# Lets the demo account in; only sensible on your own computer.
DEMO_ENTRY = "demo"
# Session state key of the switch in the sidebar.
MODE_KEY = "developer_mode"


def account_entries(value: str) -> list[str]:
    """E-mail addresses and domains from a setting, in lower case."""
    return [entry.lower() for entry in re.split(r"[,;\s]+", value) if entry]


def email_matches(email: str | None, entries: list[str]) -> bool:
    """Whether an address is listed, as itself or by its "@domain"."""
    email = (email or "").strip().lower()
    return bool(email) and any(
        email.endswith(entry) if entry.startswith("@") else email == entry
        for entry in entries
    )


def developer_accounts() -> list[str]:
    return account_entries(os.getenv(DEVELOPER_VARIABLE, ""))


def is_developer() -> bool:
    """Whether the account in this session may change the developer settings.

    Decided on the server from the sign-in, on every run, so hiding the
    page is not what keeps others out.
    """
    entries = developer_accounts()
    if not entries:
        return False
    if not st.user.get("is_logged_in", False):
        # Without sign-in only the demo account gets past the first page.
        return DEMO_ENTRY in entries
    # An address the provider has not confirmed proves nothing.
    if st.user.get("email_verified") is False:
        return False
    email = st.user.get("email")
    return email_matches(
        email if isinstance(email, str) else None, [entry for entry in entries if entry != DEMO_ENTRY]
    )


def developer_mode() -> bool:
    """Whether the technical and analytical parts of the app are shown.

    Only a developer can be in developer mode, and only after switching it
    on: the switch of someone else would change nothing.
    """
    return bool(st.session_state.get(MODE_KEY, False)) and is_developer()


def render_mode_switch() -> None:
    """The switch between user mode and developer mode, for developers only."""
    if not is_developer():
        return
    st.sidebar.toggle(
        t("Developer mode"),
        key=MODE_KEY,
        help=t(
            "Off: the app as its users see it. On: also Analytics, Tools, "
            "Workflow, and the Developer settings, the answer graph, tokens "
            "and cost, and how each answer was found."
        ),
    )
