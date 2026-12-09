"""The Profile & inbox page of a business workspace: the inbox and the business profile, a tab each.

The two belong together: the inbox tells incoming from outgoing documents
by comparing their parties with the profile. The page opens on the inbox,
or on the profile while none is saved. Only the open tab is drawn, so the
profile does not wait for the inbox to be read, and the other way round.
"""

from collections.abc import Callable

import streamlit as st
from langchain_openai import OpenAIEmbeddings

from document_assistant import database
from document_assistant.business_inbox_ui import render_business_inbox
from document_assistant.business_profile import load_profile
from document_assistant.business_profile_ui import render_business_profile_page
from document_assistant.i18n import t

TAB_KEY = "business_home_tab"


def render_profile_and_inbox(
    user_id: str, embeddings: Callable[[], OpenAIEmbeddings | None], embedding_model: str
) -> None:
    """embeddings makes the model for the search of the inbox, only when the inbox is open."""
    st.title(t("Profile & inbox"))
    try:
        has_profile = load_profile() is not None
    except database.Error:
        # The profile tab says so.
        has_profile = False
    inbox, profile = t("Inbox"), t("Business profile")
    inbox_tab, profile_tab = st.tabs(
        [inbox, profile], default=inbox if has_profile else profile, key=TAB_KEY, on_change="rerun"
    )
    if inbox_tab.open:
        with inbox_tab:
            render_business_inbox(embeddings(), embedding_model, title=False)
    if profile_tab.open:
        with profile_tab:
            render_business_profile_page(user_id, title=False)
