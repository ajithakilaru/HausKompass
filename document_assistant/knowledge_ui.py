from itertools import groupby

import streamlit as st

from document_assistant.i18n import current_language, t
from document_assistant.knowledge_base import load_knowledge_sections


def render_knowledge_page() -> None:
    st.title(t("Reference notes"))
    st.caption(
        t(
            "The chat looks up these notes when you ask about your rights, "
            "notice periods, or options."
        )
        + " "
        # Said to the reader; the chat tool sends the model the same notice about "the user".
        + t(
            "General information on German rules as of 2026, not legal advice. "
            "Your contract or letter can set different terms."
        )
    )
    if current_language() != "en":
        st.caption(
            t(
                "The notes are written in English; the chat answers from them in "
                "your language."
            )
        )
    try:
        sections = load_knowledge_sections()
    except (OSError, ValueError) as error:
        st.error(t("Could not load the reference notes: {error}", error=error))
        return
    if not sections:
        st.info(t("No reference notes found in the knowledge_base folder."))
        return
    for topic, topic_sections in groupby(sections, key=lambda section: section.topic):
        st.subheader(topic)
        for section in topic_sections:
            with st.expander(section.title):
                st.markdown(section.body)
