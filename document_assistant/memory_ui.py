"""The memory in the sidebar: what the assistant remembers, to check and delete."""

import streamlit as st

from document_assistant import database
from document_assistant.app_log import log_error
from document_assistant.document_store import NotSignedInError
from document_assistant.i18n import t
from document_assistant.memory_store import (
    MAX_MEMORIES,
    MAX_MEMORY_CHARACTERS,
    MemoryRejected,
    add_memory,
    delete_all_memories,
    delete_memory,
    list_memories,
)
from document_assistant.prompt_injection import BLOCKED_QUESTION_MESSAGE, find_injection

NEW_MEMORY_KEY = "memory_new"
# Set by a callback, shown once on the next run.
NOTICE_KEY = "memory_notice"


def _delete(key: str) -> None:
    try:
        delete_memory(key)
    except database.Error as error:
        st.session_state[NOTICE_KEY] = t("Could not update the memory: {error}", error=error)


def _delete_all() -> None:
    try:
        delete_all_memories()
    except database.Error as error:
        st.session_state[NOTICE_KEY] = t("Could not update the memory: {error}", error=error)


def _add() -> None:
    text = (st.session_state.get(NEW_MEMORY_KEY) or "").strip()
    if not text:
        return
    if find_injection(text):
        st.session_state[NOTICE_KEY] = t(BLOCKED_QUESTION_MESSAGE)
        return
    try:
        add_memory(text)
    except MemoryRejected:
        # Only a full memory is left: length and content were checked above.
        st.session_state[NOTICE_KEY] = t(
            "The memory is full ({count} entries). Delete one first.", count=MAX_MEMORIES
        )
        return
    except database.Error as error:
        st.session_state[NOTICE_KEY] = t("Could not update the memory: {error}", error=error)
        return
    st.session_state[NEW_MEMORY_KEY] = ""


def render_memory() -> None:
    """The sidebar panel of the long-term memory."""
    try:
        memories = list_memories()
    except (database.Error, NotSignedInError) as error:
        log_error("memory", error)
        return
    label = (
        t("Memory ({count})", count=len(memories)) if memories else t("Memory")
    )
    # The key keeps the panel open when the count in its label changes.
    with st.sidebar.expander(label, key="memory_panel", icon=":material/psychology:"):
        st.caption(
            t(
                "What the assistant remembers about you across conversations. "
                "It suggests an entry when you tell it something lasting, and "
                "saves it only after you agree. Entries are stored encrypted on "
                "this computer and reach the AI model masked."
            )
        )
        if notice := st.session_state.pop(NOTICE_KEY, None):
            st.warning(notice)
        if not memories:
            st.caption(
                t(
                    "Nothing yet. Tell the chat, for example, “Remember that I "
                    "rent my flat”, or add an entry here."
                )
            )
        for memory in memories:
            text_column, button_column = st.columns([5, 1], vertical_alignment="center")
            text_column.markdown(memory.text)
            button_column.button(
                "",
                key=f"memory_delete_{memory.key}",
                icon=":material/delete:",
                help=t("Forget this"),
                on_click=_delete,
                args=(memory.key,),
                type="tertiary",
            )
        st.text_input(
            t("Add something to remember"),
            key=NEW_MEMORY_KEY,
            max_chars=MAX_MEMORY_CHARACTERS,
            placeholder=t("For example: I rent my flat."),
            on_change=_add,
        )
        if memories:
            st.button(
                t("Forget everything"),
                on_click=_delete_all,
                icon=":material/delete_sweep:",
                width="stretch",
            )
