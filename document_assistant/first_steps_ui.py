"""First steps for a new account, ticked off as the user takes them.

The list is on the Documents page until all its steps are done. What counts
as done is read from the account's own data, so it is right after a restart
and on another device.
"""

from collections.abc import Callable
from dataclasses import dataclass

import streamlit as st

from document_assistant import database
from document_assistant.calendar_store import list_calendar_events
from document_assistant.conversation_store import list_conversations
from document_assistant.document_store import list_documents
from document_assistant.i18n import t


@dataclass(frozen=True)
class FirstStep:
    label: str
    how: str
    is_done: Callable[[], bool]


FIRST_STEPS = (
    FirstStep(
        "Save a letter",
        "Choose a PDF or a photo below, read what the app found, and choose "
        "“Yes, save it” under the summary.",
        lambda: bool(list_documents()),
    ),
    FirstStep(
        "Put a deadline in your calendar",
        "Under “Add deadlines to your calendar”, keep a deadline ticked and "
        "press the button below it.",
        lambda: bool(list_calendar_events()),
    ),
    FirstStep(
        "Ask a question",
        "Type a question into the chat at the bottom of the page, or click "
        "one of the examples.",
        lambda: bool(list_conversations()),
    ),
)


def render_first_steps() -> None:
    """Show the steps that are still open; nothing once all are done."""
    try:
        done = [step.is_done() for step in FIRST_STEPS]
    except database.Error:
        # The page reports a library that cannot be opened further down.
        return
    if all(done):
        return
    with st.expander(
        t("First steps ({done} of {total} done)", done=sum(done), total=len(done)),
        expanded=True,
        icon=":material/flag:",
    ):
        for step, step_done in zip(FIRST_STEPS, done):
            if step_done:
                st.markdown(f":material/check_circle: ~~{t(step.label)}~~")
            else:
                st.markdown(
                    f":material/radio_button_unchecked: **{t(step.label)}**  \n"
                    f"{t(step.how)}"
                )
        st.caption(
            t(
                "Not sure how something works? Open “Ask the guide” in the "
                "sidebar and ask."
            )
        )
