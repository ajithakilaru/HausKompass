"""Tokens and cost in the sidebar: the last request, this session, today."""

from datetime import date

import streamlit as st

from document_assistant import database
from document_assistant.app_log import log_error
from document_assistant.document_store import NotSignedInError
from document_assistant.i18n import t
from document_assistant.observability import new_tracing_handler
from document_assistant.token_usage import (
    KIND_LABELS,
    Usage,
    UsageTracker,
    markdown_cost,
    record_model_calls,
    total,
    usage_of,
    usage_records,
)

TRACKER_KEY = "usage_tracker"
SESSION_USAGE_KEY = "session_usage"
# (kind of work, usage) of the request saved last.
LAST_USAGE_KEY = "last_usage"
# Observability: the Langfuse handler of this browser session.
TRACING_KEY = "tracing_handler"


def usage_tracker() -> UsageTracker:
    """The tracker of this browser session; attach it to every chat model."""
    if TRACKER_KEY not in st.session_state:
        st.session_state[TRACKER_KEY] = UsageTracker()
    return st.session_state[TRACKER_KEY]


def tracing_callbacks() -> list:
    """The Langfuse handler of this browser session, in a list; empty when
    tracing is off. Attach it to every chat model, next to the tracker.
    """
    if TRACING_KEY not in st.session_state:
        st.session_state[TRACING_KEY] = new_tracing_handler()
    handler = st.session_state[TRACING_KEY]
    return [handler] if handler is not None else []


def save_usage() -> bool:
    """Save the model calls made since the last save; True if there were any."""
    calls = usage_tracker().take()
    if not calls:
        return False
    used = usage_of(calls)
    st.session_state[LAST_USAGE_KEY] = (calls[-1].kind, used)
    st.session_state[SESSION_USAGE_KEY] = (
        st.session_state.get(SESSION_USAGE_KEY, Usage()) + used
    )
    try:
        record_model_calls(calls)
    except (database.Error, NotSignedInError) as error:
        # Bookkeeping must not stop the app.
        log_error("Token usage", error)
    return True


def usage_text(usage: Usage) -> str:
    """Tokens and cost in a few words, e.g. "1,950 tokens · $0.0009"."""
    return t(
        "{tokens} tokens · {cost}",
        tokens=f"{usage.tokens:,}",
        cost=markdown_cost(usage.cost),
    )


def render_usage(panel) -> None:
    """Fill the sidebar panel with what the AI model used and what it cost."""
    save_usage()
    try:
        today = total(record.usage for record in usage_records(date.today()))
    except (database.Error, NotSignedInError) as error:
        log_error("Token usage", error)
        today = None
    lines = []
    if last := st.session_state.get(LAST_USAGE_KEY):
        kind, used = last
        lines.append(
            t(
                "Last request ({kind}): {usage}",
                kind=t(KIND_LABELS.get(kind, kind)),
                usage=usage_text(used),
            )
        )
    lines.append(
        t(
            "This session: {usage}",
            usage=usage_text(st.session_state.get(SESSION_USAGE_KEY, Usage())),
        )
    )
    if today is not None:
        lines.append(t("Today: {usage}", usage=usage_text(today)))
    with panel.container():
        st.markdown(
            f":material/payments: **{t('Tokens and cost')}**",
            help=t(
                "What the AI model read and wrote for you, counted in tokens "
                "(a token is about three quarters of a word), and what "
                "OpenRouter charged for it in US dollars. Every call to the "
                "model counts: answers, summaries, document details, forms, "
                "tax scans, and the guide. The Analytics page shows more."
            ),
        )
        # Two spaces before the line break keep each figure on its own line.
        st.caption("  \n".join(lines))
        if today is not None and today.calls_without_cost:
            st.caption(
                t(
                    "The cost of {count} call(s) was not reported and is "
                    "missing from the sum.",
                    count=today.calls_without_cost,
                )
            )
