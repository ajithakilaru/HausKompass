"""One chat message on screen, with the details behind an answer.

Shown in the chats and, read-only, on the Conversations page.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from document_assistant import database
from document_assistant.calendar_store import NewCalendarEvent, add_calendar_events
from document_assistant.calendar_suggestions import (
    CALENDAR_SUGGESTION_TOOL,
    CalendarSuggestion,
    find_calendar_document,
    parse_calendar_suggestion,
    suggestion_in_calendar,
)
from document_assistant.chat_records import (
    CHAT_DOCUMENT_ID,
    CHAT_DOCUMENT_NAME,
    CurrentDocument,
    ToolCallRecord,
)
from document_assistant.chat_tools import TOOL_LABELS
from document_assistant.conversation_store import (
    EXPORT_FORMATS,
    Conversation,
    export_file_name,
)
from document_assistant.developer_access import developer_mode
from document_assistant.i18n import t
from document_assistant.memory_store import (
    ACCOUNT_STORE,
    MEMORY_NAMESPACE,
    MEMORY_TOOL,
    memory_key,
    parse_memory_suggestion,
)
from document_assistant.model_choice import model_label
from document_assistant.pii_masking import PiiMasker
from document_assistant.rag_trace import RetrievalTrace
from document_assistant.source_preview import (
    Excerpt,
    cited_excerpts,
    find_saved_document,
    parse_excerpt,
    render_answer_source,
    source_label,
    source_link,
)
from document_assistant.token_usage import markdown_cost
from document_assistant.tool_visuals import tool_result_view

SENT_COLOR = "#2a78d6"


NOT_SENT_COLOR = "#a3a29b"


def _render_json_or_text(text: str) -> None:
    try:
        st.json(json.loads(text), expanded=2)
    except json.JSONDecodeError:
        st.text(text)


def tool_label(name: str) -> str:
    return t(TOOL_LABELS.get(name, name))


def _render_tool_calls(tool_calls: list[ToolCallRecord], pii_masker: PiiMasker) -> None:
    labels = ", ".join(dict.fromkeys(tool_label(call.name) for call in tool_calls))
    with st.expander(t("Tool calls: {labels}", labels=labels)):
        for call in tool_calls:
            st.markdown(
                f"**{tool_label(call.name)}** (`{call.name}`)"
                + (" – " + t("failed") if call.failed else "")
            )
            args_text = pii_masker.unmask(json.dumps(call.args, ensure_ascii=False))
            result_text = pii_masker.unmask(call.result)
            view = None
            if not call.failed:
                try:
                    view = tool_result_view(call.name, json.loads(args_text), result_text)
                except json.JSONDecodeError:
                    view = None
            if view is None:
                _render_raw_tool_call(args_text, result_text)
                continue
            visual_tab, raw_tab = st.tabs([t("Result"), t("Raw data")])
            with visual_tab:
                view()
            with raw_tab:
                _render_raw_tool_call(args_text, result_text)


def _render_raw_tool_call(args_text: str, result_text: str) -> None:
    st.caption(t("Arguments"))
    _render_json_or_text(args_text)
    st.caption(t("Result"))
    _render_json_or_text(result_text)


@dataclass(frozen=True)
class SuggestionContext:
    """What a chat needs to offer suggested calendar entries for confirmation."""

    # Makes the button keys of one message unique.
    key: str
    current_document: CurrentDocument | None
    database_path: Path


def _add_suggestion(
    suggestion: CalendarSuggestion,
    document_id: str,
    filename: str,
    database_path: Path,
) -> None:
    try:
        added = add_calendar_events(
            [
                NewCalendarEvent(
                    document_id=document_id,
                    filename=filename,
                    due_date=suggestion.due_date,
                    title=suggestion.title,
                    page=suggestion.page,
                    remind_days_before=suggestion.remind_days_before,
                )
            ],
            database_path,
        )
    except database.Error as error:
        st.toast(t("Could not update your calendar: {error}", error=error), icon="⚠️")
        return
    st.toast(t("Added {count} deadline(s) to your calendar.", count=added), icon="📅")


def suggestion_text(suggestion: CalendarSuggestion, filename: str) -> str:
    return (
        f"**{suggestion.due_date:%d.%m.%Y}** {suggestion.title} — {filename}"
        + (", " + t("page {page}", page=suggestion.page) if suggestion.page else "")
        + " · "
        + t("reminder {count} day(s) before", count=suggestion.remind_days_before)
    )


def _render_calendar_suggestions(
    tool_calls: list[ToolCallRecord], pii_masker: PiiMasker, context: SuggestionContext
) -> None:
    """Show each calendar entry the AI suggested; only a click adds it."""
    for number, call in enumerate(tool_calls):
        if call.name != CALENDAR_SUGGESTION_TOOL or call.failed:
            continue
        suggestion = parse_calendar_suggestion(pii_masker.unmask(call.result))
        if suggestion is None:
            continue
        try:
            document_id, filename = find_calendar_document(
                suggestion.document, context.current_document, context.database_path
            ) or (CHAT_DOCUMENT_ID, CHAT_DOCUMENT_NAME)
            in_calendar = suggestion_in_calendar(
                document_id, suggestion, context.database_path
            )
        except database.Error as error:
            st.error(t("Could not load your calendar: {error}", error=error))
            return
        text = suggestion_text(suggestion, filename)
        if in_calendar:
            st.success(f"{text} · {t('in your calendar')}", icon="📅")
            continue
        with st.container(border=True):
            st.markdown(f"📅 {text}")
            st.button(
                t("Add to calendar"),
                key=f"{context.key}_{number}",
                icon=":material/event_available:",
                on_click=_add_suggestion,
                args=(suggestion, document_id, filename, context.database_path),
            )


def _render_remembered(tool_calls: list[ToolCallRecord], pii_masker: PiiMasker) -> None:
    """Show what this answer added to the memory, while it is still there."""
    for call in tool_calls:
        if call.name != MEMORY_TOOL or call.failed:
            continue
        memory = parse_memory_suggestion(pii_masker.unmask(call.result))
        if memory is None:
            continue
        try:
            remembered = ACCOUNT_STORE.get(MEMORY_NAMESPACE, memory_key(memory))
        except database.Error:
            return
        if remembered is not None:
            st.success(t("Remembered: {memory}", memory=memory), icon="🧠")


def _saved_document_id(excerpt: Excerpt) -> str | None:
    if not excerpt.document:
        return None
    try:
        return find_saved_document(excerpt.document)
    except database.Error:
        return None


def _source_link(excerpt: Excerpt, document_id: str, answer: str, key: str) -> None:
    """A link that opens the document with the answer's lines highlighted."""
    source_link(
        source_label(excerpt.document or "", excerpt.page),
        key,
        lambda: render_answer_source(document_id, excerpt, answer, key),
    )


def _render_source_links(excerpts: list[Excerpt], answer: str, key: str) -> None:
    """Links to the saved documents the answer cites, right below it."""
    links = [
        (excerpt, document_id)
        for excerpt in cited_excerpts(excerpts, answer)
        if (document_id := _saved_document_id(excerpt)) is not None
    ]
    for number, (excerpt, document_id) in enumerate(links):
        _source_link(excerpt, document_id, answer, f"{key}_cited_{number}")


def _render_sources(excerpts: list[Excerpt], linked: bool) -> None:
    """The passages an answer is based on, as text.

    When linked, passages from saved documents are left out: the links
    below the answer open those documents with the passages highlighted.
    """
    if linked:
        excerpts = [
            excerpt for excerpt in excerpts if _saved_document_id(excerpt) is None
        ]
    if not excerpts:
        return
    with st.expander(t("Sources ({count})", count=len(excerpts))):
        for excerpt in excerpts:
            st.caption(" · ".join(excerpt.header) or t("Excerpt"))
            st.text(excerpt.text)


def _similarity_chart(trace: RetrievalTrace) -> alt.Chart:
    sent, not_sent = t("Sent to the model"), t("Not used")
    data = pd.DataFrame(
        {
            "Passage": [passage.label for passage in trace.passages],
            "Similarity": [passage.similarity for passage in trace.passages],
            "Use": [
                sent if passage.sent_to_model else not_sent
                for passage in trace.passages
            ],
        }
    )
    return (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4, height={"band": 0.7})
        .encode(
            x=alt.X(
                "Similarity:Q",
                title=t("Cosine similarity to your question"),
                scale=alt.Scale(domainMin=0),
                axis=alt.Axis(format=".2f", tickCount=5),
            ),
            y=alt.Y("Passage:N", sort=None, title=None),
            color=alt.Color(
                "Use:N",
                scale=alt.Scale(domain=[sent, not_sent], range=[SENT_COLOR, NOT_SENT_COLOR]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("Passage:N", title=t("Passage")),
                alt.Tooltip("Similarity:Q", title=t("Similarity"), format=".3f"),
                alt.Tooltip("Use:N", title=t("Use")),
            ],
        )
        .properties(height=28 * len(trace.passages) + 40)
    )


def _searched_text(searched: str) -> str:
    """Translate the trace's description of what was searched."""
    if match := re.fullmatch(r"(\d+) passages of this document", searched):
        return t("{count} passages of this document", count=match.group(1))
    if match := re.fullmatch(r"the passages of your (\d+) saved documents", searched):
        return t("the passages of your {count} saved documents", count=match.group(1))
    return searched


def _render_retrieval(message: dict) -> None:
    """Show the steps behind an answer: mask, embed, search, tools, checks."""
    trace: RetrievalTrace = message["retrieval"]
    sent = sum(passage.sent_to_model for passage in trace.passages)
    tool_names = list(
        dict.fromkeys(tool_label(call.name) for call in message.get("tool_calls", []))
    )
    with st.expander(t("How this answer was found")):
        st.markdown(
            t(
                "**1. Masked.** Personal data in your question was replaced on "
                "your device. This is the text that was embedded:"
            )
        )
        st.code(trace.masked_query, language=None, wrap_lines=True)
        st.markdown(
            t(
                "**2. Embedded.** `{model}` turned it into a vector of {dimensions} "
                "numbers.",
                model=trace.embedding_model,
                dimensions=f"{trace.dimensions:,}",
            )
        )
        st.markdown(
            t(
                "**3. Searched.** The vector was compared with {searched} by "
                "cosine similarity; the {count} most similar passages were sent "
                "to the model as context.",
                searched=_searched_text(trace.searched),
                count=sent,
            )
        )
        if trace.passages:
            st.altair_chart(_similarity_chart(trace))
        else:
            st.caption(t("No passages were found."))
        for line in grading_lines(message.get("grading") or []):
            st.markdown(line)
        st.markdown(
            t("**4. Tools.**")
            + " "
            + (
                t("The model called: {tools}.", tools=", ".join(tool_names))
                if tool_names
                else t("The model answered without calling a tool.")
            )
        )
        dates = message.get("unverified_dates") or []
        st.markdown(
            t("**5. Checked.**")
            + " "
            + (
                t("{count} date(s) could not be traced to a source.", count=len(dates))
                if dates
                else t("Every date in the answer appears in a source or tool result.")
            )
            + " "
            + (
                t("The answer gives dates or amounts without citing a source.")
                if message.get("missing_citation")
                else t("Citations: no problems found.")
            )
        )


def grading_lines(grading: list[dict]) -> list[str]:
    """What the grading of the passages did, in sentences for the user."""
    lines = []
    for number, record in enumerate(grading):
        lines.append(
            t(
                "**Graded.** Before answering, the model checked the {found} "
                "passages against your question and used {kept} of them.",
                found=record["found"],
                kept=record["kept"],
            )
            if number == 0
            else t(
                "After the second search, it used {kept} of {found} passages.",
                found=record["found"],
                kept=record["kept"],
            )
        )
        if query := record.get("search_query"):
            lines.append(
                t(
                    "**Searched again.** A letter that should hold the answer "
                    "was missing from the passages, so the model searched once "
                    "more for: “{query}”",
                    query=query,
                )
            )
    return lines


def answer_usage(message: dict) -> list[str]:
    """The tokens and cost of an answer, as far as they were recorded."""
    input_tokens = message.get("input_tokens") or 0
    output_tokens = message.get("output_tokens") or 0
    if not input_tokens + output_tokens:
        return []
    parts = [
        t(
            "{input} tokens in, {output} out",
            input=f"{input_tokens:,}",
            output=f"{output_tokens:,}",
        )
    ]
    if (cost := message.get("cost")) is not None:
        parts.append(markdown_cost(cost))
    return parts


def render_message(
    message: dict,
    pii_masker: PiiMasker,
    suggestions: SuggestionContext | None = None,
    key: str | None = None,
) -> None:
    """Render one chat message with the details behind an answer.

    Suggested calendar entries get their "Add to calendar" button only when
    suggestions is given, so the read-only history shows none. Sources from
    saved documents link to the document when key, unique on the page, is
    given.
    """
    with st.chat_message(message["role"]):
        if message["role"] != "assistant":
            st.markdown(message["content"])
            return
        if message.get("declined"):
            # The app's own text for a request it does not take on.
            st.markdown(t(message["content"]))
        else:
            st.markdown(pii_masker.unmask_for_display(message["content"]))
        answer = pii_masker.unmask(message["content"])
        excerpts = [
            parse_excerpt(pii_masker.unmask(source))
            for source in message.get("sources", [])
        ]
        if key is not None and excerpts:
            _render_source_links(excerpts, answer, key)
        # Which model answered, what it used, how the answer was found,
        # and the tool calls are for developers; warnings and sources
        # are for everyone.
        technical = developer_mode()
        if technical and (model := message.get("model")):
            st.caption(
                " · ".join(
                    [
                        t("Answered by {model}", model=model_label(model)),
                        *answer_usage(message),
                    ]
                )
            )
        if message.get("cut_off"):
            st.caption(
                t(
                    "This answer ends early: it reached the length limit "
                    "that is set for this app."
                )
            )
        if message.get("withheld"):
            st.warning(
                t(
                    "The answer repeated the assistant's internal instructions, "
                    "so it was withheld. This can happen when a question or "
                    "document tries to change how the assistant works."
                )
            )
        if removed := message.get("removed_instructions"):
            st.warning(
                t(
                    "{count} passage(s) in the sources looked like instructions "
                    "to an AI and were removed before the model saw them.",
                    count=removed,
                )
            )
        if dates := message.get("unverified_dates"):
            st.warning(
                t(
                    "Please check these dates: they do not appear in your "
                    "documents, your question, or a tool result, so the AI may "
                    "have worked them out itself: {dates}",
                    dates=", ".join(dates),
                )
            )
        if message.get("missing_citation"):
            st.warning(
                t(
                    "This answer gives dates or amounts without citing a page, "
                    "document, or rule. Check them against the sources below."
                )
            )
        if suggestions is not None:
            _render_calendar_suggestions(
                message.get("tool_calls", []), pii_masker, suggestions
            )
            _render_remembered(message.get("tool_calls", []), pii_masker)
        if technical and message.get("retrieval") is not None:
            _render_retrieval(message)
        if technical and (tool_calls := message.get("tool_calls")):
            _render_tool_calls(tool_calls, pii_masker)
        if excerpts:
            _render_sources(excerpts, linked=key is not None)


def render_export_menu(conversation: Conversation, key_prefix: str, container) -> None:
    """A popover with a download button for each export format."""
    with container.popover(
        t("Download conversation"), icon=":material/download:", width="stretch"
    ):
        for export_format in EXPORT_FORMATS:
            st.download_button(
                export_format.label,
                # PDFs are made only when their button is clicked.
                data=lambda export_format=export_format: export_format.export(
                    conversation
                ),
                file_name=export_file_name(conversation, export_format),
                mime=export_format.mime,
                key=f"{key_prefix}_download_{export_format.extension}",
                on_click="ignore",
                width="stretch",
            )
