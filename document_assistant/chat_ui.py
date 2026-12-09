import dataclasses
import json
import re
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import streamlit as st
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from streamlit.delta_generator import DeltaGenerator

from document_assistant import database
from document_assistant.ai_errors import MODEL_ERRORS, ai_error_message
from document_assistant.ai_events import ANSWER_FAILED, note_event
from document_assistant.answer_drafts import DraftCallback
from document_assistant.app_log import log_error
from document_assistant.calendar_store import NewCalendarEvent, add_calendar_events
from document_assistant.calendar_suggestions import (
    find_calendar_document,
    parse_calendar_suggestion,
)
from document_assistant.chat_graph import (
    PendingConfirmation,
    Resume,
    StepCallback,
    discard_pending,
)
from document_assistant.chat_message_ui import (
    SuggestionContext,
    render_export_menu,
    render_message,
    suggestion_text,
    tool_label,
)
from document_assistant.chat_records import (
    CHAT_DOCUMENT_ID,
    CHAT_DOCUMENT_NAME,
    ChatAnswer,
    CurrentDocument,
)
from document_assistant.conversation_store import (
    get_conversation,
    save_conversation,
)
from document_assistant.developer_access import developer_mode
from document_assistant.document_store import DATABASE_PATH
from document_assistant.graph_ui import render_graph_panel
from document_assistant.i18n import current_language, t
from document_assistant.memory_store import parse_memory_suggestion
from document_assistant.observability import WorkTrace, answer_scores, trace_work
from document_assistant.paused_answers import (
    PausedChat,
    delete_paused_chat,
    load_paused_chat,
    save_paused_chat,
)
from document_assistant.pdf_reader import PdfDocumentError
from document_assistant.pii_masking import PiiMasker
from document_assistant.prompt_injection import BLOCKED_QUESTION_MESSAGE, find_injection
from document_assistant.session_threads import carry_session
from document_assistant.usage_limit import use_ai_requests

# Long enough for a detailed question; longer pastes belong in an upload.
CHAT_MAX_CHARACTERS = 2000
# Sent, translated, by the "Review my insurance" button.
INSURANCE_REVIEW_QUESTION = (
    "Review my insurance: which policies do I have, what important cover "
    "might be missing, and where can I compare offers for new insurance?"
)

# An answer is written out word by word: this long per word, and a long
# answer in this many seconds at most.
WORD_SECONDS = 0.03
ANSWER_SECONDS = 1.5

# Earlier messages sent with a question. Older ones are left out, so a long
# conversation does not grow slower and dearer with every question.
CHAT_HISTORY_MESSAGES = 12

# Answers a question from the masked history and the retrieval query, and
# reports the tools the model calls while it works. The answer may pause for
# the user's decision about a calendar entry; the decision is passed back as
# the fourth argument to continue it. The last is told the draft of the
# answer while the model writes it (answer_drafts.py).
AnswerFunction = Callable[
    [list[BaseMessage], str, StepCallback, Resume | None, DraftCallback],
    ChatAnswer | PendingConfirmation,
]


@dataclass(frozen=True)
class ChatSession:
    """Where a chat keeps its conversation, for history and export."""

    # Session state key holding the current conversation ID.
    conversation_key: str
    kind: str
    context: str
    database_path: Path = DATABASE_PATH
    # Whether a question that waits for the user's decision is brought back
    # in a new session, for example after a restart. Only for a chat that
    # needs nothing but the account's data: a chat about an upload cannot
    # go on without the upload.
    restorable: bool = False

    def conversation_id(self) -> str:
        return st.session_state.setdefault(self.conversation_key, uuid.uuid4().hex)


def calendar_entry_saver(
    pii_masker: PiiMasker,
    current_document: CurrentDocument | None,
    database_path: Path = DATABASE_PATH,
) -> Callable[[str], bool]:
    """How the answer graph saves an entry the user has just confirmed.

    The returned function takes the masked result of suggest_calendar_entry
    and tells whether a new entry was added.
    """

    def save(result: str) -> bool:
        suggestion = parse_calendar_suggestion(pii_masker.unmask(result))
        if suggestion is None:
            return False
        document_id, filename = find_calendar_document(
            suggestion.document, current_document, database_path
        ) or (CHAT_DOCUMENT_ID, CHAT_DOCUMENT_NAME)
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
        return added > 0

    return save


def _suggestion_label(
    result: str, current_document: CurrentDocument | None, session: "ChatSession"
) -> str | None:
    """How a suggestion of a paused answer is shown; None for one that cannot be read."""
    if memory := parse_memory_suggestion(result):
        return "🧠 " + t("Remember for later conversations: **{memory}**", memory=memory)
    suggestion = parse_calendar_suggestion(result)
    if suggestion is None:
        return None
    try:
        _, filename = find_calendar_document(
            suggestion.document, current_document, session.database_path
        ) or (CHAT_DOCUMENT_ID, CHAT_DOCUMENT_NAME)
    except database.Error:
        filename = suggestion.document or CHAT_DOCUMENT_NAME
    return f"📅 {suggestion_text(suggestion, filename)}"


def _render_pending_confirmation(
    pending: PendingConfirmation,
    pii_masker: PiiMasker,
    current_document: CurrentDocument | None,
    session: "ChatSession",
) -> list[bool] | None:
    """Ask the user about what a paused answer wants to save: calendar
    entries and things to remember.

    Returns one decision per suggestion, in their order (True: save it),
    or None while undecided. With more than one, each can be left out.
    """
    results = [pii_masker.unmask(result) for result in pending.suggestions]
    labels = [_suggestion_label(result, current_document, session) for result in results]
    memories = sum(1 for result in results if parse_memory_suggestion(result))
    entries = len(results) - memories
    shown = [(index, label) for index, label in enumerate(labels) if label is not None]
    choose = len(shown) > 1
    chosen = [True] * len(results)
    with st.chat_message("assistant"):
        for index, label in shown:
            if choose:
                chosen[index] = st.checkbox(label, value=True, key=f"{session.conversation_key}_confirm_item_{index}")
            else:
                st.markdown(label)
        if memories:
            st.caption(
                t(
                    "The assistant will use this in every later conversation. "
                    "You can delete it under “Memory” in the sidebar."
                )
            )
        if choose:
            st.caption(
                t("Clear what should not be saved. The assistant finishes its answer after you decide.")
            )
        elif entries:
            st.caption(t("Check the date. The assistant finishes its answer after you decide."))
        else:
            st.caption(t("The assistant finishes its answer after you decide."))
        add_column, skip_column = st.columns(2)
        if add_column.button(
            t("Save selected")
            if choose
            else t("Remember") if not entries else t("Add to calendar"),
            key=f"{session.conversation_key}_confirm_add",
            type="primary",
            icon=":material/event_available:" if entries else ":material/psychology:",
            width="stretch",
        ):
            return chosen
        if skip_column.button(
            t("Not now"), key=f"{session.conversation_key}_confirm_skip", width="stretch"
        ):
            return [False] * len(results)
    return None


def _unmasked_message(message: dict, pii_masker: PiiMasker) -> dict:
    """A chat message with personal data restored, for history and export."""
    if message["role"] != "assistant":
        return dict(message)

    def unmask_args(args: dict) -> dict:
        try:
            return json.loads(pii_masker.unmask(json.dumps(args, ensure_ascii=False)))
        except json.JSONDecodeError:
            return args

    return message | {
        "content": pii_masker.unmask(message["content"]),
        "tool_calls": [
            dataclasses.replace(
                call,
                args=unmask_args(call.args),
                result=pii_masker.unmask(call.result),
            )
            for call in message.get("tool_calls", [])
        ],
        "sources": [pii_masker.unmask(source) for source in message.get("sources", [])],
    }


def _save(messages: list[dict], pii_masker: PiiMasker, session: ChatSession) -> None:
    try:
        save_conversation(
            session.conversation_id(),
            session.kind,
            session.context,
            [_unmasked_message(message, pii_masker) for message in messages],
            session.database_path,
        )
    except database.Error as error:
        st.warning(
            t("The conversation could not be saved to the history: {error}", error=error)
        )


# Width of the chat and of the answer graph to its right.
CHAT_COLUMNS = [3, 2]
# Height in pixels of the chat window. Older messages scroll inside it, so the
# question box and the answer graph stay in view in a long conversation.
CHAT_WINDOW_HEIGHT = 560


def _suggestion_key(session: ChatSession) -> str:
    """Session state key of the example-question chips."""
    return f"{session.conversation_key}_suggestions"


def _asked_key(session: ChatSession) -> str:
    """Session state key of the example question that was just chosen."""
    return f"{session.conversation_key}_asked"


def _render_suggestions(suggestions: Sequence[str], session: ChatSession) -> None:
    """Offer example questions; a chosen one is asked like a typed question."""

    def ask() -> None:
        # Hand the choice over and clear the chips, so the question is asked
        # once and not again on every later rerun.
        st.session_state[_asked_key(session)] = st.session_state[
            _suggestion_key(session)
        ]
        st.session_state[_suggestion_key(session)] = None

    st.pills(
        t("Try asking"),
        list(suggestions),
        format_func=t,
        key=_suggestion_key(session),
        on_change=ask,
    )


def _path_key(session: ChatSession) -> str:
    """Session state key of the graph path of an answer that is paused."""
    return f"{session.conversation_key}_path"


def _finish_trace(trace: WorkTrace, result: ChatAnswer | PendingConfirmation) -> None:
    """Give a trace its output, and an answer's checks as scores.

    An answer that pauses for the user's decision ends its trace there.
    What follows the decision is a trace of its own, marked as resumed;
    the conversation, as the session, holds the two together.
    """
    if isinstance(result, PendingConfirmation):
        trace.output("Paused: waiting for the user's decision about a suggestion.")
        return
    trace.output(
        result.text,
        model=result.model,
        path=" > ".join(result.path),
        tools=", ".join(call.name for call in result.tool_calls),
        passages=len(result.sources),
        searches=1 + sum(bool(record.get("search_query")) for record in result.grading),
    )
    trace.score(answer_scores(result))


def _pending_key(session: ChatSession) -> str:
    """Session state key of the answer waiting for the user's decision."""
    return f"{session.conversation_key}_pending"


def _keep_paused(
    pending: PendingConfirmation,
    messages: list[dict],
    pii_masker: PiiMasker,
    path: list[str],
    session: ChatSession,
) -> None:
    """Write the paused chat to the account's database, to outlive the session."""
    if not session.restorable:
        return
    try:
        save_paused_chat(
            session.conversation_key,
            PausedChat(pending, session.conversation_id(), messages, pii_masker.state(), path),
            session.database_path,
        )
    except database.Error as error:
        # The answer still waits in memory; it is only lost by a restart.
        log_error("keep paused answer", error)


def _forget_paused(session: ChatSession) -> None:
    """The paused chat was answered or given up: remove its copy."""
    if not session.restorable:
        return
    try:
        delete_paused_chat(session.conversation_key, session.database_path)
    except database.Error as error:
        log_error("forget paused answer", error)


def _restore_paused(messages: list[dict], pii_masker: PiiMasker, session: ChatSession) -> None:
    """In a new session, bring back the question that waited for a decision.

    After a restart, or on another server, the session starts empty. The
    messages, the placeholders, and the paused graph are taken from the
    account's database, and the user is asked to decide as before.
    """
    checked = f"{session.conversation_key}_paused_checked"
    if not session.restorable or st.session_state.get(checked):
        return
    # Once per session: later the session itself knows what waits.
    st.session_state[checked] = True
    if messages or st.session_state.get(_pending_key(session)) is not None:
        return
    try:
        paused = load_paused_chat(session.conversation_key, session.database_path)
    except database.Error as error:
        log_error("restore paused answer", error)
        return
    if paused is None:
        return
    messages[:] = paused.messages
    pii_masker.restore(paused.masker_state)
    st.session_state[session.conversation_key] = paused.conversation_id
    st.session_state[_pending_key(session)] = paused.pending
    st.session_state[_path_key(session)] = paused.path


def _render_conversation_actions(messages: list[dict], session: ChatSession) -> None:
    if not messages:
        return

    def start_new_conversation() -> None:
        messages.clear()
        # An answer still waiting for a decision belongs to the old conversation.
        if pending := st.session_state.pop(_pending_key(session), None):
            discard_pending(pending)
            _forget_paused(session)
        st.session_state.pop(_path_key(session), None)
        st.session_state[session.conversation_key] = uuid.uuid4().hex

    new_column, download_column = st.columns(2)
    new_column.button(
        t("New conversation"),
        key=f"{session.conversation_key}_new",
        icon=":material/add_comment:",
        on_click=start_new_conversation,
        width="stretch",
    )
    try:
        conversation = get_conversation(
            session.conversation_id(), session.database_path
        )
    except database.Error:
        conversation = None
    if conversation is not None:
        render_export_menu(conversation, session.conversation_key, download_column)


def _chat_error_message(error: Exception) -> str:
    if isinstance(error, MODEL_ERRORS):
        return ai_error_message(error)
    if isinstance(error, database.Error):
        return t("Could not read your saved documents or calendar: {error}", error=error)
    if isinstance(error, PdfDocumentError):
        return t("A saved document could not be read: {error}", error=error)
    # Unexpected: show only the kind of error; the details are in the log.
    return t(
        "The answer could not be created ({error}). Please try again.",
        error=type(error).__name__,
    )


def _word_by_word(text: str) -> Iterator[str]:
    """The finished answer in words, for it to be written out as it is read.

    Used when no draft was shown while the model wrote (a model that does
    not stream). The draft is shown only in checked sentences and is marked
    as unchecked, because it can still be sent back or withheld.
    """
    words = re.findall(r"\S+\s*", text)
    pause = min(WORD_SECONDS, ANSWER_SECONDS / max(len(words), 1))
    for word in words:
        yield word
        time.sleep(pause)


def _model_history(messages: list[dict], pii_masker: PiiMasker) -> list[BaseMessage]:
    """The latest messages as sent to the model, with questions masked."""
    recent = messages[-CHAT_HISTORY_MESSAGES:]
    # A history must not open with an answer whose question was cut off.
    while recent and recent[0]["role"] != "user":
        recent = recent[1:]
    return [
        HumanMessage(content=pii_masker.mask(message["content"]))
        if message["role"] == "user"
        else AIMessage(content=message["content"])
        for message in recent
    ]


def render_chat(
    messages: list[dict],
    pii_masker: PiiMasker,
    input_placeholder: str,
    answer: AnswerFunction,
    session: ChatSession,
    prepare_masker: Callable[[], None] = lambda: None,
    current_document: CurrentDocument | None = None,
    suggestions: Sequence[str] = (),
    graph_panel: DeltaGenerator | None = None,
) -> None:
    """The chat, and the answer graph with the path of the last answer.

    graph_panel is an st.empty() the page has already placed; the chat is
    then rendered where it is called. Without it, the chat gets a column on
    the left and the graph one on the right.
    """
    if graph_panel is None and not developer_mode():
        # User mode: no column is kept free for the graph.
        chat_column, panel = st.container(), st.empty()
    elif graph_panel is None:
        chat_column, graph_column = st.columns(CHAT_COLUMNS, gap="large")
        with graph_column:
            panel = st.empty()
    else:
        chat_column, panel = st.container(), graph_panel

    _restore_paused(messages, pii_masker, session)

    def show_path(path: list[str], waiting: str | None = None) -> None:
        # Redrawn in place, also while an answer is being made.
        with panel.container():
            render_graph_panel(path, waiting)

    if st.session_state.get(_pending_key(session)) is not None:
        show_path(st.session_state.get(_path_key(session), []), "confirm")
    else:
        show_path(
            next(
                (
                    message.get("path", [])
                    for message in reversed(messages)
                    if message["role"] == "assistant"
                ),
                [],
            )
        )
    with chat_column:
        render_chat_column(
            messages,
            pii_masker,
            input_placeholder,
            answer,
            session,
            prepare_masker,
            current_document,
            show_path,
            suggestions,
        )


def render_chat_column(
    messages: list[dict],
    pii_masker: PiiMasker,
    input_placeholder: str,
    answer: AnswerFunction,
    session: ChatSession,
    prepare_masker: Callable[[], None],
    current_document: CurrentDocument | None,
    show_path: Callable[..., None],
    suggestions: Sequence[str] = (),
    insurance_button: bool = True,
) -> None:
    # User messages are stored as typed and masked when sent; assistant
    # messages are stored as the model wrote them, with placeholders, and
    # unmasked only for display.
    pending: PendingConfirmation | None = st.session_state.get(_pending_key(session))
    if pending is not None and not (messages and messages[-1]["role"] == "user"):
        # The question it belongs to is gone, for example after a new upload.
        discard_pending(st.session_state.pop(_pending_key(session)))
        _forget_paused(session)
        st.session_state.pop(_path_key(session), None)
        pending = None
        show_path([])

    _render_conversation_actions(messages, session)
    # A conversation is shown in a chat window of fixed height that scrolls to
    # its newest message; an empty one takes no room.
    chat_window = (
        st.container(height=CHAT_WINDOW_HEIGHT, border=True)
        if messages
        else st.container()
    )
    with chat_window:
        for number, message in enumerate(messages):
            render_message(
                message,
                pii_masker,
                SuggestionContext(
                    f"{session.conversation_key}_suggestion_{number}",
                    current_document,
                    session.database_path,
                ),
                key=f"{session.conversation_key}_message_{number}",
            )

    if pending is not None:
        # The answer is paused: first the decision, then the next question.
        st.chat_input(input_placeholder, disabled=True)
        approved = _render_pending_confirmation(
            pending, pii_masker, current_document, session
        )
        if approved is None:
            return
        resume = Resume(pending, approved)
    else:
        resume = None
        if suggestions and not messages:
            _render_suggestions(suggestions, session)
        prompt = st.chat_input(input_placeholder, max_chars=CHAT_MAX_CHARACTERS)
        if asked := st.session_state.pop(_asked_key(session), None):
            prompt = t(asked)
        if insurance_button and st.button(
            t("Review my insurance"),
            key=f"{session.conversation_key}_insurance_review",
            icon=":material/health_and_safety:",
            help=t(
                "Lists the insurance in your saved letters, important cover with "
                "no letter, and where to compare offers. It never recommends "
                "insurers."
            ),
        ):
            prompt = t(INSURANCE_REVIEW_QUESTION)
        prompt = prompt.strip() if prompt else ""
        # chat_input enforces max_chars in the browser; check again here.
        if len(prompt) > CHAT_MAX_CHARACTERS:
            st.warning(
                t(
                    "Please keep questions under {count} characters. To ask about a "
                    "long text, upload it as a document.",
                    count=CHAT_MAX_CHARACTERS,
                )
            )
            return
        if find_injection(prompt):
            st.warning(t(BLOCKED_QUESTION_MESSAGE))
            return
        if not prompt:
            return
        if not use_ai_requests("question", database_path=session.database_path):
            return
        messages.append({"role": "user", "content": prompt})
        with chat_window:
            render_message(messages[-1], pii_masker)

    # Include the previous question so short follow-ups such as "and when is
    # it due?" still retrieve the right passages.
    retrieval_query = "\n".join(
        [message["content"] for message in messages if message["role"] == "user"][-2:]
    )
    # Progress is shown where the answer will appear.
    progress = chat_window.empty()

    # A resumed answer continues the path it took before it paused.
    live_path: list[str] = list(st.session_state.get(_path_key(session), [])) if resume else []

    def show_step(node: str, tool_names: list[str]) -> None:
        if tool_names:
            labels = dict.fromkeys(tool_label(name) for name in tool_names)
            progress.caption(", ".join(labels) + " …")
        live_path.append(node)
        show_path(live_path)

    drafted = False

    def show_draft(draft: str) -> None:
        nonlocal drafted
        if not draft:
            # Taken back: it failed a check.
            progress.empty()
            return
        drafted = True
        with progress.container(), st.chat_message("assistant"):
            st.caption(t("Draft, still being checked …"))
            st.markdown(pii_masker.unmask_for_display(draft))

    with chat_window, st.spinner(t("Looking through your documents...")):
        try:
            prepare_masker()
            history = _model_history(messages, pii_masker)
            # With tracing on, one answer is one trace: the masked question
            # in, the masked answer out, the steps in between.
            with trace_work(
                "answer-question",
                input=str(history[-1].content) if history else None,
                as_type="agent",
                session=session.conversation_id(),
                metadata={
                    "feature": f"{session.kind}-chat",
                    "language": current_language(),
                    "resumed": "yes" if resume else "no",
                },
                tags=["chat"],
            ) as trace:
                # The graph's steps run on worker threads, in this session.
                with carry_session():
                    result = answer(history, retrieval_query, show_step, resume, show_draft)
                _finish_trace(trace, result)
        # Any failure is shown as a message, never as a traceback.
        except Exception as error:  # noqa: BLE001
            log_error("chat answer", error)
            note_event(ANSWER_FAILED, error_type=type(error).__name__)
            # Drop the question so it can simply be asked again.
            messages.pop()
            st.session_state.pop(_pending_key(session), None)
            st.session_state.pop(_path_key(session), None)
            if resume is not None:
                _forget_paused(session)
            progress.empty()
            st.error(_chat_error_message(error))
            return
    progress.empty()
    if isinstance(result, PendingConfirmation):
        # The model suggested a calendar entry; ask before anything is saved.
        st.session_state[_pending_key(session)] = result
        st.session_state[_path_key(session)] = live_path
        _keep_paused(result, messages, pii_masker, live_path, session)
        st.rerun()
    st.session_state.pop(_pending_key(session), None)
    st.session_state.pop(_path_key(session), None)
    if resume is not None:
        _forget_paused(session)
    # A declined request gets the app's own text, translated.
    final_text = t(result.text) if result.declined else pii_masker.unmask_for_display(result.text)
    with chat_window, st.chat_message("assistant"):
        if drafted:
            # The checked answer takes the place of the draft at once.
            st.markdown(final_text)
        else:
            st.write_stream(_word_by_word(final_text))
    messages.append(
        {
            "role": "assistant",
            "content": result.text,
            "tool_calls": result.tool_calls,
            "sources": result.sources,
            "unverified_dates": result.unverified_dates,
            "missing_citation": result.missing_citation,
            "retrieval": result.retrieval,
            "removed_instructions": result.removed_instructions,
            "withheld": result.withheld,
            "declined": result.declined,
            "grading": result.grading,
            "cut_off": result.cut_off,
            "model": result.model,
            # The graph nodes the answer passed through, for the graph view.
            "path": result.path,
            # For the analytics dashboard.
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "cost": result.cost,
            "language": current_language(),
            "answered_at": datetime.now(UTC).isoformat(),
        }
    )
    _save(messages, pii_masker, session)
    # Rerun so the conversation buttons include the new answer.
    st.rerun()
