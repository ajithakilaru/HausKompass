"""The chat's answer pipeline as a LangGraph graph.

    START -> retrieve -> grade -> model               (the model grades what the search found)
                         grade -> search_again -> grade   (a letter is missing; a new query, once)
             retrieve -> model -> tools -> model ...   (while the model calls tools)
                         model -> check -> END         (the model wrote an answer)
                         tools -> confirm -> model     (a calendar entry or a memory needs the user)
                         tools -> final_answer -> check   (the round limit was reached)
                         check -> revise -> model      (a check failed; once)

The graph is put together here, with the nodes that answer, call tools,
wait for the user, and check. The state they share is in chat_state.py; the
nodes that search and grade are in chat_retrieval.py.

Agentic RAG. The search is not trusted blindly: in the grade node the model
says which passages help with the question, and the others are left out of
the prompt. If a letter that should hold the answer is missing, it writes a
new search query and the graph searches again (passage_grading.py). While
answering, the model can also search on its own with search_saved_documents.

When the model suggests a calendar entry or something to remember, the graph
stops in the confirm node (a LangGraph interrupt) until the user has decided.
Only then is it saved, and the model writes its answer knowing the outcome.

Memory. Short-term: the messages of the conversation, which the chat passes in
with each question, and the checkpointer, which holds a paused answer.
Long-term: the graph's store (runtime.store), kept in the account's encrypted
database. The retrieve node reads what the user asked to be remembered and
adds it to the prompt; the confirm node writes a new memory once the user has
agreed.

The graph is compiled once. What differs per question (the model, the tools
bound to the chat's PiiMasker, how to search) is passed in as ChatContext, so
nothing personal is kept between questions. A paused answer waits in the
checkpointer, in memory, and is removed as soon as the answer is complete.
So that it survives a restart, the chat also keeps a copy in the account's
encrypted database (paused_answers.py).
"""

import json
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt
from openai import APIError
from pydantic import ValidationError

from document_assistant import database
from document_assistant.ai_events import TOOL_FAILED, note_event
from document_assistant.answer_checks import (
    REFUSAL_NOTE,
    cite_sources,
    revision_notes,
    unverified_dates,
)
from document_assistant.app_log import log_error
from document_assistant.calendar_suggestions import (
    CALENDAR_SUGGESTION_TOOL,
    parse_calendar_suggestion,
)
from document_assistant.chat_records import ChatAnswer, ToolCallRecord
from document_assistant.chat_retrieval import (
    grade,
    retrieve,
    route_after_grade,
    route_after_retrieve,
    search_again,
)

# ChatContext and Retrieved are part of this module's interface.
from document_assistant.chat_state import ChatContext, ChatState, Retrieved
from document_assistant.document_ai import named
from document_assistant.memory_store import (
    ACCOUNT_STORE,
    MEMORY_TOOL,
    MemoryRejected,
    add_memory,
    parse_memory_suggestion,
)
from document_assistant.pdf_reader import PdfDocumentError
from document_assistant.prompt_injection import (
    WITHHELD_ANSWER,
    leaks_instructions,
    neutralize_injection,
)
from document_assistant.rag_trace import RetrievalTrace, RetrievedPassage
from document_assistant.scope_guard import (
    DECLINED_MESSAGES,
    declined_reason,
    without_markers,
)

# Rounds of tool calls per question; after that the model must answer.
MAX_TOOL_ROUNDS = 4
# How often a draft that fails a check is sent back to the model's tools.
MAX_REVISIONS = 1
# Marks the messages that send a draft back; they are no evidence for dates.
_REVISION_ID = "revise-"
# Shown when the model returns no text, so the chat never shows an empty answer.
EMPTY_ANSWER = (
    "I could not write an answer this time. Please ask your question again."
)

# Called after each step with the node's name and, for the model node, the
# names of the tools the model has just asked for.
StepCallback = Callable[[str, list[str]], None]


class PausedAnswerLostError(RuntimeError):
    """The answer waiting for the user's decision is no longer in memory."""


@dataclass(frozen=True)
class PendingConfirmation:
    """An answer paused until the user decides about suggested calendar entries."""

    thread_id: str
    # The masked suggest_calendar_entry results waiting for a decision.
    suggestions: list[str]


@dataclass(frozen=True)
class Resume:
    """The user's decision, to continue a paused answer."""

    pending: PendingConfirmation
    approved: bool


def _prompt(state: ChatState) -> list[BaseMessage]:
    """The instructions, then the conversation with the context message
    in front of the latest question."""
    messages = state["messages"]
    question = max(state["history_messages"] - 1, 0)
    return [
        SystemMessage(content=state["instructions"]),
        *messages[:question],
        HumanMessage(content=state["context"]),
        *messages[question:],
    ]


def _call_model(state: ChatState, runtime: Runtime[ChatContext]) -> dict:
    context = runtime.context
    model = named(context.model, "generate-answer").bind_tools(context.tools)
    return {"messages": [model.invoke(_prompt(state))], "path": ["model"]}


def _after_model(state: ChatState) -> Literal["tools", "check"]:
    return "tools" if state["messages"][-1].tool_calls else "check"


def _run_tools(state: ChatState, runtime: Runtime[ChatContext]) -> dict:
    """Run the tools the model asked for and clean their results."""
    context = runtime.context
    tools_by_name = {chat_tool.name: chat_tool for chat_tool in context.tools}
    records, messages, pending, removed_instructions = [], [], [], 0
    for call in state["messages"][-1].tool_calls:
        chat_tool = tools_by_name.get(call["name"])
        failed = False
        try:
            if chat_tool is None:
                raise ValueError(f"There is no tool called {call['name']}.")
            result = chat_tool.invoke(call["args"])
        except (
            ValueError,
            ValidationError,
            APIError,
            PdfDocumentError,
            database.Error,
        ) as error:
            # Let the model correct its arguments or answer without it.
            result = f"The tool failed: {error}"
            failed = True
            log_error(f"tool {call['name']}", error, node="tools")
        except GraphBubbleUp:
            # A pause or a jump belongs to the graph, not to the tool.
            raise
        except Exception as error:  # noqa: BLE001
            # A fault in the tool itself: the model answers without it. Only
            # the type is passed on, the message may hold unmasked data.
            result = f"The tool failed: {type(error).__name__}"
            failed = True
            log_error(f"tool {call['name']}", error, node="tools")
        if failed:
            note_event(TOOL_FAILED, node="tools", tool=call["name"])
        result, removed = neutralize_injection(result)
        removed_instructions += removed
        records.append(ToolCallRecord(call["name"], call["args"], result, failed))
        # The ID lets the confirm node replace the message with the outcome.
        message_id = f"tool-{call['id']}"
        messages.append(ToolMessage(content=result, tool_call_id=call["id"], id=message_id))
        suggests_entry = (
            context.add_calendar_entry is not None
            and call["name"] == CALENDAR_SUGGESTION_TOOL
            and parse_calendar_suggestion(result) is not None
        )
        suggests_memory = (
            context.memory_masker is not None
            and call["name"] == MEMORY_TOOL
            and parse_memory_suggestion(result) is not None
        )
        if not failed and (suggests_entry or suggests_memory):
            pending.append(
                {
                    "tool": call["name"],
                    "message_id": message_id,
                    "tool_call_id": call["id"],
                    "result": result,
                }
            )
    return {
        "messages": messages,
        "tool_calls": records,
        "pending_suggestions": pending,
        "removed_instructions": removed_instructions,
        "tool_rounds": 1,
        "path": ["tools"],
    }


def _next_round(state: ChatState) -> Literal["model", "final_answer"]:
    return "final_answer" if state["tool_rounds"] >= MAX_TOOL_ROUNDS else "model"


def _after_tools(state: ChatState) -> Literal["confirm", "model", "final_answer"]:
    return "confirm" if state["pending_suggestions"] else _next_round(state)


def _decided(result: str, status: str, note: str) -> str:
    """The suggestion as the model sees it once the user has decided."""
    return json.dumps(
        json.loads(result) | {"status": status, "note": note}, ensure_ascii=False
    )


def _remember(result: str, approved: bool, runtime: Runtime[ChatContext]) -> tuple[str, str]:
    """Write a confirmed memory to the store; the status and a note for the model."""
    if not approved:
        return "not remembered", (
            "The user chose not to have it remembered. They can add it "
            "themselves under Memory in the sidebar."
        )
    # The model wrote with placeholders; the real values are stored.
    text = runtime.context.memory_masker.unmask(parse_memory_suggestion(result))
    try:
        added = add_memory(text, runtime.store)
    except (MemoryRejected, database.Error) as error:
        log_error("memory", error)
        return "not remembered", f"It could not be saved ({error})."
    return (
        ("remembered", "The user confirmed and it was saved.")
        if added
        else ("already remembered", "It was remembered already.")
    )


def _confirm(state: ChatState, runtime: Runtime[ChatContext]) -> dict:
    """Wait for the user's decision, then save what the model suggested:
    calendar entries and things to remember.

    The graph stops at interrupt() and this node starts again from the top
    when the answer is resumed, so nothing may be saved before that line.
    """
    pending = state["pending_suggestions"]
    approved = interrupt([item["result"] for item in pending])
    messages = []
    for item in pending:
        if item["tool"] == MEMORY_TOOL:
            status, note = _remember(item["result"], approved, runtime)
        elif not approved:
            status, note = "not added", (
                "The user chose not to add it now. They can still add it with "
                "the 'Add to calendar' button below your answer."
            )
        else:
            try:
                added = runtime.context.add_calendar_entry(item["result"])
            except database.Error as error:
                log_error("calendar entry", error)
                status, note = "not added", (
                    f"It could not be saved ({error}). The user can try the "
                    "'Add to calendar' button below your answer."
                )
            else:
                status, note = (
                    ("added to the calendar", "The user confirmed and it was saved.")
                    if added
                    else ("already in the calendar", "It was in the calendar already.")
                )
        messages.append(
            ToolMessage(
                content=_decided(item["result"], status, note),
                tool_call_id=item["tool_call_id"],
                # The same ID replaces the "waiting for the user" message.
                id=item["message_id"],
            )
        )
    return {"messages": messages, "pending_suggestions": [], "path": ["confirm"]}


def _final_answer(state: ChatState, runtime: Runtime[ChatContext]) -> dict:
    """The model is still calling tools; make it answer with what it has."""
    context = runtime.context
    model = named(context.model, "generate-final-answer").bind_tools(
        context.tools, tool_choice="none"
    )
    return {"messages": [model.invoke(_prompt(state))], "path": ["final_answer"]}


def _token_usage(messages: Sequence[BaseMessage]) -> tuple[int, int, float | None]:
    """Input tokens, output tokens, and cost of the model calls in messages.

    The cost is in US dollars, and None when OpenRouter did not report it.
    """
    input_tokens = output_tokens = 0
    costs = []
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        usage = message.usage_metadata or {}
        input_tokens += usage.get("input_tokens", 0)
        output_tokens += usage.get("output_tokens", 0)
        cost = (message.response_metadata.get("token_usage") or {}).get("cost")
        if isinstance(cost, (int, float)):
            costs.append(cost)
    return input_tokens, output_tokens, sum(costs) if costs else None


def _check_answer(state: ChatState, runtime: Runtime[ChatContext]) -> dict:
    """Withhold a leaked prompt, and check the answer's dates and citations."""
    context = runtime.context
    text = state["messages"][-1].text.strip() or EMPTY_ANSWER
    withheld = leaks_instructions(text, state["instructions"], state["canary"])
    if withheld:
        text = WITHHELD_ANSWER
    # The model answers a request outside the app's purpose with a
    # marker; the user gets the app's own message instead.
    declined = "" if withheld else declined_reason(text) or ""
    text = DECLINED_MESSAGES[declined] if declined else without_markers(text) or EMPTY_ANSWER
    excerpts = state["excerpts"]
    # A suggested calendar entry repeats the date the model passed in, so it
    # is no evidence for that date.
    tool_evidence = [
        call.result
        for call in state["tool_calls"]
        if call.name != CALENDAR_SUGGESTION_TOOL
    ]
    evidence = [
        *excerpts,
        # Earlier answers are not evidence; they may hold unverified dates.
        # Neither is a request to revise, which repeats the draft's dates.
        *(
            str(message.content)
            for message in state["messages"]
            if isinstance(message, HumanMessage)
            and not str(message.id or "").startswith(_REVISION_ID)
        ),
        *tool_evidence,
        # What the user asked to be remembered are their own words too.
        *state.get("memories", []),
        # The next date of a yearly deadline, worked out by the app.
        *(
            f"{date.fromisoformat(upcoming):%d.%m.%Y}"
            for upcoming in state.get("yearly_deadlines", {}).values()
        ),
    ]
    unverified = unverified_dates(text, evidence, context.today)
    # A citation the model left out is added where the app can trace it.
    if withheld or declined:
        missing_citation = False
    else:
        text, missing_citation = cite_sources(text, excerpts, tool_evidence)
    # Only this question's model calls; earlier turns were counted then.
    input_tokens, output_tokens, cost = _token_usage(
        state["messages"][state["history_messages"] :]
    )
    # The grading calls are part of what this answer used.
    grading = state.get("grading", [])
    input_tokens += sum(record["input_tokens"] for record in grading)
    output_tokens += sum(record["output_tokens"] for record in grading)
    grading_costs = [record["cost"] for record in grading if record["cost"] is not None]
    if grading_costs:
        cost = (cost or 0) + sum(grading_costs)
    return {
        # A withheld answer is never retried: its draft repeated the prompt.
        # Neither is a declined request.
        "revision_notes": []
        if withheld or declined
        else revision_notes(
            text,
            unverified,
            [call.name for call in state["tool_calls"]],
            excerpts,
            [chat_tool.name for chat_tool in context.tools],
            state.get("needs_deadline"),
            state.get("yearly_deadlines", {}),
        ),
        "answer": ChatAnswer(
            text,
            state["tool_calls"],
            list(excerpts),
            unverified,
            missing_citation,
            retrieval=state["retrieval"],
            removed_instructions=state["removed_instructions"],
            withheld=withheld,
            declined=declined,
            grading=[
                {key: record[key] for key in ("found", "kept", "search_query")}
                for record in grading
            ],
            model=getattr(context.model, "model_name", ""),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=cost,
            revised=state["revisions"] > 0,
            cut_off=state["messages"][-1].response_metadata.get("finish_reason")
            == "length",
            path=[*state["path"], "check"],
        ),
        "path": ["check"],
    }


def _after_check(state: ChatState) -> Literal["revise", "__end__"]:
    # A refusal in plain words is sent back even after the last tool round:
    # the marker the model must reply with needs no tool.
    can_revise = state["revisions"] < MAX_REVISIONS and (
        state["tool_rounds"] < MAX_TOOL_ROUNDS
        or state["revision_notes"] == [REFUSAL_NOTE]
    )
    return "revise" if state["revision_notes"] and can_revise else END


def _revise(state: ChatState) -> dict:
    """Send a draft that failed a check back to the model and its tools."""
    number = state["revisions"] + 1
    return {
        "messages": [
            HumanMessage(
                content=(
                    "Your draft above was checked automatically and is not "
                    "shown to the user yet. "
                    + " ".join(state["revision_notes"])
                    + " Then write the complete answer again."
                ),
                id=f"{_REVISION_ID}{number}",
            )
        ],
        "revisions": 1,
        "path": ["revise"],
    }


# Holds an answer only while it waits for the user's decision. It lives in
# memory; paused_answers.py copies a paused thread into the account's
# encrypted database and back, so masked letter text is never written to
# disk outside that database.
CHECKPOINTER = InMemorySaver(
    serde=JsonPlusSerializer(
        # Named by the classes themselves, so a class that moves to
        # another file is still allowed.
        allowed_msgpack_modules=[
            (record.__module__, record.__name__)
            for record in (ToolCallRecord, ChatAnswer, RetrievalTrace, RetrievedPassage)
        ]
    )
)


def build_chat_graph():
    graph = StateGraph(ChatState, context_schema=ChatContext)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade)
    graph.add_node("search_again", search_again)
    graph.add_node("model", _call_model)
    graph.add_node("tools", _run_tools)
    graph.add_node("confirm", _confirm)
    graph.add_node("final_answer", _final_answer)
    graph.add_node("check", _check_answer)
    graph.add_node("revise", _revise)
    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges("retrieve", route_after_retrieve)
    graph.add_conditional_edges("grade", route_after_grade)
    graph.add_edge("search_again", "grade")
    graph.add_conditional_edges("model", _after_model)
    graph.add_conditional_edges("tools", _after_tools)
    graph.add_conditional_edges("confirm", _next_round)
    graph.add_edge("final_answer", "check")
    graph.add_conditional_edges("check", _after_check)
    graph.add_edge("revise", "model")
    # The checkpointer is the short-term memory of a paused answer; the
    # store is the long-term memory across conversations.
    return graph.compile(checkpointer=CHECKPOINTER, store=ACCOUNT_STORE)


CHAT_GRAPH = build_chat_graph()


def discard_pending(pending: PendingConfirmation) -> None:
    """Forget a paused answer that will not be resumed."""
    CHECKPOINTER.delete_thread(pending.thread_id)


def answer_question(
    context: ChatContext,
    history: Sequence[BaseMessage],
    on_step: StepCallback | None = None,
    resume: Resume | None = None,
    run_config: dict | None = None,
) -> ChatAnswer | PendingConfirmation:
    """Answer the latest question in history by running the graph.

    run_config adds to the configuration of the run, for example the
    callbacks and the name that make it one trace (observability.py).

    Returns PendingConfirmation when the model suggested a calendar entry
    and context.add_calendar_entry is set: call this again with the user's
    decision as resume (history is not needed then) to get the answer.
    on_step is told each step as it finishes, and which tools the model
    asked for, so a chat can show progress.
    """
    if resume is None:
        thread_id = uuid.uuid4().hex
        graph_input = {
            "messages": list(history),
            "history_messages": len(history),
            "tool_calls": [],
            "removed_instructions": 0,
            "searches": 0,
            "grading": [],
            "tool_rounds": 0,
            "revisions": 0,
            "path": [],
        }
    else:
        thread_id = resume.pending.thread_id
        graph_input = Command(resume=resume.approved)
    config = {**(run_config or {}), "configurable": {"thread_id": thread_id}}
    if resume is not None and CHECKPOINTER.get_tuple(config) is None:
        # For example after the app was restarted.
        raise PausedAnswerLostError(
            "The answer that was waiting for your decision is no longer available."
        )
    answer = pending = None
    try:
        for update in CHAT_GRAPH.stream(
            graph_input, config, context=context, stream_mode="updates"
        ):
            for node, change in update.items():
                if node == "__interrupt__":
                    pending = PendingConfirmation(thread_id, list(change[0].value))
                    continue
                if node == "check":
                    answer = change["answer"]
                if on_step is not None:
                    calls = change["messages"][-1].tool_calls if node == "model" else []
                    on_step(node, [call["name"] for call in calls])
    finally:
        if pending is None:
            CHECKPOINTER.delete_thread(thread_id)
    return pending or answer


def answer_with_tools(
    model: ChatOpenAI,
    tools: Sequence[BaseTool],
    document_excerpts: Sequence[str],
    history: Sequence[BaseMessage],
    today: date,
    excerpts_source: str = "the document they uploaded",
    saved_documents: str = "(none)",
    language: str | None = None,
) -> ChatAnswer:
    """Answer the latest question from excerpts that were already retrieved.

    Calendar entries are only suggested, so the answer never waits for the
    user. Returns the answer with the tool calls made and the excerpts used.
    """
    return answer_question(
        ChatContext(
            model,
            tools,
            lambda: Retrieved(document_excerpts),
            today,
            excerpts_source,
            saved_documents,
            language,
        ),
        history,
    )


if __name__ == "__main__":
    # Prints the graph as a Mermaid diagram, for the README.
    print(CHAT_GRAPH.get_graph().draw_mermaid())
