"""What the nodes of the answer graph share: the state of one answer and
what one question needs besides it.

The graph itself is in chat_graph.py; the nodes that search and grade
are in chat_retrieval.py.
"""

import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Annotated, NotRequired, TypedDict

from langchain_core.messages import BaseMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.graph.message import add_messages

from document_assistant.chat_records import ChatAnswer, ToolCallRecord
from document_assistant.passage_grading import Grader
from document_assistant.pii_masking import PiiMasker
from document_assistant.rag_trace import RetrievalTrace


@dataclass(frozen=True)
class Retrieved:
    """What a search found for one question."""

    # Masked excerpts for the prompt, the most relevant to the question.
    excerpts: Sequence[str]
    trace: RetrievalTrace | None = None
    # Yearly deadlines the letters show for an earlier year, as ISO dates:
    # the date in the letter and its next date on or after today.
    yearly_deadlines: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ChatContext:
    """What one question needs besides the messages; the same in every node."""

    model: ChatOpenAI
    tools: Sequence[BaseTool]
    # Searches for the latest question; it masks the question before embedding.
    retrieve: Callable[[], Retrieved]
    today: date
    excerpts_source: str = "the document they uploaded"
    saved_documents: str = "(none)"
    # The code of the answer's language; None answers in the question's.
    language: str | None = None
    # Saves a suggested calendar entry, given the masked result of
    # suggest_calendar_entry, and tells whether it was new. When set, the
    # graph asks the user before it calls this; when None, entries are only
    # suggested and nothing waits for the user.
    add_calendar_entry: Callable[[str], bool] | None = None
    # Switches the long-term memory on. Memories are stored with their
    # real values, so the chat's masker masks them for the prompt and
    # restores what the model suggests to remember.
    memory_masker: PiiMasker | None = None
    # Added to the instructions: when to call the tools of plugins, and
    # which built-in tools the user has switched off.
    tool_notes: str = ""
    # Added last: the answer style from the developer settings.
    style_notes: str = ""
    # More that the user asked to be remembered, already masked. The
    # evaluation uses it to test an answer that depends on a memory.
    remembered: Sequence[str] = ()
    # Agentic RAG. The grader says which passages help with the question
    # and whether to search again; without one, every passage found is
    # used. search_again runs a search for a query the grader wrote.
    grader: Grader | None = None
    search_again: Callable[[str], Retrieved] | None = None
    # The encrypted database that keeps an answer while it waits for the
    # user's decision (checkpoint_store.py); None keeps it in memory.
    checkpoint_database: Path | None = None


class ChatState(TypedDict):
    # The conversation without the system prompt, which the model nodes add.
    messages: Annotated[list[BaseMessage], add_messages]
    # How many of the messages are earlier turns, not part of this answer.
    history_messages: int
    # The system message, and its marker to notice an answer repeating it.
    instructions: NotRequired[str]
    canary: NotRequired[str]
    # The message before the question: the date, memories, the list of
    # saved documents, and the excerpts, as data in tags.
    context: NotRequired[str]
    # The masked excerpts in the context, cleaned of instructions.
    excerpts: NotRequired[list[str]]
    # Past yearly deadlines of the letters found, and their next dates.
    yearly_deadlines: NotRequired[dict[str, str]]
    retrieval: NotRequired[RetrievalTrace | None]
    # What the first search found, to fall back on.
    found_excerpts: NotRequired[list[str]]
    # Whether the passages go to the grader before the model answers.
    grade_passages: NotRequired[bool]
    # Searches made for this question, and the query for the next one.
    searches: Annotated[int, operator.add]
    search_query: NotRequired[str]
    # Whether the answer must state a deadline from a saved letter, as the
    # grader judged; None without grading.
    needs_deadline: NotRequired[bool | None]
    # Whether the question asks for a contract's own notice period or term.
    asks_contract_terms: NotRequired[bool | None]
    # One record per grading: passages found and kept, a new query.
    grading: Annotated[list[dict], operator.add]
    # What the user asked to be remembered, masked, as in the prompt.
    memories: NotRequired[list[str]]
    tool_calls: Annotated[list[ToolCallRecord], operator.add]
    # Calendar suggestions of the last tool round that the user must decide on.
    pending_suggestions: NotRequired[list[dict]]
    # Instruction-like phrases removed from excerpts and tool results.
    removed_instructions: Annotated[int, operator.add]
    tool_rounds: Annotated[int, operator.add]
    revisions: Annotated[int, operator.add]
    # The nodes passed through so far, in order.
    path: Annotated[list[str], operator.add]
    # What the last check found that calling a tool would fix.
    revision_notes: NotRequired[list[str]]
    answer: NotRequired[ChatAnswer]
