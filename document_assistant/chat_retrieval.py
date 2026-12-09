"""The nodes of the answer graph that find the passages for an answer.

    retrieve       searches for the question, cleans the passages, and
                   writes the prompt; it also reads the long-term memory
    grade          lets the model say which passages help, and whether a
                   saved letter is missing from them (passage_grading.py)
    search_again   searches once more with the query the grader wrote

Together they are the app's agentic RAG. The graph that connects them to
the model, the tools, and the checks is in chat_graph.py.
"""

from collections.abc import Callable
from functools import partial
from typing import Literal

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.retrievers import BaseRetriever
from langgraph.runtime import Runtime
from openai import OpenAIError
from pydantic import ConfigDict, Field, ValidationError

from document_assistant import database
from document_assistant.ai_errors import MODEL_ERRORS
from document_assistant.ai_events import GRADER_FALLBACK, note_event
from document_assistant.app_log import log_error
from document_assistant.chat_prompt import chat_instructions, context_message
from document_assistant.chat_state import ChatContext, ChatState, Retrieved
from document_assistant.memory_store import list_memories
from document_assistant.passage_grading import MAX_SEARCHES, GradeRequest
from document_assistant.pdf_reader import PdfDocumentError
from document_assistant.prompt_injection import neutralize_excerpt, new_canary


class _PassageSearch(BaseRetriever):
    """A search of the chat as a LangChain retriever.

    The search itself is plain Python. Run as a retriever, it shows up
    in a trace as what it is: a query in, passages out.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)
    search: Callable[[], Retrieved]
    found: list[Retrieved] = Field(default_factory=list)

    def _get_relevant_documents(self, query: str, *, run_manager) -> list[Document]:
        retrieved = self.search()
        self.found.append(retrieved)
        return [Document(page_content=excerpt) for excerpt in retrieved.excerpts]


def _search(search: Callable[[], Retrieved], query: str) -> Retrieved:
    """Run a search; query is the masked text it is shown with in a trace."""
    retriever = _PassageSearch(search=search)
    retriever.invoke(query, config={"run_name": "search-documents"})
    return retriever.found[0]


def _questions(state: ChatState) -> list[str]:
    """The user's questions of the conversation, masked, the latest last."""
    return [
        str(message.content)
        for message in state["messages"][: state["history_messages"]]
        if isinstance(message, HumanMessage)
    ]


def retrieve(state: ChatState, runtime: Runtime[ChatContext]) -> dict:
    """Search for the question, clean the excerpts, and write the prompt.

    The instructions become the system message; what was found goes into
    the context message, which is written again when the excerpts change.
    """
    context = runtime.context
    questions = _questions(state)
    retrieved = _search(context.retrieve, questions[-1] if questions else "")
    removed_instructions = 0
    excerpts = []
    for excerpt in retrieved.excerpts:
        cleaned, removed = neutralize_excerpt(excerpt)
        excerpts.append(cleaned)
        removed_instructions += removed
    # Long-term memory: read from the graph's store, masked for the model.
    masker = context.memory_masker
    memories = (
        [masker.mask(memory.text) for memory in list_memories(runtime.store)]
        if masker is not None and runtime.store is not None
        else []
    ) + list(context.remembered)
    canary = new_canary()
    instructions = (
        chat_instructions(
            context.excerpts_source,
            canary,
            context.language,
            memory=masker is not None,
        )
        + context.tool_notes
        + context.style_notes
    )
    return {
        "context": context_message(
            context.today,
            excerpts,
            context.excerpts_source,
            context.saved_documents,
            memories,
        ),
        "memories": memories,
        "instructions": instructions,
        "canary": canary,
        "excerpts": excerpts,
        "yearly_deadlines": dict(retrieved.yearly_deadlines),
        "retrieval": retrieved.trace,
        "found_excerpts": excerpts,
        # Nothing found means nothing to grade.
        "grade_passages": context.grader is not None and bool(excerpts),
        "searches": 1,
        "removed_instructions": removed_instructions,
        "path": ["retrieve"],
    }


def route_after_retrieve(state: ChatState) -> Literal["grade", "model"]:
    return "grade" if state.get("grade_passages") else "model"


def _with_excerpts(state: ChatState, context: ChatContext, excerpts: list[str]) -> dict:
    """The excerpts and the context message written again around them."""
    return {
        "excerpts": excerpts,
        "context": context_message(
            context.today,
            excerpts,
            context.excerpts_source,
            context.saved_documents,
            state.get("memories", []),
        ),
    }


def grade(state: ChatState, runtime: Runtime[ChatContext]) -> dict:
    """Let the model say which passages help, and whether to search again."""
    context = runtime.context
    excerpts = state["excerpts"]
    questions = _questions(state)
    if context.grader is None:
        # Only reached with a grader; without one everything found is used.
        return {"search_query": "", "path": ["grade"]}
    try:
        grade = context.grader(
            GradeRequest(
                questions[-1] if questions else "",
                questions[-2] if len(questions) > 1 else "",
                context.saved_documents,
                excerpts,
                context.search_again is not None and state["searches"] < MAX_SEARCHES,
            )
        )
    except MODEL_ERRORS + (ValidationError, ValueError) as error:
        # Without a grade the answer is made from everything found.
        log_error("passage grading", error, node="grade")
        note_event(GRADER_FALLBACK, node="grade", error_type=type(error).__name__)
        return {"search_query": "", "path": ["grade"]}
    # The grader narrows the context down but never empties it: a
    # question about an uploaded letter must keep that letter. If it
    # keeps nothing, the answer is made from the first search, as it
    # would be without grading.
    kept = [excerpts[position] for position in grade.relevant] or list(
        state["found_excerpts"]
    )
    return {
        **_with_excerpts(state, context, kept),
        "search_query": grade.search_query,
        # The last grading decides; a second search does not change the question.
        "needs_deadline": grade.needs_deadline,
        "asks_contract_terms": grade.asks_contract_terms,
        "grading": [
            {
                "found": len(excerpts),
                "kept": len(kept),
                "search_query": grade.search_query,
                "input_tokens": grade.input_tokens,
                "output_tokens": grade.output_tokens,
                "cost": grade.cost,
            }
        ],
        "path": ["grade"],
    }


def route_after_grade(state: ChatState) -> Literal["search_again", "model"]:
    return "search_again" if state.get("search_query") else "model"


def search_again(state: ChatState, runtime: Runtime[ChatContext]) -> dict:
    """Search with the query the grader wrote and add what is new."""
    context = runtime.context
    excerpts = list(state["excerpts"])
    yearly_deadlines = dict(state.get("yearly_deadlines", {}))
    removed_instructions = 0
    # One query per letter the first search missed, one per line.
    search = context.search_again
    for query in state["search_query"].splitlines():
        if search is None:
            # Only reached when the grader could ask for a second search.
            break
        try:
            retrieved = _search(partial(search, query), query)
        except (OpenAIError, PdfDocumentError, ValueError, database.Error) as error:
            # What was found so far still stands.
            log_error("second search", error)
            continue
        yearly_deadlines |= retrieved.yearly_deadlines
        for excerpt in retrieved.excerpts:
            cleaned, removed = neutralize_excerpt(excerpt)
            removed_instructions += removed
            if cleaned not in excerpts:
                excerpts.append(cleaned)
    return {
        **_with_excerpts(state, context, excerpts),
        "yearly_deadlines": yearly_deadlines,
        "search_query": "",
        "searches": 1,
        "removed_instructions": removed_instructions,
        "path": ["search_again"],
    }
