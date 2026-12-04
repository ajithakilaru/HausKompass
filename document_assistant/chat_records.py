"""What a chat answer consists of, and the document open in a chat."""

from dataclasses import dataclass, field

from document_assistant.document_extraction import DocumentExtraction
from document_assistant.rag_trace import RetrievalTrace

# Calendar entries for a deadline that belongs to no document.
CHAT_DOCUMENT_ID = "chat"
CHAT_DOCUMENT_NAME = "Chat"


@dataclass(frozen=True)
class ToolCallRecord:
    name: str
    # Arguments and result as exchanged with the model, with placeholders.
    args: dict
    result: str
    failed: bool = False


@dataclass(frozen=True)
class ChatAnswer:
    text: str
    tool_calls: list[ToolCallRecord]
    # The masked excerpts the answer was given as context.
    sources: list[str]
    # Dates in the answer that appear in no question, excerpt, or tool result.
    unverified_dates: list[str] = field(default_factory=list)
    # The answer states dates or amounts but cites no page, document, or rule.
    missing_citation: bool = False
    # What the search found, for "How this answer was found".
    retrieval: RetrievalTrace | None = None
    # Instruction-like phrases removed from excerpts and tool results.
    removed_instructions: int = 0
    # The model's answer repeated the app's instructions and was replaced.
    withheld: bool = False
    # Why the request was declined (see scope_guard.py); empty if answered.
    declined: str = ""
    # Agentic RAG: one record per grading of the passages, with the
    # numbers found and kept and the query of a further search.
    grading: list[dict] = field(default_factory=list)
    # The OpenRouter model ID that wrote the answer.
    model: str = ""
    # Tokens of all model calls for this answer, for the analytics dashboard.
    input_tokens: int = 0
    output_tokens: int = 0
    # In US dollars, when OpenRouter reports it.
    cost: float | None = None
    # The first draft failed a check and the model was sent back to its tools.
    revised: bool = False
    # The answer ends early, at the length limit of the model settings.
    cut_off: bool = False
    # The graph nodes the answer passed through, in order, for the graph view.
    path: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class CurrentDocument:
    document_id: str
    filename: str
    # Unmasked, as shown on screen; None when extraction failed.
    extraction: DocumentExtraction | None
