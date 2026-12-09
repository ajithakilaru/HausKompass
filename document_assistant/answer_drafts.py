"""The model's answer while it is still being written, for the chat to show.

An answer is checked when it is complete (chat_graph._check_answer): its
dates and citations, and that it does not repeat the instructions. A draft
can still be sent back to the model or withheld. So a draft is passed on
only in complete sentences, each time after the leak check the final answer
gets (a sentence of the instructions, or the canary) and a stricter one: no
stretch of LEAK_WINDOW characters of the instructions, so not even part of
one of their sentences is shown. Nor is program code, which the check
declines (scope_guard.writes_program_code). A draft that fails is taken back and
nothing more of it is shown; the checked answer is shown as before. The
chat labels the draft as unchecked and replaces it with the checked answer.

The text is masked, as the model wrote it; the chat unmasks it to show it.
"""

import re
from collections.abc import Callable, Mapping
from typing import Any

from langchain_core.messages import AIMessageChunk

from document_assistant.prompt_injection import leaks_instructions
from document_assistant.scope_guard import writes_program_code

# Told the draft so far: complete sentences, masked; "" takes it back.
DraftCallback = Callable[[str], None]

# The nodes whose model call writes the answer.
ANSWER_NODES = frozenset({"model", "final_answer"})
# The end of a sentence, as the leak check splits the instructions; text
# after the last one is held back.
_SENTENCE_END = re.compile(r"[.!?](?=\s)")
# A draft that has this many characters in a row in common with the
# instructions is not shown.
LEAK_WINDOW = 32


def complete_sentences(text: str) -> str:
    """text up to the end of its last complete sentence."""
    ends = [match.end() for match in _SENTENCE_END.finditer(text)]
    return text[: ends[-1]].rstrip() if ends else ""


def _windows(text: str) -> set[str]:
    normalized = " ".join(text.split()).lower()
    return {normalized[start : start + LEAK_WINDOW] for start in range(len(normalized) - LEAK_WINDOW + 1)}


class DraftFilter:
    """Collects the streamed answer and passes on what may be shown."""

    def __init__(self, on_draft: DraftCallback, state: Mapping[str, Any] | None = None) -> None:
        self._on_draft = on_draft
        self._instructions: str | None = None
        self._canary: str | None = None
        self._instruction_windows: set[str] = set()
        self._message_id: str | None = None
        self._text = ""
        self._shown = ""
        self._stopped = False
        if state:
            self.note_update(state)

    def note_update(self, change: Mapping[str, Any]) -> None:
        """A node's update; the retrieve node writes the instructions and the canary."""
        if isinstance(change, Mapping) and "instructions" in change and "canary" in change:
            self._instructions = change["instructions"]
            self._canary = change["canary"]
            self._instruction_windows = _windows(self._instructions)

    def _leaks(self, text: str) -> bool:
        assert self._instructions is not None and self._canary is not None
        return leaks_instructions(text, self._instructions, self._canary) or bool(
            _windows(text) & self._instruction_windows
        )

    def note_chunk(self, chunk: object, metadata: Mapping[str, Any]) -> None:
        """A piece of a model's message, streamed from the node named in metadata."""
        if metadata.get("langgraph_node") not in ANSWER_NODES or not isinstance(chunk, AIMessageChunk):
            return
        # Without the instructions nothing can be checked, so nothing is shown.
        if self._instructions is None or self._canary is None:
            return
        if chunk.id != self._message_id:
            # A new draft, for example after the first was sent back.
            self._message_id, self._text, self._shown, self._stopped = chunk.id, "", "", False
        if self._stopped or not (piece := chunk.text):
            return
        self._text += piece
        shown = complete_sentences(self._text)
        if shown == self._shown:
            return
        if self._leaks(shown) or writes_program_code(shown):
            self._stopped = True
            shown = ""
        self._shown = shown
        self._on_draft(shown)
