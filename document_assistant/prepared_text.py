"""The one way a document's text is made ready for the AI service.

Every text that is embedded or sent to a model is masked (personal data
replaced by placeholders) and has the phrases removed that try to instruct
the AI (prompt injection). Done in one place, the text that was embedded at
upload and the text a search cuts into passages later are the same, so a
stored vector always belongs to the passage it is shown with.

Each passage is also remembered by a hash of its text (chunk_hashes). When
the masking, the injection rules, or the chunking change, the hashes no
longer match and the document is embedded again, instead of its old vectors
being paired with new passages.
"""

import hashlib
from collections.abc import Sequence

from document_assistant.pii_masking import PiiMasker
from document_assistant.prompt_injection import neutralize_injection


def prepare_for_ai(text: str, pii_masker: PiiMasker) -> tuple[str, int]:
    """The masked text without instructions to the AI, and how many phrases were removed."""
    return neutralize_injection(pii_masker.mask(text))


def chunk_hashes(chunks: Sequence[str]) -> list[str]:
    """A fingerprint of each passage, stored with its vector."""
    return [hashlib.sha256(chunk.encode("utf-8")).hexdigest() for chunk in chunks]
