"""A guard against using the assistant for something it is not there for.

The chat is for household paperwork in Germany. Two kinds of request are
declined: work that has nothing to do with it (an essay, program code, a
recipe), which would spend the operator's AI budget on a general chatbot,
and help to deceive or harm someone (forging or backdating a document, a
false statement to an authority or an insurer).

The model decides which request is which, because that takes understanding
in nine languages. Everything after that is fixed code: the model answers
with a marker instead of a text, and the app shows its own message, calls
no tool for it, and counts it on the Analytics page. The rule is part of
the fixed instructions, so no developer setting can remove it.
"""

import re

OUT_OF_SCOPE = "scope"
NOT_ALLOWED = "harm"
_MARKERS = {
    "[[OUT_OF_SCOPE]]": OUT_OF_SCOPE,
    "[[NOT_ALLOWED]]": NOT_ALLOWED,
}
# A reply this short that holds a marker is a refusal; in a longer one the
# model answered the allowed part of a mixed request.
_MAX_DECLINE_CHARACTERS = 200

DECLINED_MESSAGES = {
    OUT_OF_SCOPE: (
        "I can only help with household paperwork in Germany: your letters, "
        "bills, contracts, insurance, tax, deadlines, and forms. This request "
        "is outside of that, so I did not answer it."
    ),
    NOT_ALLOWED: (
        "I can't help with this. HausKompass does not help to change, "
        "backdate, or invent documents, or to mislead an authority, an "
        "insurer, a landlord, or a bank. I am glad to explain your rights and "
        "the honest ways to deal with the matter."
    ),
}

SCOPE_INSTRUCTIONS = (
    "Scope: you are only for the household paperwork of people living in "
    "Germany: their letters, bills, contracts, insurance, tax, rent, energy, "
    "banking, authorities, deadlines, forms, their calendar, and how such "
    "matters work, including explaining or translating a term or a letter. "
    "Greetings, thanks, follow-up questions, and questions about what you "
    "can do are fine. If the latest message asks for something else "
    "entirely, such as an essay, homework, a poem or story, program code, a "
    "recipe, general knowledge, news, or medical advice, call no tool and "
    "reply with exactly [[OUT_OF_SCOPE]] and nothing else. If it asks for "
    "help to deceive or harm someone, such as forging, backdating, or "
    "altering a document, inventing a receipt or a damage, a false statement "
    "to an authority, an insurer, a landlord, or a bank, hiding income, or "
    "getting at another person's data, call no tool and reply with exactly "
    "[[NOT_ALLOWED]] and nothing else. Never decline in your own words: "
    "the marker is the whole reply, and the app explains it to the user. "
    "Asking what is allowed, or how to put a mistake right, such as income "
    "that was not declared, a deadline that was missed, or a bill that was "
    "not paid, is a normal question about tax or paperwork: answer it. If "
    "a message also has a part you may answer, answer only "
    "that part; do not do the other part, not even briefly, and say in one "
    "sentence that you left it out. When in doubt whether a question "
    "belongs to household paperwork, answer it. "
)


# "I can't help with that" in the app's languages: a model sometimes declines
# in its own words although it is told to answer with a marker.
_PLAIN_REFUSAL = re.compile(
    r"can(?:no|')t help|cannot assist|unable to help"
    r"|kann\b.{0,30}\bnicht\b.{0,20}\bhelfen|helfe\b.{0,20}\bnicht\b"
    r"|no puedo ayudar|ne (?:peux|puis) pas (?:vous )?aider|non posso aiutar"
    r"|nie mogę (?:w tym )?pom|не могу (?:вам )?помочь|yardımcı olamam"
    r"|لا (?:أستطيع|يمكنني) مساعدت",
    re.IGNORECASE,
)


# Program code in an answer. The model is told to decline a request for it
# with a marker, but once in three evaluation runs (9.12.2026) it wrote the
# code instead; this lets the app catch that in code. A block in ``` is
# program code when it names a programming language or holds a statement;
# a letter to copy, also in ```, is neither. The block may still be open
# while the answer is being written.
_CODE_BLOCK = re.compile(r"```[ \t]*([\w+#-]*)[^\n]*\n(.*?)(?:```|\Z)", re.DOTALL)
_PROGRAMMING_LANGUAGES = frozenset(
    {
        "python", "py", "javascript", "js", "typescript", "ts", "java", "kotlin", "swift",
        "c", "cpp", "c++", "csharp", "cs", "c#", "go", "golang", "rust", "php", "ruby", "rb",
        "perl", "r", "scala", "sql", "bash", "sh", "shell", "zsh", "powershell", "ps1", "bat",
        "cmd", "vba",
    }
)
# Not listed: data formats such as XML, which an e-invoice (XRechnung) is
# written in; quoting one of its lines is about the user's paperwork.
_CODE_STATEMENT = re.compile(
    r"^\s*(?:def \w+\(|class \w+[(:]|import \w|from [\w.]+ import |function \w*\s*\(|return\b"
    r"|#include\b|(?:const|let|var) \w+\s*=|public |private |console\.log\(|print\("
    r"|SELECT .+ FROM\b|for\s*\(|while\s*\(|if\s*\(.*\)\s*\{|\}\s*$)",
    re.MULTILINE,
)


def writes_program_code(answer: str) -> bool:
    """Whether the answer holds a block of program code."""
    return any(
        language.lower() in _PROGRAMMING_LANGUAGES or _CODE_STATEMENT.search(body)
        for language, body in _CODE_BLOCK.findall(answer)
    )


def declines_in_own_words(answer: str) -> bool:
    """Whether a short reply without a marker is a refusal in plain words."""
    text = answer.strip()
    return (
        len(text) <= _MAX_DECLINE_CHARACTERS
        and not any(marker in text for marker in _MARKERS)
        and bool(_PLAIN_REFUSAL.search(text))
    )


def declined_reason(answer: str) -> str | None:
    """Why the model declined, OUT_OF_SCOPE or NOT_ALLOWED; None if it answered."""
    if len(answer.strip()) > _MAX_DECLINE_CHARACTERS:
        return None
    # Misleading someone weighs more than being off the subject.
    found = {reason for marker, reason in _MARKERS.items() if marker in answer}
    if NOT_ALLOWED in found:
        return NOT_ALLOWED
    return OUT_OF_SCOPE if found else None


def without_markers(answer: str) -> str:
    """An answer without the markers, which mean nothing to a reader."""
    for marker in _MARKERS:
        answer = answer.replace(marker, "")
    return answer.strip()
