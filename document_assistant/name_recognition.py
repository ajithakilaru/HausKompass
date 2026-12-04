"""Local named-entity recognition of person names, for PII masking.

The rule-based masker only finds names that follow a label such as "Frau" or
"Mieter:". This module finds the others with two spaCy models that run on
this computer; no text leaves the device.

- de_core_news_md: the German pipeline. Its NER is precise on letters, and its
  part-of-speech tagger tells proper nouns from common nouns.
- xx_ent_wiki_sm: a multilingual NER model for questions typed in the app's
  other languages. It finds more names, but in German it also mistakes
  capitalized common nouns ("Sturm", "Schadenfall") for people.

A name is masked when the German NER finds it, or when the multilingual NER
finds it and at least one of its words is not a German common noun. That
keeps document facts such as "Sturm" readable for the AI.

What only the multilingual NER finds must also look like a name in its
sentence: two words, or one capitalized word that does not open the
sentence. Otherwise the first word of a question ("Araba sigortamı ...",
"Quanto devo pagare ...") was masked and the question lost its subject. The
price: a single given name that opens a sentence in another language than
German is no longer masked by this module. Words a chat message often opens
with ("Please", "Lütfen", "Merci") are never names.
"""

import hashlib
import re
import threading
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

from document_assistant.given_names import given_name_spans

GERMAN_MODEL = "de_core_news_md"
MULTILINGUAL_MODEL = "xx_ent_wiki_sm"

_PLACEHOLDER = re.compile(r"\[[A-Z_]+_\d+\]")
# Words that introduce a name but are not part of it. The rule-based masker
# keeps these readable too ("Frau [NAME_1]").
_LEADING_NON_NAME_WORDS = {
    "frau", "herr", "herrn", "familie", "fam.", "hr.", "fr.", "dr.", "prof.",
    "mr", "mr.", "mrs", "mrs.", "ms", "ms.", "sehr", "geehrte", "geehrter",
    "liebe", "lieber", "hallo", "dear", "hi",
    # "My" in the app's other languages, as in "Mój mąż ...".
    "my", "mi", "mis", "mon", "ma", "mes", "mio", "mia", "mój", "moja", "moje",
    "мой", "моя",
}
_NAME_PARTICLES = {
    "von", "van", "der", "den", "de", "del", "della", "da", "di", "du", "la",
    "le", "zu", "bin", "ibn", "al", "el",
}
_COMPANY_WORDS = re.compile(
    r"\b(?:GmbH|mbH|AG|KG|SE|OHG|GbR|UG|e\.\s?V\.|Ltd|Inc|LLC|Versicherung\w*|"
    r"Bank|Sparkasse|Stadtwerke|Krankenkasse|Finanzamt|Amt|Verwaltung)\b",
    re.IGNORECASE,
)
# Words a chat message often starts with. Capitalized at the start of a
# sentence, the multilingual model takes them for a one-word name ("Please
# add ..." became "[NAME_1] add ..."). None of them is a given name, so
# leaving them alone costs no privacy.
SENTENCE_OPENERS = frozenset(
    ["please", "sorry", "thanks", "thank", "hello", "hi", "hey", "okay", "ok", "yes", "no", "remember", "remind", "add", "show", "tell", "explain", "check", "translate", "could", "why", "what", "when", "which", "how", "also", "bitte", "danke", "hallo", "entschuldigung", "ja", "nein", "zeige", "erkläre", "füge", "merke", "prüfe", "lütfen", "teşekkürler", "teşekkür", "merhaba", "evet", "hayır", "tamam", "ekle", "hatırla", "göster", "açıkla", "gracias", "hola", "perdón", "sí", "añade", "recuerda", "muestra", "explica", "merci", "bonjour", "salut", "pardon", "oui", "non", "ajoute", "ajoutez", "rappelle", "montre", "explique", "grazie", "ciao", "buongiorno", "scusa", "sì", "aggiungi", "ricorda", "mostra", "spiega", "proszę", "dziękuję", "cześć", "przepraszam", "tak", "nie", "dodaj", "pamiętaj", "pokaż", "wyjaśnij", "пожалуйста", "спасибо", "привет", "здравствуйте", "извините", "да", "нет", "добавь", "запомни", "покажи", "объясни"]  # noqa: E501
)
# STTS tags of the German tagger that mark a word as a possible name: proper
# noun, foreign word, or unknown token (e.g. Cyrillic or Arabic script).
_NAME_TAGS = {"NE", "FM", "XY"}
_MAX_NAME_WORDS = 4


class NameRecognitionUnavailableError(RuntimeError):
    """Raised when the local NER models are not installed."""


@dataclass(frozen=True)
class NameSpan:
    start: int
    end: int
    text: str


class _Models:
    def __init__(self) -> None:
        import spacy

        try:
            # Only the components needed for NER and part-of-speech tags.
            self.german = spacy.load(
                GERMAN_MODEL,
                exclude=["parser", "lemmatizer", "morphologizer", "attribute_ruler"],
            )
            self.multilingual = spacy.load(MULTILINGUAL_MODEL)
        except OSError as error:
            raise NameRecognitionUnavailableError(
                f"The local name-recognition models are missing ({error}). "
                "Run `uv sync` to install them."
            ) from error
        for model in (self.german, self.multilingual):
            # Saved documents can hold up to 500,000 characters of text.
            model.max_length = max(model.max_length, 1_000_000)
        # spaCy pipelines are not documented as thread-safe, and Streamlit
        # runs every session in its own thread.
        self.lock = threading.Lock()


@lru_cache(maxsize=1)
def _models() -> _Models:
    return _Models()


def load_models() -> None:
    """Load the models now, so the first masked text does not wait for them."""
    _models()


def _segments(
    start: int, end: int, breaks: list[tuple[int, int]]
) -> Iterator[tuple[int, int]]:
    """Split start..end around breaks (line breaks and existing placeholders).

    A placeholder only partly inside the span, such as "NAME_1" of
    "[NAME_1]", is cut out whole.
    """
    position = start
    for break_start, break_end in breaks:
        if break_end <= position or break_start >= end:
            continue
        yield position, max(position, break_start)
        position = break_end
    if position < end:
        yield position, end


def _is_name_word(word: str) -> bool:
    letters = [character for character in word if character.isalpha()]
    if not letters:
        return False
    first = letters[0]
    # Scripts without capitals (Arabic) cannot be judged by case.
    return first.isupper() or first.lower() == first.upper()


def _trim(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Trim words around a name that are not part of it.

    Drops leading titles ("Frau", "Familie") and the context before the last
    lower-case word, as in "Mi marido Pedro Sánchez", and lower-case words
    after the name, as in "Mehmet Demir faturayı ödemedi". Name particles
    such as "von" stay ("Ursula von der Leyen").
    """
    words = [
        (match.start() + start, match.end() + start)
        for match in re.finditer(r"\S+", text[start:end])
    ]

    def word(index: int) -> str:
        return text[words[index][0] : words[index][1]]

    while words and not _is_name_word(word(-1)):
        words.pop()
    lower_case = [
        index
        for index in range(len(words))
        if not _is_name_word(word(index)) and word(index) not in _NAME_PARTICLES
    ]
    if lower_case:
        words = words[lower_case[-1] + 1 :]
    while words and (
        word(0) in _NAME_PARTICLES
        or word(0).lower().rstrip(",") in _LEADING_NON_NAME_WORDS
    ):
        words.pop(0)
    if not words or len(words) > _MAX_NAME_WORDS:
        return None
    start, end = words[0][0], words[-1][1]
    # Punctuation such as a trailing comma is not part of the name.
    while end > start and not text[end - 1].isalpha():
        end -= 1
    while start < end and not text[start].isalpha():
        start += 1
    if end - start < 2 or any(character.isdigit() for character in text[start:end]):
        return None
    if "@" in text[start:end] or _COMPANY_WORDS.search(text[start:end]):
        return None
    return start, end


def _starts_like_a_name(german, start: int, end: int) -> bool:
    """Whether a span's first word may be a name, judged by the German tagger.

    Spans the German NER did not confirm are kept only then, which drops
    German common nouns such as "Schadenfall" or "Abteilung Kundenservice".
    Words without Latin letters (Cyrillic, Arabic) cannot be judged by a
    German tagger and are kept.
    """
    tokens = german.char_span(start, end, alignment_mode="expand")
    if tokens is None or len(tokens) == 0:
        return False
    first = tokens[0]
    if not re.search(r"[A-Za-zÀ-ɏ]", first.text):
        return True
    return first.tag_ in _NAME_TAGS


def _also_written_in_lower_case(text: str, name: str) -> bool:
    """Whether a one-word name also appears in lower case in the text.

    Names are not written in lower case, so such a word is a common word that
    was capitalized at the start of a sentence, as in "Adım adım anlat".
    """
    if " " in name or name.lower() == name:
        return False
    return re.search(rf"(?<!\w){re.escape(name.lower())}(?!\w)", text) is not None


def _is_only_a_sentence_opener(text: str, start: int, end: int) -> bool:
    """Whether a span the German NER did not confirm is too weak to be a name.

    The multilingual model takes the first word of a sentence for a name
    because it is capitalized: "Araba sigortamı ..." (my car insurance),
    "Quanto devo pagare ...", "Can I cancel ...". A question then lost the
    very word it was about. Such a span is kept only if it has two words of
    two or more letters, or is one capitalized word inside a sentence. In a
    script without capitals (Arabic), one word alone is never enough.
    """
    words = [
        word
        for word in re.findall(r"\S+", text[start:end])
        if sum(character.isalpha() for character in word) >= 2
    ]
    if len(words) >= 2:
        return False
    first = next((character for character in text[start:end] if character.isalpha()), "")
    if first.lower() == first.upper():
        return True
    before = text[:start].rstrip(" \t\"'“„«(¿¡")
    return not before or before[-1] in ".!?:;\n…"


def _with_surname(text: str, german, start: int, end: int) -> tuple[int, int]:
    """A listed given name, with the surname after it if there is one.

    The next word counts as a surname when it is capitalized, on the same
    line, and the German tagger takes it for a proper noun: "Emre Yılmaz",
    not "Laura Rechnungen". Scripts without capitals are left as they are.
    """
    match = re.match(r"[ \t]+([^\W\d_]+)", text[end:])
    if match is None or not match.group(1)[0].isupper():
        return start, end
    surname_start = end + match.start(1)
    surname_end = end + match.end(1)
    tokens = german.char_span(surname_start, surname_end, alignment_mode="expand")
    if tokens is None or len(tokens) != 1 or tokens[0].tag_ not in _NAME_TAGS:
        return start, end
    if _COMPANY_WORDS.search(text[surname_start:surname_end]):
        return start, end
    return start, surname_end


# Where the names stand in the texts read last, by a hash of the text.
# The same letter is read again and again: when it is saved, before every
# question, and for each passage shown. Running both models over it takes
# about a tenth of a second per page, so the result is kept. Only the hash
# and the positions are kept, neither the text nor the names.
REMEMBERED_TEXTS = 512
_remembered: OrderedDict[bytes, tuple[tuple[int, int], ...]] = OrderedDict()
_remembered_lock = threading.Lock()


def find_person_names(text: str) -> list[NameSpan]:
    """Return the person names in text, without overlaps, in text order."""
    if not text.strip():
        return []
    key = hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest()
    with _remembered_lock:
        positions = _remembered.get(key)
        if positions is not None:
            _remembered.move_to_end(key)
    if positions is None:
        positions = _name_positions(text)
        with _remembered_lock:
            _remembered[key] = positions
            while len(_remembered) > REMEMBERED_TEXTS:
                _remembered.popitem(last=False)
    return [NameSpan(start, end, text[start:end]) for start, end in positions]


def _name_positions(text: str) -> tuple[tuple[int, int], ...]:
    """Where the person names stand in text, found with both models."""
    models = _models()
    with models.lock:
        german = models.german(text)
        multilingual = models.multilingual(text)

    german_spans = [
        (entity.start_char, entity.end_char) for entity in german.ents if entity.label_ == "PER"
    ]
    multilingual_spans = [
        (entity.start_char, entity.end_char)
        for entity in multilingual.ents
        if entity.label_ == "PER"
    ]

    def overlaps(span: tuple[int, int], others: list[tuple[int, int]]) -> bool:
        return any(span[0] < other_end and other_start < span[1] for other_start, other_end in others)

    # (start, end, found by the German NER, trusted without context)
    candidates = [
        (start, end, True, overlaps((start, end), multilingual_spans))
        for start, end in german_spans
    ] + [
        (start, end, False, overlaps((start, end), german_spans))
        for start, end in multilingual_spans
    ] + [
        # A common given name from the list: trusted wherever it stands,
        # also at the start of a sentence, where the models are unreliable.
        (*_with_surname(text, german, start, end), True, True)
        for start, end in given_name_spans(text)
    ]

    breaks = sorted(
        [(match.start(), match.end()) for match in _PLACEHOLDER.finditer(text)]
        + [(match.start(), match.end()) for match in re.finditer(r"\n", text)]
    )
    accepted: list[tuple[int, int]] = []
    for entity_start, entity_end, by_german, by_both in candidates:
        for segment_start, segment_end in _segments(entity_start, entity_end, breaks):
            trimmed = _trim(text, segment_start, segment_end)
            if trimmed is None:
                continue
            start, end = trimmed
            if text[start:end].lower() in SENTENCE_OPENERS:
                continue
            if not by_german and not _starts_like_a_name(german, start, end):
                continue
            # What only one model found must look like a name in its
            # sentence; the German model alone is not trusted with a script
            # it was not trained on.
            if not by_both and (
                _is_only_a_sentence_opener(text, start, end)
                or (by_german and not re.search(r"[A-Za-zÀ-ɏ]", text[start:end]))
            ):
                continue
            if _also_written_in_lower_case(text, text[start:end]):
                continue
            accepted.append((start, end))

    # The two models may find overlapping parts of one name ("Thomas" and
    # "Thomas Krüger"); mask their union.
    merged: list[list[int]] = []
    for start, end in sorted(accepted):
        if merged and start < merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return tuple((start, end) for start, end in merged)
