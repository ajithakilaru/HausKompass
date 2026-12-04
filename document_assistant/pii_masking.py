"""Local masking of personal data before model calls.

Rules find structured data (IBANs, addresses, labelled names); local
named-entity recognition (name_recognition) finds the names without a label.
"""

import re
from collections import Counter

from document_assistant.given_names import AMBIGUOUS
from document_assistant.name_recognition import SENTENCE_OPENERS, find_person_names

_NAME_WORD = (
    r"(?!(?:Sie|Ihr|Ihre|Ihren|Ihrem|Ihrer|Ihnen|Wir|Und|Der|Die|Das)\b)"
    r"[A-ZÄÖÜ][a-zäöüß]+(?:-[A-ZÄÖÜ][a-zäöüß]+)?\b"
)
# Names in the app's other languages: Latin letters with their accents, and
# Cyrillic. Arabic script has no capitals, so it gets its own rule below.
_INTERNATIONAL_NAME_WORD = (
    r"(?:[A-ZÄÖÜÇŞĞİÉÈÊÁÍÓÚÑŁŚŻŹĆŃÀÂÎÔÛ][a-zäöüßçşğıéèêáíóúñłśżźćńàâîôûëïœ]+"
    r"|[А-ЯЁ][а-яё]+)(?:-[A-ZÄÖÜА-ЯЁ]\w+)?"
)
_TITLE = r"(?:Herrn?|Frau|Familie|Hr\.|Fr\.|Mr\.?|Mrs\.?|Ms\.?)"
_COMPANY_SUFFIX = r"(?:GmbH|mbH|AG|KG|SE|OHG|GbR|UG|e\.\s?V\.|Ltd|Inc|LLC)"
_NAME_LABEL = (
    r"(?:An|Empfänger(?:in)?|Versicherungsnehmer(?:in)?|Mieter(?:in)?|"
    r"Vermieter(?:in)?|Kontoinhaber(?:in)?|Antragsteller(?:in)?|Kunde|Kundin|"
    r"Patient(?:in)?|Name|Recipient|Account holder)"
)
_STREET_SUFFIX = (
    r"(?i:stra(?:ß|ss)e|str\.|weg|allee|platz|gasse|ring|damm|ufer|chaussee|"
    r"pfad|steig|street|road|avenue|lane)"
)


def _luhn_valid(digits: str) -> bool:
    numbers = [int(digit) for digit in reversed(digits)]
    total = sum(numbers[0::2]) + sum(sum(divmod(2 * n, 10)) for n in numbers[1::2])
    return total % 10 == 0


# Each rule is (category, pattern). When a pattern has a "value" group, only
# that group is masked, so labels such as "IBAN:" stay readable for the model.
# Rules run in order; earlier, more specific rules protect values from later ones.
_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    (
        "IBAN",
        re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b"),
    ),
    ("CARD", re.compile(r"\b\d(?:[ -]?\d){12,18}\b")),
    ("SOCIAL_SECURITY", re.compile(r"\b\d{2} ?\d{6} ?[A-Z] ?\d{3}\b|\b\d{3}-\d{2}-\d{4}\b")),
    (
        "TAX_ID",
        re.compile(
            r"(?i:steuer-?id|steuer-?identifikationsnummer|identifikationsnummer|"
            r"idnr\.?|tax id|steuernummer|st\.?-?nr\.?)\s*:?\s*"
            r"(?P<value>\d[\d /]{8,}\d)"
        ),
    ),
    (
        "BIRTH_DATE",
        re.compile(
            r"(?i:geb\.|geboren(?: am)?|geburtsdatum|date of birth|dob|born)\s*:?\s*"
            r"(?P<value>\d{1,2}\. ?\d{1,2}\. ?\d{2,4}|\d{4}-\d{2}-\d{2}|"
            r"\d{1,2}/\d{1,2}/\d{2,4})"
        ),
    ),
    (
        "ID_DOCUMENT",
        re.compile(
            r"(?i:personalausweis(?:nummer)?|ausweisnummer|reisepass(?:nummer)?|"
            r"passnummer|passport(?: number)?)\s*:?\s*(?P<value>[A-Z0-9]{8,10})\b"
        ),
    ),
    (
        "LICENSE_PLATE",
        re.compile(
            r"(?i:kennzeichen)\s*:?\s*"
            r"(?P<value>[A-ZÄÖÜ]{1,3}[- ][A-Z]{1,2} ?\d{1,4}[EH]?)\b"
        ),
    ),
    (
        "PHONE",
        re.compile(
            r"(?i:tel(?:efon)?\.?|fax|mobil|handy|phone|mobile)\s*(?i:nr\.?)?\s*:?\s*"
            r"(?P<value>\+?[\d(][\d /().-]{5,}\d)"
        ),
    ),
    (
        "PHONE",
        re.compile(
            r"(?<![\w+])(?:\+|00)[1-9]\d{0,2}[ /.-]?(?:\(0\) ?)?\d{2,5}"
            r"(?:[ /.-]?\d{2,}){1,4}\b"
        ),
    ),
    ("PHONE", re.compile(r"\b0\d{2,5}[ /-]\d{3,}(?:[ -]?\d{2,})*\b")),
    (
        "ADDRESS",
        re.compile(
            rf"\b(?:[A-ZÄÖÜ]\w*er )?[A-ZÄÖÜ]?[\w-]*{_STREET_SUFFIX} \d{{1,4}} ?[a-z]?\b"
        ),
    ),
    (
        "ADDRESS",
        re.compile(
            r"\b(?:D-)?\d{5} (?!(?:EUR|Euro|USD|kWh|km|Stück)\b)[A-ZÄÖÜ][\w-]+"
            r"(?: (?:am|an der|im|ob der|bei) [A-ZÄÖÜ][\w-]+)?"
        ),
    ),
    (
        "NAME",
        re.compile(
            rf"\b{_NAME_LABEL}:[ \t]*(?![^,\n]*\b{_COMPANY_SUFFIX})(?:{_TITLE} )?"
            rf"(?:(?:Dr\.|Prof\.) )*(?P<value>{_NAME_WORD}(?: {_NAME_WORD}){{0,2}})"
        ),
    ),
    (
        "NAME",
        re.compile(
            rf"\b{_TITLE} (?:(?:Dr\.|Prof\.) )*"
            rf"(?P<value>{_NAME_WORD}(?: {_NAME_WORD})?)"
        ),
    ),
    # Self-introductions typed into a chat, e.g. "Ich heiße Laura Beispiel".
    (
        "NAME",
        re.compile(
            r"\b(?i:ich hei(?:ß|ss)e|mein name ist|my name is|i am called|"
            r"i'm called)\s+"
            rf"(?P<value>{_NAME_WORD}(?: {_NAME_WORD}){{0,2}})"
        ),
    ),
    (
        "NAME",
        re.compile(
            r"(?i:benim adım|adım|ismim|me llamo|mi nombre es|mi chiamo|"
            r"il mio nome è|je m['’]appelle|mon nom est|nazywam się|"
            r"mam na imię|меня зовут|мо[её] имя)\s+"
            rf"(?P<value>{_INTERNATIONAL_NAME_WORD}(?: {_INTERNATIONAL_NAME_WORD}){{0,2}})"
        ),
    ),
    # "اسمي أحمد علي" (my name is ...): the next one or two Arabic words.
    (
        "NAME",
        re.compile(r"(?:اسمي|إسمي)\s+(?P<value>[\u0621-\u064A]+(?: [\u0621-\u064A]+)?)"),
    ),
]


def redact(text: str) -> str:
    """Replace what the rules recognise as personal data, for good.

    Unlike PiiMasker.mask() nothing can be restored, and names without a
    label are not found: this is a second net for text that should be
    masked already, such as a trace sent to an observability service.
    """

    def replace(match: re.Match[str], category: str) -> str:
        has_value_group = "value" in match.re.groupindex
        value = match.group("value") if has_value_group else match.group(0)
        if category == "CARD" and not _luhn_valid(re.sub(r"\D", "", value)):
            return match.group(0)
        # Digits after a decimal point, as in a cost of 0.0012, are a number.
        if category == "PHONE" and match.string[max(match.start() - 1, 0) : match.start()] in (".", ","):
            return match.group(0)
        placeholder = f"[{category}_REDACTED]"
        if not has_value_group:
            return placeholder
        start = match.start("value") - match.start()
        end = match.end("value") - match.start()
        return match.group(0)[:start] + placeholder + match.group(0)[end:]

    for category, pattern in _RULES:
        text = pattern.sub(lambda match, category=category: replace(match, category), text)
    return text


_PLACEHOLDER = re.compile(r"\[[A-Z_]+_\d+\]")
# A web address, or a placeholder. Addresses are matched first, so a
# placeholder inside one is left as it is.
_UNMASKABLE = re.compile(r"(?P<url>(?i:\b[a-z][a-z0-9+.-]*://|\bmailto:|\bwww\.)[^\s<>\"'`]+)|\[[A-Z_]+_\d+\]")
# Text in brackets, which may itself hold a placeholder in brackets.
_BRACKETED = r"[^\[\]\n]*(?:\[[^\[\]\n]*\][^\[\]\n]*)*"
_IMAGE = re.compile(rf"!\[({_BRACKETED})\](?:\([^)\n]*\)|\[[^\]\n]*\])")
_LINK = re.compile(rf"\[({_BRACKETED})\]\([^)\n]*\)")
_LINK_DEFINITION = re.compile(r"^[ \t]{0,3}\[[^\]\n]+\]:[ \t]*\S.*$", re.MULTILINE)


def _kept_text(match: re.Match[str]) -> str:
    text = match.group(1)
    # "[IBAN_1](...)" keeps its brackets, so the value is still restored.
    return f"[{text}]" if _PLACEHOLDER.fullmatch(f"[{text}]") else text


def without_links(text: str) -> str:
    """Markdown without images and link addresses: their text stays.

    The app writes no links or images into model text, so any there came
    from the model, possibly told to by a letter.
    """
    text = _IMAGE.sub(_kept_text, text)
    text = _LINK.sub(_kept_text, text)
    return _LINK_DEFINITION.sub("", text)


class PiiMasker:
    """Replace obvious personal data with placeholders such as [NAME_1].

    One masker should be used per document: the same value always gets the
    same placeholder, and values found earlier are masked again when they
    reappear, for example in a later chat question.
    """

    def __init__(self) -> None:
        self._placeholders: dict[str, str] = {}
        self._originals: dict[str, str] = {}
        self._counts: Counter[str] = Counter()

    @property
    def counts(self) -> dict[str, int]:
        """Number of distinct masked values per category."""
        return dict(self._counts)

    def mask(self, text: str) -> str:
        for category, pattern in _RULES:
            text = pattern.sub(
                lambda match, category=category: self._mask_match(match, category),
                text,
            )
        text = self._mask_known_values(text)
        # Names without a label, found by the local NER models. Each is masked
        # where it was found; a full name found once is also masked again
        # wherever it reappears, by the known-value pass below.
        for span in reversed(find_person_names(text)):
            placeholder = self._placeholder_for(span.text, "NAME")
            text = text[: span.start] + placeholder + text[span.end :]
        text = self._mask_known_values(text)
        # Last, so every full name in this text is already masked as itself.
        return self._mask_known_given_names(text)

    def _mask_known_values(self, text: str) -> str:
        # Mask known values that appear without the context a rule needs,
        # e.g. "Laura Beispiel" typed into the chat. Single-word names are
        # skipped because surnames such as "Beispiel" are also common words.
        for value, placeholder in sorted(
            self._placeholders.items(), key=lambda item: -len(item[0])
        ):
            if placeholder.startswith("[NAME_") and " " not in value:
                continue
            text = re.sub(rf"(?<!\w){re.escape(value)}(?!\w)", placeholder, text)
        return text

    def _mask_known_given_names(self, text: str) -> str:
        """Mask the given names of people already known, standing alone.

        "Mira" for "Mira Mustermann" from a saved letter, even where no model
        or list would find it. A given name followed by a capitalized word is
        left alone: that word may be the surname of another person with the
        same given name, who is then masked as a person of their own.
        """

        def replace(match: re.Match[str], placeholder: str) -> str:
            following = re.match(r"\s+([^\W\d_])", text[match.end() :])
            if following is not None and following.group(1).isupper():
                return match.group(0)
            return placeholder

        for given, placeholder in self._known_given_names().items():
            text = re.sub(
                rf"(?<![\w-]){re.escape(given)}(?![\w-])",
                lambda match, placeholder=placeholder: replace(match, placeholder),
                text,
            )
        return text

    def _known_given_names(self) -> dict[str, str]:
        """The first names of known full names, with their full name's placeholder.

        A first name shared by two known people, a short one, one that is
        not capitalized, or one that is also an everyday word is left out.
        """
        owners: dict[str, set[str]] = {}
        for value, placeholder in self._placeholders.items():
            words = value.split()
            if not placeholder.startswith("[NAME_") or len(words) < 2:
                continue
            given = words[0]
            if (
                len(given) < 3
                or not given[0].isupper()
                or given.casefold() in AMBIGUOUS
                or given.casefold() in SENTENCE_OPENERS
            ):
                continue
            owners.setdefault(given, set()).add(placeholder)
        return {given: next(iter(found)) for given, found in owners.items() if len(found) == 1}

    def state(self) -> dict:
        """What the masker has learned, to go on with the same placeholders
        later. It holds the real values: keep it only where they may be."""
        return {
            "placeholders": dict(self._placeholders),
            "originals": dict(self._originals),
            "counts": dict(self._counts),
        }

    def restore(self, state: dict) -> None:
        """Take over a state(), in place of what this masker has learned."""
        self._placeholders = dict(state["placeholders"])
        self._originals = dict(state["originals"])
        self._counts = Counter(state["counts"])

    def unmask(self, text: str) -> str:
        """Restore original values for local display only.

        A placeholder inside a web address stays a placeholder: a letter could
        make the model write a link that carries the real value to a server.
        """

        def restore(match: re.Match[str]) -> str:
            if match.group("url"):
                return match.group(0)
            return self._originals.get(match.group(0), match.group(0))

        return _UNMASKABLE.sub(restore, text)

    def unmask_for_display(self, text: str) -> str:
        """Model text made safe to show as Markdown, with the original values.

        Images become their description and links their text, so nothing the
        model wrote makes the browser load or open an address.
        """
        return self.unmask(without_links(text))

    def adopt(self, masked_text: str, source_masker: "PiiMasker") -> str:
        """Relabel text masked by source_masker with this masker's placeholders.

        The values stay hidden; only the placeholder names change, so a person
        found in both texts gets the same placeholder in both.
        """

        def relabel(match: re.Match[str]) -> str:
            value = source_masker._originals.get(match.group(0))
            if value is None:
                return match.group(0)
            return self._placeholder_for(value, match.group("category"))

        return re.sub(r"\[(?P<category>[A-Z_]+)_\d+\]", relabel, masked_text)

    def _mask_match(self, match: re.Match[str], category: str) -> str:
        has_value_group = "value" in match.re.groupindex
        value = match.group("value") if has_value_group else match.group(0)
        if category == "CARD" and not _luhn_valid(re.sub(r"\D", "", value)):
            return match.group(0)

        placeholder = self._placeholder_for(value.strip(), category)
        if not has_value_group:
            return placeholder
        start = match.start("value") - match.start()
        end = match.end("value") - match.start()
        return match.group(0)[:start] + placeholder + match.group(0)[end:]

    def _placeholder_for(self, value: str, category: str) -> str:
        if value in self._placeholders:
            return self._placeholders[value]
        if category == "NAME" and " " not in value:
            # "Frau Beispiel" refers to the "Laura Beispiel" found earlier.
            for known_value, placeholder in self._placeholders.items():
                if placeholder.startswith("[NAME_") and known_value.endswith(
                    f" {value}"
                ):
                    self._placeholders[value] = placeholder
                    return placeholder
            # "Laura" alone refers to her too, if only one Laura is known.
            if (placeholder := self._known_given_names().get(value)) is not None:
                self._placeholders[value] = placeholder
                return placeholder

        self._counts[category] += 1
        placeholder = f"[{category}_{self._counts[category]}]"
        self._placeholders[value] = placeholder
        self._originals[placeholder] = value
        return placeholder
