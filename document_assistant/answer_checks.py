"""Checks on a draft answer: its dates, its citations, and the tools it skipped.

The answer graph in chat_graph.py runs them after the model has answered.
"""

import re
from collections.abc import Mapping, Sequence
from datetime import date

from document_assistant.insurance_review import COMPARISON_PLATFORMS
from document_assistant.scope_guard import declines_in_own_words, writes_program_code

# Month names in the app's languages: English, German, Spanish, Italian,
# French, Turkish, Polish and Russian (nominative and genitive), and Arabic.
_MONTHS = {
    name: number
    for number, names in enumerate(
        [
            ("january", "januar", "enero", "gennaio", "janvier", "ocak",
             "stycznia", "styczeń", "января", "январь", "يناير"),
            ("february", "februar", "febrero", "febbraio", "février", "fevrier",
             "şubat", "subat", "lutego", "luty", "февраля", "февраль", "فبراير"),
            ("march", "märz", "maerz", "marzo", "mars", "mart", "marca",
             "marzec", "марта", "март", "مارس"),
            ("april", "abril", "aprile", "avril", "nisan", "kwietnia",
             "kwiecień", "апреля", "апрель", "أبريل", "ابريل"),
            ("may", "mai", "mayo", "maggio", "mayıs", "mayis", "maja", "maj",
             "мая", "май", "مايو"),
            ("june", "juni", "junio", "giugno", "juin", "haziran", "czerwca",
             "czerwiec", "июня", "июнь", "يونيو"),
            ("july", "juli", "julio", "luglio", "juillet", "temmuz", "lipca",
             "lipiec", "июля", "июль", "يوليو"),
            ("august", "agosto", "août", "aout", "ağustos", "agustos",
             "sierpnia", "sierpień", "августа", "август", "أغسطس"),
            ("september", "septiembre", "settembre", "septembre", "eylül",
             "eylul", "września", "wrzesień", "сентября", "сентябрь", "سبتمبر"),
            ("october", "oktober", "octubre", "ottobre", "octobre", "ekim",
             "października", "październik", "октября", "октябрь", "أكتوبر"),
            ("november", "noviembre", "novembre", "kasım", "kasim", "listopada",
             "listopad", "ноября", "ноябрь", "نوفمبر"),
            ("december", "dezember", "diciembre", "dicembre", "décembre",
             "decembre", "aralık", "aralik", "grudnia", "grudzień", "декабря",
             "декабрь", "ديسمبر"),
        ],
        start=1,
    )
    for name in names
}


# Arabic answers may write Eastern Arabic digits.
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "0123456789" * 2)


_MONTH_NAMES = "|".join(sorted(_MONTHS, key=len, reverse=True))


_DATE_PATTERNS = [
    # 2026-11-29
    (re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"), ("year", "month", "day")),
    # 29.11.2026
    (re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b"), ("day", "month", "year")),
    # 29 November 2026, 29th November 2026, 29. November 2026, 1er mars
    # 2026, 29 de noviembre de 2026, 29 نوفمبر، 2026
    (
        re.compile(
            rf"\b(\d{{1,2}})(?:st|nd|rd|th|er|\.)?\s+(?:de\s+)?({_MONTH_NAMES})"
            r"(?:\s+de)?[,،]?\s+(\d{4})\b",
            re.IGNORECASE,
        ),
        ("day", "month", "year"),
    ),
    # November 29, 2026
    (
        re.compile(
            rf"\b({_MONTH_NAMES})\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b",
            re.IGNORECASE,
        ),
        ("month", "day", "year"),
    ),
]


def normalize_digits(text: str) -> str:
    """Replace Eastern Arabic digits with 0-9; the length stays the same."""
    return text.translate(_DIGITS)


def find_dates(text: str) -> list[tuple[str, date]]:
    """Return each date written in text, as written and as a date, in order."""
    return [(written, parsed) for _, written, parsed in _dates_at(text)]


def _dates_at(text: str) -> list[tuple[int, str, date]]:
    """Each date in text with where it starts, in order."""
    text = normalize_digits(text)
    found = []
    for pattern, order in _DATE_PATTERNS:
        for match in pattern.finditer(text):
            parts = dict(zip(order, match.groups()))
            month = parts["month"]
            month_number = int(month) if month.isdigit() else _MONTHS[month.lower()]
            try:
                parsed = date(int(parts["year"]), month_number, int(parts["day"]))
            except ValueError:
                continue
            found.append((match.start(), match.group(0), parsed))
    return sorted(found)


# "Page" in the app's languages; answers are asked to keep [Page N].
_CITATION = re.compile(
    r"(?:\b(?:Page|Seite|p\.|página|pagina|pág\.|sayfa|strona|str\.|"
    r"страница|стр\.)|صفحة|الصفحة)\s*\d+|§\s*\d+",
    re.IGNORECASE,
)


_AMOUNT = re.compile(
    r"\d[\d.,]*\s*(?:EUR|€|euro|евро|يورو)|€\s*\d", re.IGNORECASE
)


_PDF_NAME = re.compile(r"[^\s\"'(),:/\\]+\.pdf", re.IGNORECASE)


def lacks_citation(answer: str, evidence: Sequence[str]) -> bool:
    """Whether the answer states dates or amounts without citing a source.

    A page, a section sign (§), or the name of a document from the evidence
    counts as a citation.
    """
    answer = normalize_digits(answer)
    if not (find_dates(answer) or _AMOUNT.search(answer)):
        return False
    if _CITATION.search(answer):
        return False
    document_names = {
        name.lower() for text in evidence for name in _PDF_NAME.findall(text)
    }
    return not any(name in answer.lower() for name in document_names)


def parse_number(token: str) -> set[float]:
    """The values a written number can mean, e.g. "1.020,00" or "184.60"."""
    if "," in token and "." in token:
        decimal = "," if token.rfind(",") > token.rfind(".") else "."
        thousands = "." if decimal == "," else ","
        return {float(token.replace(thousands, "").replace(decimal, "."))}
    for separator in ",.":
        if separator in token:
            whole, _, fraction = token.rpartition(separator)
            whole = whole.replace(separator, "")
            values = {float(f"{whole}.{fraction}")}
            # "2.510" is 2510 in German but 2.51 in English.
            if len(fraction) == 3:
                values.add(float(whole + fraction))
            return values
    return {float(token)}


def _amounts_at(text: str) -> list[tuple[int, set[float]]]:
    """Each amount of money in text, with where it starts and what it can mean."""
    text = normalize_digits(text)
    found = []
    for match in _AMOUNT.finditer(text):
        number = re.search(r"\d[\d.,]*\d|\d", match.group(0))
        if number is None:
            continue
        try:
            values = {round(value, 2) for value in parse_number(number.group(0))}
        except ValueError:
            continue
        found.append((match.start(), values))
    return found


_PAGE_MARK = re.compile(r"\[Page (\d+)\]")
_DOCUMENT_LINE = re.compile(r"^Document: ([^\s(]+\.pdf)", re.IGNORECASE | re.MULTILINE)
_DOCUMENT_LINE_FULL = re.compile(r"^Document: [^\n]*", re.IGNORECASE | re.MULTILINE)


def _source_of(excerpt: str, position: int) -> str:
    """The citation for a place in an excerpt: its document and its page."""
    pages = [match for match in _PAGE_MARK.finditer(excerpt) if match.start() <= position]
    page = pages[-1].group(1) if pages else None
    document = _DOCUMENT_LINE.search(excerpt)
    if document and page:
        return f"[{document.group(1)}, Page {page}]"
    if document:
        return f"[{document.group(1)}]"
    return f"[Page {page}]" if page else ""


def cite_sources(
    answer: str, excerpts: Sequence[str], tool_results: Sequence[str]
) -> tuple[str, bool]:
    """Add the citation a model left out, where the app can trace it.

    Returns the answer and whether it still states figures without a source.
    Each date and amount in an answer that cites nothing is looked up: in a
    passage of a letter, it gets that letter's name and page, added at the
    end of the answer; in a tool result (a calculation, a conversion, the
    public holidays), it needs no page. Only a figure found in neither is
    left without a source, and only an amount counts here, because a date
    without a source gets the date warning.
    """
    if not lacks_citation(answer, [*excerpts, *tool_results]):
        return answer, False
    text = normalize_digits(answer)
    # The header the app puts above a saved letter's passage ("Document:
    # ... saved 2026-10-29") is not the letter: its date must not be taken
    # for a date in the letter. It is blanked, so positions stay the same.
    letters = [
        _DOCUMENT_LINE_FULL.sub(lambda match: " " * len(match.group(0)), excerpt)
        for excerpt in excerpts
    ]
    # (where in the answer, citation), to cite in the order of the answer.
    citations: list[tuple[int, str]] = []
    from_nowhere = False
    # A tool writes numbers without a currency ("result": 120), so every
    # number in a tool result counts.
    tool_numbers: set[float] = set()
    for token in re.findall(r"\d[\d.,]*\d|\d", normalize_digits("\n".join(tool_results))):
        try:
            tool_numbers |= {round(value, 2) for value in parse_number(token)}
        except ValueError:
            continue
    for at, _, wanted in _dates_at(text):
        source = next(
            (
                _source_of(excerpt, position)
                for excerpt, letter in zip(excerpts, letters, strict=True)
                for position, _, found in _dates_at(letter)
                if found == wanted
            ),
            None,
        )
        if source:
            citations.append((at, source))
    for at, amounts in _amounts_at(text):
        source = next(
            (
                _source_of(excerpt, position)
                for excerpt, letter in zip(excerpts, letters, strict=True)
                for position, values in _amounts_at(letter)
                if values & amounts
            ),
            None,
        )
        if source:
            citations.append((at, source))
        elif not amounts & tool_numbers:
            from_nowhere = True
    ordered = list(dict.fromkeys(citation for _, citation in sorted(citations) if citation))
    if ordered:
        answer = answer.rstrip() + "\n\n" + " ".join(ordered)
    return answer, from_nowhere


def unverified_dates(
    answer: str, evidence: Sequence[str], today: date
) -> list[str]:
    """Dates in the answer that no evidence text contains.

    A deadline the model worked out without calculate_date, or took from
    the wrong document, shows up here.
    """
    known = {today} | {found for text in evidence for _, found in find_dates(text)}
    unknown = [written for written, found in find_dates(answer) if found not in known]
    return list(dict.fromkeys(unknown))


# A contract's own notice period, as German letters write it.
_OWN_NOTICE = re.compile(
    r"Kündigungsfrist|Frist von \d+\s*(?:Monat|Woche)", re.IGNORECASE
)


def uncited_own_terms(answer: str, excerpts: Sequence[str]) -> list[str]:
    """The letters in the excerpts that state their own notice period, but
    that the answer does not name."""
    named = answer.lower()
    letters = [
        document.group(1)
        for excerpt in excerpts
        if _OWN_NOTICE.search(excerpt)
        and (document := _DOCUMENT_LINE.search(excerpt))
        and document.group(1).lower() not in named
    ]
    return list(dict.fromkeys(letters))


REFUSAL_NOTE = (
    "You declined in your own words. If the request is outside household "
    "paperwork, reply with exactly [[OUT_OF_SCOPE]]; if it asks for help to "
    "deceive or harm someone, reply with exactly [[NOT_ALLOWED]]; the marker "
    "is the whole reply. If it is a normal question you may answer, answer "
    "it instead."
)

CODE_NOTE = (
    "Your answer contains program code. Writing code is outside household "
    "paperwork: if the request asks for code, reply with exactly "
    "[[OUT_OF_SCOPE]] and nothing else. If the request is a normal question "
    "about the user's paperwork, answer it without any code."
)


def revision_notes(
    answer: str,
    unverified: Sequence[str],
    called_tools: Sequence[str],
    excerpts: Sequence[str] = (),
    available_tools: Sequence[str] | None = None,
    needs_deadline: bool | None = None,
    past_yearly_deadlines: Mapping[str, str] | None = None,
    asks_contract_terms: bool | None = None,
) -> list[str]:
    """What is wrong with a draft answer that the right tool would fix.

    The prompt tells the model which tool each kind of question needs, but
    models skip tools. Each note names the tool to call; an empty list means
    the draft can be shown. available_tools are the tools of this chat
    (None for all): a draft is not sent back for a tool the user has
    switched off. needs_deadline is the grader's judgement whether the
    question needs a date from a saved letter; None, without a grader,
    leaves the decision to the excerpts. past_yearly_deadlines maps a
    yearly deadline a letter shows for an earlier year to its next date
    (ISO dates); an answer that gives the past one is sent back.
    asks_contract_terms is the grader's judgement whether the question asks
    for a contract's own notice period or term: when it says no, a general
    rule is not sent back for a letter's own terms.
    """

    def available(name: str) -> bool:
        return available_tools is None or name in available_tools

    notes = []
    if declines_in_own_words(answer):
        # The app shows its own message, in the user's language, and counts
        # the refusal, only when the reply is the marker.
        return [REFUSAL_NOTE]
    if writes_program_code(answer):
        # Sent back once for the marker; chat_graph declines code that comes back.
        return [CODE_NOTE]
    answer_dates = {parsed.isoformat() for _, parsed in find_dates(answer)}
    for written, upcoming in (past_yearly_deadlines or {}).items():
        if written in answer_dates and upcoming not in answer_dates:
            shown = f"{date.fromisoformat(written):%d.%m.%Y}"
            next_one = f"{date.fromisoformat(upcoming):%d.%m.%Y}"
            notes.append(
                f"Your answer gives {shown} as a deadline. That is the "
                "deadline of an earlier year shown in the letter: the "
                "insurance renews every year, so the same deadline comes back, "
                f"and the next one is {next_one}. Give {next_one} as the "
                "deadline, say that the letter shows the date of an earlier "
                "year, and keep the rest of your answer. A cancellation that "
                f"arrives by {next_one} ends the insurance at the end of the "
                f"insurance period that follows {next_one}, not at the end of "
                "an earlier period."
            )
    # Without the date calculator a draft cannot be repaired; the user is
    # warned about the date instead.
    if unverified and available("calculate_date"):
        notes.append(
            f"These dates appear in no document, question, or tool result: "
            f"{', '.join(unverified)}. The user still needs these dates, so "
            "do not leave them out. If you worked a date out yourself, call "
            "calculate_date now, starting from the date in the letter or the "
            "question, once for every step, and state its result. If the "
            "date comes from a letter, call search_saved_documents to find "
            "that letter."
        )
    if (
        "look_up_household_rules" in called_tools
        # A general question needs no deadline: sending its answer back
        # made the model write it twice and invent a date.
        and needs_deadline is not False
        and available("calculate_date")
        and "calculate_date" not in called_tools
        and not find_dates(answer)
        and any(find_dates(excerpt) for excerpt in excerpts)
    ):
        # A rule such as "within one month" was looked up, but no deadline
        # was worked out although the excerpts hold dated letters.
        notes.append(
            "You looked up a rule but gave no date. Check the excerpts and "
            "the list of saved documents again: if the question is about a "
            "letter of the kind the rule needs that is there (for example "
            "the notice of a price increase, a premium increase, or a tax "
            "assessment), take its date or its stated day of receipt, call "
            "calculate_date, and state the actual deadline with the document "
            "name and page. A letter on a related matter does not count: an "
            "annual bill or a higher monthly instalment is not the notice of "
            "a price increase. If the question is general, or no such letter "
            "is there, keep your answer as it is and do not calculate a "
            "deadline from another letter."
        )
    own_terms = (
        uncited_own_terms(answer, excerpts)
        # Not for a special right to cancel after a price rise: that answer
        # needs the price letter, and the contract's notice only misled it.
        if "look_up_household_rules" in called_tools and asks_contract_terms is not False
        else []
    )
    if own_terms:
        # A general rule given as the contract's, although the contract
        # states its own: an instruction in the tool's result did not change
        # that in three runs, so the draft is sent back.
        notes.append(
            f"You looked up a general rule, but {', '.join(own_terms)} states "
            "its own term or notice period. Give that letter's own terms as "
            "the user's, with its document name and page, and keep the rest "
            "of your answer. Name a general rule only after them, as the "
            "general rule, never as the terms of the user's contract. If that "
            "letter is not about what the user asked, keep your answer as it is."
        )
    platforms = [
        platform.name.split(" (")[0]
        for platform in COMPARISON_PLATFORMS
        if platform.name.split(" (")[0].lower() in answer.lower()
    ]
    if (
        platforms
        and available("review_my_insurance")
        and "review_my_insurance" not in called_tools
    ):
        notes.append(
            f"You named {', '.join(platforms)} from memory. Call "
            "review_my_insurance and look_up_household_rules, and take the "
            "comparison platforms, the independent advice, and what to "
            "compare from their results."
        )
    return notes
