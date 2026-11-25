"""Tools the chat model can call, and what they return.

The graph that runs them is in chat_graph.py, the model's prompt in
chat_prompt.py, and the checks on its answers in answer_checks.py.

Every tool result passes through the chat's PiiMasker before it is returned
to the model, so tools never send personal data to OpenRouter. The only
exception is the fixed reference content of review_my_insurance, which
contains no personal data. Excerpts and tool results are untrusted:
instruction-like phrases in them are removed before the model sees them.
"""

import calendar
import json
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
from langchain_core.tools import BaseTool, tool
from langchain_openai import OpenAIEmbeddings

from document_assistant.calendar_store import (
    DEFAULT_REMINDER_DAYS,
    REMINDER_DAY_OPTIONS,
    list_calendar_events,
)
from document_assistant.document_embeddings import embed_query
from document_assistant.document_extraction import (
    CALCULATED_DATE_NOTE,
    DocumentExtraction,
    load_extraction,
)
from document_assistant.document_search import (
    embed_saved_documents,
    rank_saved_documents,
    saved_document_passages,
)
from document_assistant.document_store import (
    DATABASE_PATH,
    get_document,
    list_documents,
    list_saved_extractions,
)
from document_assistant.holiday_api import (
    HolidayFetcher,
    build_working_day_tool,
    fetch_holidays,
)
from document_assistant.insurance_review import REVIEW_REFERENCE_KEYS, review_insurance
from document_assistant.knowledge_base import (
    KNOWLEDGE_DIRECTORY,
    KNOWLEDGE_NOTICE,
    search_knowledge,
)
from document_assistant.pii_masking import PiiMasker
from document_assistant.rag_trace import RetrievalTrace

SEARCH_RESULT_DOCUMENTS = 3
# A notice from an authority sent by post counts as delivered on the
# fourth day after it was posted (since 2025; three days before).
POSTAL_DELIVERY_DAYS = 4
POSTAL_DELIVERY_RULE = (
    "A notice sent by post counts as delivered on the fourth day after the "
    "date on it (§ 122 Abs. 2 AO, § 41 Abs. 2 VwVfG); the period runs from "
    "that day."
)
TOOL_LABELS = {
    "search_saved_documents": "Searched saved documents",
    "list_due_dates": "Listed due dates",
    "calculate_date": "Calculated a date",
    "check_working_day": "Checked public holidays",
    "look_up_household_rules": "Looked up reference notes",
    "review_my_insurance": "Reviewed your insurance",
    "suggest_calendar_entry": "Suggested a calendar entry",
    "remember_about_user": "Suggested something to remember",
}
# The one tool that prepares an action. It never writes: the chat shows its
# suggestion with a button, and only the user's click adds the entry.
CALENDAR_SUGGESTION_TOOL = "suggest_calendar_entry"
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


@dataclass(frozen=True)
class CalendarSuggestion:
    """A calendar entry the model suggested; the user decides whether to add it."""

    due_date: date
    title: str
    # A filename, or CHAT_DOCUMENT_NAME when it belongs to no document.
    document: str
    page: int | None
    remind_days_before: int


def find_calendar_document(
    name: str,
    current_document: CurrentDocument | None,
    database_path: Path = DATABASE_PATH,
) -> tuple[str, str] | None:
    """The (document_id, filename) a suggested entry belongs to.

    Without a name it is the document open in the chat, or no document.
    Returns None when a name is given and no document has it.
    """
    wanted = name.strip().lower()
    if current_document is not None and wanted in (
        "",
        current_document.filename.lower(),
    ):
        return current_document.document_id, current_document.filename
    if wanted in ("", CHAT_DOCUMENT_NAME.lower()):
        return CHAT_DOCUMENT_ID, CHAT_DOCUMENT_NAME
    for document in list_documents(database_path):
        if document.filename.lower() == wanted:
            return document.document_id, document.filename
    return None


def suggestion_in_calendar(
    document_id: str,
    suggestion: CalendarSuggestion,
    database_path: Path = DATABASE_PATH,
) -> bool:
    """Whether the calendar already holds this deadline.

    For a document, an entry on the same date counts, because the model may
    word the title differently from the entry the user added.
    """
    return any(
        event.due_date == suggestion.due_date
        and (document_id != CHAT_DOCUMENT_ID or event.title == suggestion.title)
        for event in list_calendar_events(database_path, document_id=document_id)
    )


def parse_calendar_suggestion(result: str) -> CalendarSuggestion | None:
    """Read a suggest_calendar_entry result; None if it suggests nothing."""
    try:
        data = json.loads(result)
        return CalendarSuggestion(
            due_date=date.fromisoformat(data["date"]),
            title=str(data["title"]),
            document=str(data["document"]),
            page=int(data["page"]) if data.get("page") else None,
            remind_days_before=int(data["remind_days_before"]),
        )
    except (ValueError, KeyError, TypeError):
        return None


DateUnit = Literal["days", "weeks", "months", "years"]


# Models also send singular or German units, such as "month" or "Monate".
_UNIT_ALIASES = {
    "day": "days", "tag": "days", "tage": "days",
    "week": "weeks", "woche": "weeks", "wochen": "weeks",
    "month": "months", "monat": "months", "monate": "months",
    "year": "years", "jahr": "years", "jahre": "years",
}


def _date_unit(unit: str) -> DateUnit:
    normalized = unit.strip().lower()
    normalized = _UNIT_ALIASES.get(normalized, normalized)
    if normalized not in DateUnit.__args__:
        raise ValueError(f"Unknown unit {unit!r}; use days, weeks, months, or years.")
    return normalized


def add_to_date(start: date, amount: int, unit: str) -> date:
    unit = _date_unit(unit)
    if unit == "days":
        return start + timedelta(days=amount)
    if unit == "weeks":
        return start + timedelta(weeks=amount)
    months = amount * 12 if unit == "years" else amount
    month_index = start.month - 1 + months
    year, month = start.year + month_index // 12, month_index % 12 + 1
    # 31 January plus one month is the last day of February.
    return date(year, month, min(start.day, calendar.monthrange(year, month)[1]))


YEARLY_DATE_NOTE = " (comes back every year; the letter shows {written})"
# An insurance renews for another year unless it is cancelled (§ 11 VVG), so
# its cancellation deadline, the end of its period, and its renewal come back
# every year. A right to cancel because of a price rise does not come back.
_YEARLY_DEADLINE = re.compile(
    r"\bcancel|\brenew|\bend of (?:the )?(?:current )?(?:insurance )?(?:period|year)", re.IGNORECASE
)
_ONE_OFF_DEADLINE = re.compile(r"\bincrease|\bprice|\bpremium change|\bdue to\b|\bspecial", re.IGNORECASE)
_YEARLY_DATE_NOTE = re.compile(r" \(comes back every year; the letter shows [\d.]+\)$")


def repeats_yearly(document_type: str, description: str) -> bool:
    """Whether a deadline of a saved letter comes back every year."""
    return (
        document_type == "insurance"
        and bool(_YEARLY_DEADLINE.search(description))
        and not _ONE_OFF_DEADLINE.search(description)
    )


def next_yearly_deadlines(extraction_json: str | None, today: date) -> list[dict]:
    """Each yearly deadline a letter shows only for an earlier year, with its next date.

    For example {"deadline": "Cancellation must be received by this date",
    "letter_shows": "2024-09-30", "next": "2027-09-30"}. The check of an
    answer uses them to send back an answer that gives the past date; the
    passages the grader and the model read stay as the letter has them.
    """
    if not extraction_json:
        return []
    extraction = load_extraction(extraction_json)
    moved = next_yearly_dates(extraction, today)
    return [
        {
            "deadline": _without_note(due.description),
            "letter_shows": due.date,
            "next": moved[due.date].isoformat(),
        }
        for due in extraction.due_dates
        if due.date in moved
    ]


def next_yearly_dates(extraction: DocumentExtraction, today: date) -> dict[str, date]:
    """The past yearly dates of a letter, as ISO dates, and their next dates.

    All of them move by the same number of years: the years the first of
    them, usually the cancellation deadline, needs to reach today. So a
    deadline of 30.09.2024 and the end of the period of 31.12.2024 become
    30.09.2027 and 31.12.2027, one cycle, not 30.09.2027 and 31.12.2026.
    """
    past = []
    for due in extraction.due_dates:
        try:
            written = date.fromisoformat(due.date)
        except ValueError:
            continue
        if written < today and repeats_yearly(extraction.document_type, due.description):
            past.append(written)
    if not past:
        return {}
    first = min(past)
    years = next_yearly_date(first, today).year - first.year
    return {written.isoformat(): add_to_date(written, years, "years") for written in past}


def yearly_deadline_dates(results: list[dict]) -> dict[str, str]:
    """The past yearly deadlines of search_library() results and their next dates."""
    return {
        deadline["letter_shows"]: deadline["next"]
        for result in results
        for deadline in result.get("next_yearly_deadlines", [])
    }


def next_yearly_date(due: date, today: date) -> date:
    """The first date on or after today on due's day and month, counted in years."""
    years = 0
    while add_to_date(due, years, "years") < today:
        years += 1
    return add_to_date(due, years, "years")


def _without_note(description: str) -> str:
    return _YEARLY_DATE_NOTE.sub("", description).removesuffix(CALCULATED_DATE_NOTE)


def collect_due_dates(
    current_document: CurrentDocument | None,
    today: date,
    database_path: Path = DATABASE_PATH,
) -> list[dict]:
    """Calendar events plus due dates of documents not yet in the calendar."""
    items = []
    in_calendar = set()
    for event in list_calendar_events(database_path):
        in_calendar.add((event.document_id, event.due_date.isoformat()))
        in_calendar.add((event.document_id, event.title))
        items.append(
            {
                "date": event.due_date,
                "description": event.title,
                "document": event.filename,
                "page": event.page,
                "in_calendar": True,
                "done": event.done,
            }
        )

    extractions = [
        (document_id, filename, load_extraction(extraction_json))
        for document_id, filename, extraction_json in list_saved_extractions(
            database_path
        )
    ]
    if current_document is not None and current_document.extraction is not None:
        extractions.append(
            (
                current_document.document_id,
                current_document.filename,
                current_document.extraction,
            )
        )
    seen = set()
    for document_id, filename, extraction in extractions:
        for due in extraction.due_dates:
            key = (document_id, due.date)
            if (
                key in seen
                or key in in_calendar
                or (document_id, _without_note(due.description)) in in_calendar
            ):
                continue
            seen.add(key)
            try:
                due_date = date.fromisoformat(due.date)
            except ValueError:
                continue
            description = due.description
            moved = next_yearly_dates(extraction, today)
            if due.date in moved:
                # A letter may show the deadline of an earlier year; the
                # one that matters is the next one.
                written = due_date
                due_date = moved[due.date]
                description += YEARLY_DATE_NOTE.format(written=f"{written:%d.%m.%Y}")
            items.append(
                {
                    "date": due_date,
                    "description": description,
                    "document": filename,
                    "page": due.page,
                    "in_calendar": False,
                    "done": False,
                }
            )
    for item in items:
        item["days_from_today"] = (item["date"] - today).days
    return sorted(items, key=lambda item: item["date"])


def search_library(
    embeddings: OpenAIEmbeddings,
    embedding_model: str,
    pii_masker: PiiMasker,
    query: str,
    database_path: Path = DATABASE_PATH,
    query_vector: np.ndarray | None = None,
    today: date | None = None,
) -> list[dict]:
    """Return the best-matching saved documents with their best passages.

    Passages carry pii_masker's placeholders; the other fields are not yet
    masked. Pass query_vector when the query is already embedded. today
    decides which yearly deadlines lie in the past.
    """
    today = today or date.today()
    embed_saved_documents(embeddings, embedding_model, database_path)
    if query_vector is None:
        query_vector = embed_query(embeddings, pii_masker, query)
    results = []
    for hit in rank_saved_documents(
        query_vector, embedding_model, SEARCH_RESULT_DOCUMENTS, database_path
    ):
        document = get_document(hit.document_id, database_path)
        if document is None:
            continue
        passages, document_masker = saved_document_passages(
            embeddings,
            embedding_model,
            hit.document_id,
            query_vector,
            database_path=database_path,
        )
        results.append(
            {
                "document": document.filename,
                "category": document.category,
                "saved_on": document.saved_at[:10],
                "relevance": round(hit.score, 2),
                # Same person, same placeholder as in the chat.
                "passages": [
                    pii_masker.adopt(passage, document_masker)
                    for passage, _ in passages
                ],
                "passage_similarity": [round(score, 3) for _, score in passages],
                "next_yearly_deadlines": next_yearly_deadlines(
                    document.extraction_json, today
                ),
            }
        )
    return results


def library_excerpts(results: list[dict], pii_masker: PiiMasker) -> list[str]:
    """Format search_library() results as masked excerpts for the prompt."""
    return [
        pii_masker.mask(
            f"Document: {result['document']} (category {result['category']}, "
            f"saved {result['saved_on']})\n"
        )
        + passage
        for result in results
        for passage in result["passages"]
    ]


def library_overview(
    pii_masker: PiiMasker, database_path: Path = DATABASE_PATH
) -> str:
    """List the saved documents with their kind, masked, for the prompt.

    With this list the model can tell that a letter the user asks about is
    not saved, instead of answering from a similar document.
    """
    kinds = {}
    for document_id, _, extraction_json in list_saved_extractions(database_path):
        extraction = load_extraction(extraction_json)
        detail = next(
            (
                str(value)
                for field in ("insurance_type", "service", "tax_type")
                if (value := getattr(extraction, field, None))
            ),
            None,
        )
        kinds[document_id] = extraction.document_type + (f": {detail}" if detail else "")
    lines = [
        f"- {document.filename} (category {document.category}"
        + (f"; {kinds[document.document_id]}" if document.document_id in kinds else "")
        + f"; saved {document.saved_at[:10]})"
        for document in list_documents(database_path)
    ]
    return pii_masker.mask("\n".join(lines)) if lines else "(none)"


def build_chat_tools(
    embeddings: OpenAIEmbeddings,
    embedding_model: str,
    pii_masker: PiiMasker,
    current_document: CurrentDocument | None,
    today: date,
    database_path: Path = DATABASE_PATH,
    knowledge_directory: Path = KNOWLEDGE_DIRECTORY,
    fetch_holidays: HolidayFetcher = fetch_holidays,
) -> list[BaseTool]:
    def masked_json(value: object) -> str:
        return pii_masker.mask(json.dumps(value, ensure_ascii=False, default=str))

    @tool
    def search_saved_documents(query: str) -> str:
        """Search the user's saved document library by meaning.

        Use this when the question is about other or earlier documents, for
        example "Did I get a letter about my car insurance before?". Returns
        the best-matching documents with relevant passages and page numbers.

        Args:
            query: What to look for, in a few words.
        """
        results = search_library(
            embeddings, embedding_model, pii_masker, query, database_path, today=today
        )
        if not results:
            return "The library has no saved documents."
        return masked_json(results)

    @tool
    def list_due_dates(from_date: str, to_date: str) -> str:
        """List deadlines and due dates across all documents and the calendar.

        Includes dates the user added to the calendar and due dates found in
        saved documents and the current document. Use this for questions such
        as "What do I have to pay this month?".

        Args:
            from_date: First date to include, YYYY-MM-DD.
            to_date: Last date to include, YYYY-MM-DD.
        """
        start, end = date.fromisoformat(from_date), date.fromisoformat(to_date)
        items = [
            item | {"date": item["date"].isoformat()}
            for item in collect_due_dates(current_document, today, database_path)
            if start <= item["date"] <= end
        ]
        if not items:
            return (
                f"No due dates between {from_date} and {to_date} in the "
                "calendar or the extracted document details. A letter may "
                "still state a deadline in its text: check the excerpts or "
                "call search_saved_documents before saying there is none."
            )
        return masked_json(items)

    @tool
    def calculate_date(
        start_date: str,
        amount: int,
        unit: str,
        from_postal_delivery: bool = False,
    ) -> str:
        """Add or subtract a period from a date. Always use this for date
        arithmetic, for example a deadline "within one month of receipt".

        Args:
            start_date: The date to start from, YYYY-MM-DD.
            amount: How many units to add; negative to go back in time.
            unit: The unit of amount: days, weeks, months, or years.
            from_postal_delivery: True when the period runs from the
                delivery of a notice from an authority (a tax office,
                an agency) sent by post and start_date is the date on
                the notice. The tool then first adds the four days
                after which such a notice counts as delivered, and
                counts the period from that day.
        """
        start = date.fromisoformat(start_date)
        report: dict = {}
        if from_postal_delivery:
            start = start + timedelta(days=POSTAL_DELIVERY_DAYS)
            report["counts_as_delivered"] = start.isoformat()
            report["delivery_rule"] = POSTAL_DELIVERY_RULE
        result = add_to_date(start, amount, unit)
        return json.dumps(
            report
            | {
                "result_date": result.isoformat(),
                "weekday": result.strftime("%A"),
                "days_from_today": (result - today).days,
            }
        )

    @tool
    def look_up_household_rules(query: str) -> str:
        """Look up general German rules for household paperwork in curated
        reference notes: insurance, electricity and gas, tax, rental, bills
        and reminders.

        Use this when the user asks about their rights, notice or objection
        periods, or what they can do, for example "Can I cancel after this
        premium increase?" or "How long do I have to object to this tax
        notice?". Returns note sections with their legal sources.

        Args:
            query: The rule to look up, in a few words.
        """
        sections = search_knowledge(
            embeddings,
            embedding_model,
            pii_masker,
            query,
            directory=knowledge_directory,
            database_path=database_path,
        )
        if not sections:
            return "No reference notes are available."
        return masked_json(
            {
                "notice": KNOWLEDGE_NOTICE,
                "notes": [
                    {"note": f"{section.topic} - {section.title}", "text": section.body}
                    for section in sections
                ],
            }
        )

    @tool
    def review_my_insurance() -> str:
        """Review the user's insurance from their saved insurance letters.

        Use this when the user asks which insurance they have or need,
        whether they are missing or paying twice for cover, whether to
        switch, or where to compare new insurance. Returns the policies
        found (type, premium, coverage, deductible, upcoming deadlines),
        mandatory and recommended cover with no saved letter, possible
        double cover, cancellation deadlines in the next 90 days, a
        checklist for comparing offers, and comparison platforms.
        """
        current = (
            (
                current_document.document_id,
                current_document.filename,
                current_document.extraction,
            )
            if current_document is not None
            and current_document.extraction is not None
            else None
        )
        review = review_insurance(today, current, database_path)
        # Only the part built from the user's letters can hold personal
        # data. The fixed reference content is added unmasked, because the
        # name recogniser mistakes words such as "Check24" for names.
        reference = {key: review.pop(key) for key in REVIEW_REFERENCE_KEYS}
        masked = json.loads(masked_json(review))
        for section in ("policies", "possible_double_cover"):
            for masked_item, item in zip(masked[section], review[section]):
                masked_item["cover"] = item["cover"]
        return json.dumps(masked | reference, ensure_ascii=False)

    @tool
    def suggest_calendar_entry(
        due_date: str,
        title: str,
        document: str = "",
        page: int | None = None,
        remind_days_before: int = DEFAULT_REMINDER_DAYS,
    ) -> str:
        """Suggest a deadline for the user's calendar.

        Use this when the user asks to add, save, note, or be reminded of a
        deadline. It does not add anything: the user sees the suggestion
        with an "Add to calendar" button and decides. Take the date from a
        document, from list_due_dates or calculate_date, or from the user's
        own words; never invent one.

        Args:
            due_date: The deadline, YYYY-MM-DD.
            title: What is due, in a few words, in the user's language.
            document: The filename of the document the deadline comes from;
                empty for the document in this chat or for no document.
            page: The page of the document that states the deadline, if known.
            remind_days_before: Days before the deadline to remind the user:
                1, 3, 7, or 14.
        """
        parsed_date = date.fromisoformat(due_date)
        if parsed_date < today:
            raise ValueError(f"{due_date} is in the past; a reminder is no use.")
        title = " ".join(title.split())
        if not title:
            raise ValueError("Give the entry a short title.")
        if remind_days_before not in REMINDER_DAY_OPTIONS:
            raise ValueError(
                "remind_days_before must be one of "
                f"{', '.join(map(str, REMINDER_DAY_OPTIONS))}."
            )
        # Filenames and titles reach the model masked.
        found = find_calendar_document(
            pii_masker.unmask(document), current_document, database_path
        )
        if found is None:
            raise ValueError(
                f"No saved document is called {document!r}. Use a filename "
                "from the list of saved documents, or leave document empty."
            )
        document_id, filename = found
        suggestion = CalendarSuggestion(
            parsed_date, pii_masker.unmask(title), filename, page, remind_days_before
        )
        if suggestion_in_calendar(document_id, suggestion, database_path):
            return "This deadline is already in the user's calendar."
        return masked_json(
            {
                "status": "waiting for the user",
                "note": (
                    "Nothing was added. The user sees this suggestion with an "
                    "'Add to calendar' button; tell them to check the date "
                    "and press it to confirm."
                ),
                "date": parsed_date.isoformat(),
                "title": title,
                "document": filename,
                "page": page,
                "remind_days_before": remind_days_before,
                "days_from_today": (parsed_date - today).days,
            }
        )

    return [
        search_saved_documents,
        list_due_dates,
        calculate_date,
        # The one tool that asks a service on the internet; it sends a year.
        build_working_day_tool(today, fetch_holidays),
        look_up_household_rules,
        review_my_insurance,
        suggest_calendar_entry,
    ]
