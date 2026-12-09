"""Tools the chat model can call, and what they return.

The graph that runs them is in chat_graph.py, the model's prompt in
chat_prompt.py, and the checks on its answers in answer_checks.py. What
the tools work with is in library_search.py (the search of the saved
documents), due_dates.py (date arithmetic and the list of due dates),
and calendar_suggestions.py; an answer and its tool calls are in
chat_records.py.

Every tool result passes through the chat's PiiMasker before it is returned
to the model, so tools never send personal data to OpenRouter. The only
exception is the fixed reference content of review_my_insurance, which
contains no personal data. Excerpts and tool results are untrusted:
instruction-like phrases in them are removed before the model sees them.
"""

import json
from datetime import date, timedelta
from pathlib import Path

from langchain_core.tools import BaseTool, tool
from langchain_openai import OpenAIEmbeddings

from document_assistant.calendar_store import (
    DEFAULT_REMINDER_DAYS,
    REMINDER_DAY_OPTIONS,
)
from document_assistant.calendar_suggestions import CalendarSuggestion, find_calendar_document, suggestion_in_calendar
from document_assistant.chat_records import CurrentDocument
from document_assistant.document_store import DATABASE_PATH
from document_assistant.due_dates import add_to_date, collect_due_dates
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
from document_assistant.library_search import search_library
from document_assistant.pii_masking import PiiMasker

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
    # The tools of a business workspace (business_chat_tools.py).
    "list_business_invoices": "Listed business invoices",
    "sum_business_spending": "Added up supplier invoices",
    "list_business_deadlines": "Listed business deadlines",
    "review_business_contracts": "Reviewed contracts and insurance",
    "business_form_data": "Checked the data for a form",
    # The cash flow tools of a business workspace (cash_flow_assistant_tools.py).
    "get_cash_flow_summary": "Summed up the cash flow",
    "get_income_by_category": "Added up income by category",
    "get_expenses_by_category": "Added up expenses by category",
    "compare_financial_periods": "Compared two periods",
    "get_open_invoices": "Listed open invoices",
    "get_transaction_history": "Listed transactions",
}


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
            title: What is due, in a few words, in the user's language;
                for a payment, with the amount from the letter, such as
                "Pay the electricity back payment, 76,00 EUR".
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
