"""Every interface text that is translated, for the locale files and tests.

Texts passed to t() as literals are found in the source code. Texts that
reach t() through a variable, such as month names or tool labels, are
listed in dynamic_messages().

Write the list of texts to translate with:

    uv run python -m document_assistant.translation_messages > messages.json
"""

import ast
import calendar
import json
from pathlib import Path

PACKAGE_DIRECTORY = Path(__file__).resolve().parent


def static_messages() -> set[str]:
    messages = set()
    for path in PACKAGE_DIRECTORY.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "t"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                messages.add(node.args[0].value)
    return messages


def dynamic_messages() -> set[str]:
    from document_assistant.ai_errors import MESSAGES as AI_ERROR_MESSAGES
    from document_assistant.ai_events import ERROR_LABELS
    from document_assistant.analytics_ui import PERIODS
    from document_assistant.app_settings import ANSWER_STYLES, REFUSALS
    from document_assistant.business_actions_ui import DEADLINE_DONE_NOTE
    from document_assistant.business_classifier import VALUE_LABELS
    from document_assistant.business_dashboard_ui import NOT_ACCOUNTING
    from document_assistant.business_documents import (
        CATEGORY_LABELS,
        DIRECTION_LABELS,
        REVIEW_LABELS,
    )
    from document_assistant.business_events import (
        ACTION_KIND_LABELS,
        ACTIONS,
        BASIS_LABELS,
        CHANGE_LABELS,
        FLAGS,
        PAID_NOTE,
        PRIORITY_LABELS,
    )
    from document_assistant.business_events import PROBLEMS as EVENT_PROBLEMS
    from document_assistant.business_events import STATUS_LABELS as EVENT_STATUS_LABELS
    from document_assistant.business_events import TYPE_LABELS as EVENT_TYPE_LABELS
    from document_assistant.business_form_facts import PROFILE_SOURCE
    from document_assistant.business_form_specs import FORMS, OFFICIAL_WORDING
    from document_assistant.business_forms import BAD_TAX_ID, BLOCKERS
    from document_assistant.business_forms import PROBLEMS as FORM_PROBLEMS
    from document_assistant.business_forms import STATUS_LABELS as FORM_STATUS_LABELS
    from document_assistant.business_insights import RANGE_LABELS
    from document_assistant.business_profile import (
        ANSWER_LABELS,
        FIELDS,
        LEGAL_FORM_LABEL,
        PROBLEMS,
        TYPE_LABELS,
    )
    from document_assistant.calendar_ui import MONTH_NAMES, WEEKDAY_NAMES
    from document_assistant.cash_flow import ACCOUNT_LABELS as CASH_ACCOUNT_LABELS
    from document_assistant.cash_flow import CATEGORY_LABELS as CASH_CATEGORY_LABELS
    from document_assistant.cash_flow import CHANGE_LABELS as CASH_CHANGE_LABELS
    from document_assistant.cash_flow import FIELD_LABELS as CASH_FIELD_LABELS
    from document_assistant.cash_flow import PAYMENT_METHOD_LABELS, RECONCILIATION_LABELS, SOURCE_LABELS
    from document_assistant.cash_flow import PROBLEMS as CASH_PROBLEMS
    from document_assistant.cash_flow import TRANSFER_LABELS as CASH_TRANSFER_LABELS
    from document_assistant.cash_flow import TYPE_LABELS as CASH_TYPE_LABELS
    from document_assistant.cash_flow_categories import CATEGORY_PROBLEMS
    from document_assistant.cash_flow_categories import KIND_LABELS as CASH_KIND_LABELS
    from document_assistant.cash_flow_comparison import COMPARISON_NOTES, MEASURE_LABELS
    from document_assistant.cash_flow_comparison import MODE_LABELS as COMPARISON_MODE_LABELS
    from document_assistant.cash_flow_comparison_report import REPORT_LABEL, REPORT_TITLE
    from document_assistant.cash_flow_csv import FILE_PROBLEMS, MAPPED_FIELDS, MAPPING_PROBLEMS, ROW_PROBLEMS
    from document_assistant.cash_flow_dashboard import DASHBOARD_PROBLEMS, GAP_MESSAGES, MONTH_STATUS_LABELS
    from document_assistant.cash_flow_dashboard import PERIOD_LABELS as CASH_PERIOD_LABELS
    from document_assistant.cash_flow_import import IMPORT_NOTES, IMPORT_PROBLEMS
    from document_assistant.cash_flow_import import STATUS_LABELS as IMPORT_STATUS_LABELS
    from document_assistant.cash_flow_import_ui import SOURCE_LABELS as IMPORT_SOURCE_LABELS
    from document_assistant.cash_flow_plan_ui import PLAN_LABELS
    from document_assistant.cash_flow_queries import SORT_LABELS
    from document_assistant.cash_flow_recurring import FREQUENCY_LABELS, RECURRING_PROBLEMS
    from document_assistant.cash_flow_reports import TOTAL_LABELS as REPORT_TOTAL_LABELS
    from document_assistant.cash_flow_reports_ui import FILE_LABELS as REPORT_FILE_LABELS
    from document_assistant.cash_flow_ui import NOT_BOOKKEEPING
    from document_assistant.chat_tools import TOOL_LABELS
    from document_assistant.chat_ui import INSURANCE_REVIEW_QUESTION
    from document_assistant.contracts import CHANGE_LABELS as CONTRACT_CHANGE_LABELS
    from document_assistant.contracts import (
        CONTRACT_TYPE_LABELS,
        COST_LABELS,
        COVER_LABELS,
        DATE_LABELS,
        DOCUMENT_KIND_LABELS,
        PARTY_LABELS,
        PERIOD_LABELS,
        RISK_LABELS,
        TERM_LABELS,
    )
    from document_assistant.contracts_ui import NOT_ADVICE
    from document_assistant.conversation_store import CONVERSATION_KINDS
    from document_assistant.coverage_checks import FINDING_MESSAGES as COVERAGE_MESSAGES
    from document_assistant.coverage_checks import NOTES as COVERAGE_NOTES
    from document_assistant.coverage_checks import STATUS_LABELS as COVERAGE_STATUS_LABELS
    from document_assistant.document_chat_ui import (
        BUSINESS_SUGGESTIONS,
        DOCUMENT_SUGGESTIONS,
        FORM_SUGGESTIONS,
        LIBRARY_SUGGESTIONS,
    )
    from document_assistant.document_extraction import (
        DOCUMENT_TYPES,
        build_extraction_model,
    )
    from document_assistant.document_library_ui import ALL_CATEGORIES
    from document_assistant.evaluation_cases import METRIC_DESCRIPTIONS, METRICS
    from document_assistant.first_steps_ui import FIRST_STEPS
    from document_assistant.help_topics import GROUPS, MORE
    from document_assistant.help_ui import EXAMPLE_QUESTIONS, PAGE_QUESTIONS
    from document_assistant.insurance_review import PRIORITIES
    from document_assistant.invoice_cash_ui import DIRECTION_NOTE, DONE_NOTE, MATCH_NOTE, NOT_DONE_NOTE
    from document_assistant.invoice_checks import FINDING_MESSAGES
    from document_assistant.invoice_matching import REASON_LABELS as MATCH_REASON_LABELS
    from document_assistant.invoice_payments import PAYMENT_PROBLEMS, SETTLEMENT_LABELS
    from document_assistant.invoice_payments_ui import PROBLEM_LABELS as PAYMENT_FIELD_LABELS
    from document_assistant.invoices import FIELDS as INVOICE_FIELDS
    from document_assistant.invoices import KIND_LABELS as INVOICE_KINDS
    from document_assistant.invoices import (
        OTHER_LABELS,
        ROLE_LABELS,
        STATUS_LABELS,
        TREATMENT_LABELS,
    )
    from document_assistant.invoices import PROBLEMS as INVOICE_PROBLEMS
    from document_assistant.invoices_ui import DUE_DONE_NOTE
    from document_assistant.knowledge_base import KNOWLEDGE_NOTICE
    from document_assistant.prompt_injection import BLOCKED_QUESTION_MESSAGE
    from document_assistant.scope_guard import DECLINED_MESSAGES
    from document_assistant.tax_rules import TAX_RULES
    from document_assistant.token_usage import KIND_LABELS
    from document_assistant.tool_registry import BUILT_IN_TOOLS, BUSINESS_TOOLS
    from document_assistant.tool_visuals import MEMORY_STATUS
    from document_assistant.workflow_ui import (
        BUILDING_BLOCKS,
        DOCUMENT_STEPS,
        FORM_STEPS,
        GRAPH_STEPS,
    )

    workflow_steps = [*DOCUMENT_STEPS, *FORM_STEPS]
    field_titles = {
        field.title
        for document_type in DOCUMENT_TYPES
        for field in build_extraction_model(document_type).model_fields.values()
        if field.title
    }
    return {
        *MONTH_NAMES,
        *CASH_CATEGORY_LABELS.values(),
        *CASH_CHANGE_LABELS.values(),
        *CASH_FIELD_LABELS.values(),
        *PAYMENT_METHOD_LABELS.values(),
        *CASH_ACCOUNT_LABELS.values(),
        *CASH_TRANSFER_LABELS.values(),
        *RECONCILIATION_LABELS.values(),
        *SOURCE_LABELS.values(),
        *CASH_PROBLEMS,
        *CATEGORY_PROBLEMS,
        *RECURRING_PROBLEMS,
        *PAYMENT_PROBLEMS,
        DONE_NOTE,
        DEADLINE_DONE_NOTE,
        DUE_DONE_NOTE,
        NOT_DONE_NOTE,
        DIRECTION_NOTE,
        MATCH_NOTE,
        *MATCH_REASON_LABELS.values(),
        *SETTLEMENT_LABELS.values(),
        *PAYMENT_FIELD_LABELS.values(),
        *ROLE_LABELS.values(),
        *DASHBOARD_PROBLEMS,
        *GAP_MESSAGES,
        *MONTH_STATUS_LABELS.values(),
        *CASH_PERIOD_LABELS.values(),
        *COMPARISON_NOTES,
        *MEASURE_LABELS.values(),
        *COMPARISON_MODE_LABELS.values(),
        *CASH_KIND_LABELS.values(),
        *FREQUENCY_LABELS.values(),
        *PLAN_LABELS.values(),
        *CASH_TYPE_LABELS.values(),
        *SORT_LABELS.values(),
        NOT_BOOKKEEPING,
        REPORT_LABEL,
        REPORT_TITLE,
        *REPORT_TOTAL_LABELS,
        *REPORT_FILE_LABELS,
        *FILE_PROBLEMS,
        *MAPPING_PROBLEMS,
        *ROW_PROBLEMS,
        *MAPPED_FIELDS.values(),
        *IMPORT_PROBLEMS,
        *IMPORT_NOTES,
        *IMPORT_STATUS_LABELS.values(),
        *IMPORT_SOURCE_LABELS.values(),
        *VALUE_LABELS,
        *CATEGORY_LABELS.values(),
        *DIRECTION_LABELS.values(),
        *REVIEW_LABELS.values(),
        *ACTION_KIND_LABELS.values(),
        *(action for _, action in ACTIONS.values()),
        *BASIS_LABELS.values(),
        *CHANGE_LABELS.values(),
        *FLAGS,
        PAID_NOTE,
        *PRIORITY_LABELS.values(),
        *EVENT_PROBLEMS,
        *EVENT_STATUS_LABELS.values(),
        *EVENT_TYPE_LABELS.values(),
        *FINDING_MESSAGES,
        PROFILE_SOURCE,
        NOT_ACCOUNTING,
        *RANGE_LABELS.values(),
        BAD_TAX_ID,
        *BLOCKERS,
        *FORM_PROBLEMS,
        *FORM_STATUS_LABELS.values(),
        *(text for form in FORMS.values() for text in (form.title, form.note)),
        *(field.label for form in FORMS.values() for field in form.fields),
        *(field.help for form in FORMS.values() for field in form.fields if field.help),
        *(
            label
            for form in FORMS.values()
            for field in form.fields
            for _, label in field.options
            if label not in OFFICIAL_WORDING
        ),
        *CONTRACT_TYPE_LABELS.values(),
        *COST_LABELS.values(),
        *COVER_LABELS.values(),
        *DATE_LABELS.values(),
        *DOCUMENT_KIND_LABELS.values(),
        *PARTY_LABELS.values(),
        *PERIOD_LABELS.values(),
        *RISK_LABELS.values(),
        *TERM_LABELS.values(),
        *CONTRACT_CHANGE_LABELS.values(),
        NOT_ADVICE,
        *COVERAGE_MESSAGES,
        *COVERAGE_NOTES.values(),
        *COVERAGE_STATUS_LABELS.values(),
        *(field.label for field in INVOICE_FIELDS),
        *INVOICE_KINDS.values(),
        *OTHER_LABELS.values(),
        *STATUS_LABELS.values(),
        *TREATMENT_LABELS.values(),
        *INVOICE_PROBLEMS,
        *(field.label for field in FIELDS),
        *TYPE_LABELS.values(),
        *ANSWER_LABELS.values(),
        LEGAL_FORM_LABEL,
        *PROBLEMS,
        *WEEKDAY_NAMES,
        # calculate_date returns the weekday in English.
        *calendar.day_name,
        *TOOL_LABELS.values(),
        *KIND_LABELS.values(),
        *(tool.description for tool in (*BUILT_IN_TOOLS, *BUSINESS_TOOLS)),
        *(tool.internet for tool in BUILT_IN_TOOLS if tool.internet),
        *PRIORITIES,
        INSURANCE_REVIEW_QUESTION,
        *DOCUMENT_SUGGESTIONS,
        *FORM_SUGGESTIONS,
        *LIBRARY_SUGGESTIONS,
        *BUSINESS_SUGGESTIONS,
        *CONVERSATION_KINDS.values(),
        *(document_type.label for document_type in DOCUMENT_TYPES.values()),
        *field_titles,
        ALL_CATEGORIES,
        *EXAMPLE_QUESTIONS,
        *(question for questions in PAGE_QUESTIONS.values() for question in questions),
        *(text for step in FIRST_STEPS for text in (step.label, step.how)),
        KNOWLEDGE_NOTICE,
        *GROUPS,
        MORE,
        BLOCKED_QUESTION_MESSAGE,
        *AI_ERROR_MESSAGES,
        *DECLINED_MESSAGES.values(),
        *(style.label for style in ANSWER_STYLES.values()),
        *(style.description for style in ANSWER_STYLES.values()),
        *REFUSALS,
        *MEMORY_STATUS.values(),
        *PERIODS,
        *ERROR_LABELS.values(),
        *METRICS.values(),
        *METRIC_DESCRIPTIONS.values(),
        *(rule.label for rule in TAX_RULES.values()),
        *(rule.condition for rule in TAX_RULES.values()),
        *(rule.missing_proof for rule in TAX_RULES.values()),
        *(step.label for step in workflow_steps),
        *(step.detail for step in workflow_steps),
        *(step.detail for step in GRAPH_STEPS.values()),
        *BUILDING_BLOCKS.values(),
        # Chart field names shown as tooltip titles.
        "Tool",
        "Model",
        "Language",
        "Category",
    }


def all_messages() -> list[str]:
    return sorted(static_messages() | dynamic_messages())


if __name__ == "__main__":
    print(json.dumps(all_messages(), ensure_ascii=False, indent=2))
