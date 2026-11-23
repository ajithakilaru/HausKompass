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
    from document_assistant.analytics_ui import PERIODS
    from document_assistant.app_settings import ANSWER_STYLES, REFUSALS
    from document_assistant.calendar_ui import MONTH_NAMES, WEEKDAY_NAMES
    from document_assistant.chat_tools import TOOL_LABELS
    from document_assistant.chat_ui import INSURANCE_REVIEW_QUESTION
    from document_assistant.conversation_store import CONVERSATION_KINDS
    from document_assistant.document_chat_ui import (
        DOCUMENT_SUGGESTIONS,
        FORM_SUGGESTIONS,
        LIBRARY_SUGGESTIONS,
    )
    from document_assistant.document_extraction import (
        DOCUMENT_TYPES,
        build_extraction_model,
    )
    from document_assistant.document_library_ui import ALL_CATEGORIES
    from document_assistant.first_steps_ui import FIRST_STEPS
    from document_assistant.help_ui import EXAMPLE_QUESTIONS, PAGE_QUESTIONS
    from document_assistant.insurance_review import PRIORITIES
    from document_assistant.knowledge_base import KNOWLEDGE_NOTICE
    from document_assistant.prompt_injection import BLOCKED_QUESTION_MESSAGE
    from document_assistant.rag_evaluation import METRIC_DESCRIPTIONS, METRICS
    from document_assistant.scope_guard import DECLINED_MESSAGES
    from document_assistant.tax_rules import TAX_RULES
    from document_assistant.token_usage import KIND_LABELS
    from document_assistant.tool_registry import BUILT_IN_TOOLS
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
        *WEEKDAY_NAMES,
        # calculate_date returns the weekday in English.
        *calendar.day_name,
        *TOOL_LABELS.values(),
        *KIND_LABELS.values(),
        *(tool.description for tool in BUILT_IN_TOOLS),
        *(tool.internet for tool in BUILT_IN_TOOLS if tool.internet),
        *PRIORITIES,
        INSURANCE_REVIEW_QUESTION,
        *DOCUMENT_SUGGESTIONS,
        *FORM_SUGGESTIONS,
        *LIBRARY_SUGGESTIONS,
        *CONVERSATION_KINDS.values(),
        *(document_type.label for document_type in DOCUMENT_TYPES.values()),
        *field_titles,
        ALL_CATEGORIES,
        *EXAMPLE_QUESTIONS,
        *(question for questions in PAGE_QUESTIONS.values() for question in questions),
        *(text for step in FIRST_STEPS for text in (step.label, step.how)),
        KNOWLEDGE_NOTICE,
        BLOCKED_QUESTION_MESSAGE,
        *AI_ERROR_MESSAGES,
        *DECLINED_MESSAGES.values(),
        *(style.label for style in ANSWER_STYLES.values()),
        *(style.description for style in ANSWER_STYLES.values()),
        *REFUSALS,
        *MEMORY_STATUS.values(),
        *PERIODS,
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
