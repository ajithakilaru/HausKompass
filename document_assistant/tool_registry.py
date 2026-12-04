"""Which tools a chat has: the built-in ones and the plugins, as switched on
by the account.

Every tool can be switched off on the Tools page, and every plugin with all
its tools. The choice is kept per account and applies from the next
question on: the tools are put together anew for each question.
"""

from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from langchain_core.tools import BaseTool
from langchain_openai import OpenAIEmbeddings

from document_assistant.business_chat_tools import BUSINESS_NOTES, NOT_IN_BUSINESS, build_business_tools
from document_assistant.business_events import workspace_id_of
from document_assistant.cash_flow_assistant_tools import (
    CASH_FLOW_NOTES,
    Route,
    build_cash_flow_tools,
    route_note,
    route_question,
)
from document_assistant.chat_records import CurrentDocument
from document_assistant.chat_tools import build_chat_tools
from document_assistant.document_store import (
    DATABASE_PATH,
    _connect,
    initialize_database,
)
from document_assistant.memory_store import build_memory_tool
from document_assistant.pii_masking import PiiMasker
from document_assistant.plugins import (
    Plugin,
    PluginContext,
    PluginProblem,
    build_plugin_tools,
    load_plugins,
)


@dataclass(frozen=True)
class BuiltInTool:
    name: str
    # What it does, for the Tools page.
    description: str
    # What it sends to a service on the internet, if it contacts one.
    internet: str = ""


BUILT_IN_TOOLS = (
    BuiltInTool("search_saved_documents", "Searches your saved documents by meaning."),
    BuiltInTool(
        "list_due_dates",
        "Lists deadlines and due dates from your documents and your calendar.",
    ),
    BuiltInTool(
        "calculate_date",
        "Works out dates, such as one month after a letter arrived.",
    ),
    BuiltInTool(
        "check_working_day",
        "Checks weekends and public holidays, and gives the next working day.",
        "Asks date.nager.at for the public holidays of a year. Only the year is sent.",
    ),
    BuiltInTool(
        "look_up_household_rules",
        "Looks up general German rules in the reference notes.",
    ),
    BuiltInTool(
        "review_my_insurance",
        "Gives an overview of the insurance in your saved letters.",
    ),
    BuiltInTool(
        "suggest_calendar_entry",
        "Suggests a calendar entry; it is saved only after you agree.",
    ),
    BuiltInTool(
        "remember_about_user",
        "Suggests something to remember; it is saved only after you agree.",
    ),
)


# The tools a chat has in a business workspace besides the ones above
# (business_chat_tools.py). They are not listed on the Tools page.
BUSINESS_TOOLS = (
    BuiltInTool("list_business_invoices", "Lists the invoices of the business with due dates, amounts, and totals."),
    BuiltInTool("sum_business_spending", "Adds up what suppliers invoiced in a period, by supplier."),
    BuiltInTool("list_business_deadlines", "Lists what the business documents ask to be done by when."),
    BuiltInTool("review_business_contracts", "Gives contracts and insurance, what changed, and coverage findings."),
    BuiltInTool("business_form_data", "Says what business data can be reused in forms and what is missing."),
    # The cash flow tools (cash_flow_assistant_tools.py).
    BuiltInTool("get_cash_flow_summary", "Gives cash received, cash paid, and net cash flow of a period, by month."),
    BuiltInTool("get_income_by_category", "Gives the income of a period by category, with its transactions."),
    BuiltInTool("get_expenses_by_category", "Gives the expenses of a period by category, with its transactions."),
    BuiltInTool("compare_financial_periods", "Compares two periods of the cash flow and shows what changed."),
    BuiltInTool("get_open_invoices", "Lists the invoices that are still open, with the payments recorded."),
    BuiltInTool("get_transaction_history", "Lists the transactions of the cash flow that fit a filter."),
)


def tool_key(name: str) -> str:
    """The setting of a built-in tool."""
    return f"tool:{name}"


def plugin_key(name: str) -> str:
    """The setting of a plugin."""
    return f"plugin:{name}"


def switched_off(database_path: Path = DATABASE_PATH) -> set[str]:
    """The settings (tool_key, plugin_key) the account has switched off.

    Whatever is not listed is on, so a new tool or plugin starts switched on.
    """
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            "SELECT name FROM tool_settings WHERE enabled = 0"
        ).fetchall()
    return {name for (name,) in rows}


def set_switched_on(key: str, on: bool, database_path: Path = DATABASE_PATH) -> None:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO tool_settings (name, enabled) VALUES (?, ?)
            ON CONFLICT (name) DO UPDATE SET enabled = excluded.enabled
            """,
            (key, int(on)),
        )


@dataclass(frozen=True)
class ToolSet:
    """The tools of one chat question."""

    tools: list[BaseTool]
    # Added to the chat's instructions: when to call plugin tools, and which
    # built-in tools are switched off.
    notes: str = ""
    problems: list[PluginProblem] = field(default_factory=list)


def tool_notes(plugin_instructions: Sequence[str], off: Sequence[str]) -> str:
    notes = ""
    if plugin_instructions:
        notes += "Additional tools: " + " ".join(plugin_instructions) + " "
    if off:
        notes += (
            f"The user has switched these tools off: {', '.join(off)}. They do "
            "not exist in this conversation, so never call them, whatever "
            "the instructions above say, and do not use another tool in "
            "their place. If an answer needs one of them, give what the "
            "documents and the other tools say, do not work the missing "
            "part out yourself, and say that the tool is switched off on "
            "the Tools page. "
        )
    return notes


def chat_toolset(
    embeddings: OpenAIEmbeddings,
    embedding_model: str,
    pii_masker: PiiMasker,
    current_document: CurrentDocument | None,
    today: date,
    language: str | None = None,
    database_path: Path = DATABASE_PATH,
    directory: Path | None = None,
    question: str = "",
) -> ToolSet:
    """The tools that are switched on, built for one chat question.

    In a business workspace, the question decides which cash flow tools
    the model is pointed to (route_question).
    """
    off = switched_off(database_path)
    # Raises WorkspaceAccessError before anything is searched, if the open
    # workspace is not the account's.
    business = bool(workspace_id_of(database_path))
    built_in = [
        *build_chat_tools(
            embeddings, embedding_model, pii_masker, current_document, today, database_path
        ),
        build_memory_tool(pii_masker),
    ]
    if business:
        # The structured data of the business modules, computed in code.
        built_in = [tool for tool in built_in if tool.name not in NOT_IN_BUSINESS]
        built_in += build_business_tools(pii_masker, today, database_path)
        built_in += build_cash_flow_tools(pii_masker, today, database_path)
    tools = [tool for tool in built_in if tool_key(tool.name) not in off]
    # A plugin cannot replace a built-in tool, even one that is switched off.
    taken = {tool.name for tool in built_in}
    context = PluginContext(today, language, pii_masker.mask, pii_masker.unmask)
    plugins, problems = load_plugins(directory)
    problems = list(problems)
    instructions = []
    off_names = [tool.name for tool in built_in if tool_key(tool.name) in off]
    for file, plugin in plugins:
        built, more = build_plugin_tools(file, plugin, context, taken)
        if plugin_key(plugin.name) in off:
            # The model is told, so it does not make up what the tool would
            # have looked up.
            off_names += [tool.name for tool in built]
            continue
        tools += built
        problems += more
        if built and plugin.instructions.strip():
            instructions.append(plugin.instructions.strip())
    business_notes = ""
    if business:
        route = route_question(question)
        # A tool that is switched off is not pointed to.
        route = Route(tuple(name for name in route.tools if tool_key(name) not in off), route.documents)
        business_notes = BUSINESS_NOTES + CASH_FLOW_NOTES + route_note(route)
    notes = business_notes + tool_notes(instructions, off_names)
    return ToolSet(tools, notes, problems)


def installed_plugins(
    directory: Path | None = None,
) -> tuple[list[tuple[str, Plugin, list[str]]], list[PluginProblem]]:
    """Each plugin with its file and the names of its tools, for the Tools page."""
    plugins, problems = load_plugins(directory)
    problems = list(problems)
    taken = {tool.name for tool in BUILT_IN_TOOLS}
    context = PluginContext(date.today(), None, lambda text: text, lambda text: text)
    listed = []
    for file, plugin in plugins:
        built, more = build_plugin_tools(file, plugin, context, taken)
        problems += more
        listed.append((file, plugin, [tool.name for tool in built]))
    return listed, problems
