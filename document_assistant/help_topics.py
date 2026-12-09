"""The topics of the guide, grouped for the Help page.

The guide (app_guide/guide.md) is one list of sections, which the guide
chat searches as a whole. To browse it, the Help page shows them under a
few headings: the workspace that is open comes first, and the topics of
developer mode are shown only in developer mode. A section that is in no
group, such as one added to the guide later, is listed under "More topics",
so none is left out.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from document_assistant.knowledge_base import KnowledgeSection

GETTING_STARTED = "Getting started"
PERSONAL = "Your letters"
BUSINESS = "Your business"
QUESTIONS = "Questions and answers"
PRIVACY = "Privacy and your data"
DEVELOPER = "Developer mode"
MORE = "More topics"

# The section titles of the guide, by group.
GROUPS: dict[str, tuple[str, ...]] = {
    GETTING_STARTED: (
        "What HausKompass does",
        "Getting help and first steps",
        "Personal and business workspaces",
        "User mode and developer mode",
        "Choosing the language",
        "When something goes wrong",
    ),
    PERSONAL: (
        "Uploading a document",
        "Taking a good photo",
        "Document details",
        "Saving documents to the library",
        "Key data page",
        "Form assistant",
        "Tax deductions",
        "Calendar and reminders",
        "Insurance help",
        "Reference notes",
    ),
    BUSINESS: (
        "Business dashboard and export",
        "Business profile and inbox",
        "Invoices",
        "Cash flow",
        "Action center",
        "Contracts and insurance",
        "Business forms",
        "Asking questions in a business workspace",
    ),
    QUESTIONS: (
        "Asking questions about a document",
        "Sources and how an answer was found",
        "Date and citation warnings",
        "Conversation history and export",
        "Memory",
        "Chat tools",
        "What the assistant does not answer",
        "Text in a letter that tries to instruct the assistant",
        "Protection against prompt injection",
    ),
    PRIVACY: ("Privacy and personal data", "Deleting your data"),
    DEVELOPER: (
        "Choosing the AI model",
        "Tools page and plugins",
        "Workflow page",
        "Tokens and cost",
        "Analytics dashboard",
    ),
}


@dataclass(frozen=True)
class TopicGroup:
    name: str
    sections: list[KnowledgeSection]


def grouped_sections(
    sections: Sequence[KnowledgeSection], business: bool, developer: bool
) -> list[TopicGroup]:
    """The sections under their headings, in the order to show them; empty groups are left out."""
    order = [
        GETTING_STARTED,
        *((BUSINESS, PERSONAL) if business else (PERSONAL, BUSINESS)),
        QUESTIONS,
        PRIVACY,
        *((DEVELOPER,) if developer else ()),
    ]
    by_title = {section.title: section for section in sections}
    groups = [
        TopicGroup(name, [by_title[title] for title in GROUPS[name] if title in by_title]) for name in order
    ]
    grouped = {title for titles in GROUPS.values() for title in titles}
    groups.append(TopicGroup(MORE, [section for section in sections if section.title not in grouped]))
    return [group for group in groups if group.sections]
