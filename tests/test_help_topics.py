"""The guide's sections are shown on the Help page under a few headings."""

import unittest

from document_assistant.help_topics import (
    BUSINESS,
    DEVELOPER,
    GETTING_STARTED,
    GROUPS,
    MORE,
    PERSONAL,
    PRIVACY,
    QUESTIONS,
    grouped_sections,
)
from document_assistant.help_ui import GUIDE_DIRECTORY
from document_assistant.knowledge_base import KnowledgeSection, load_knowledge_sections


class GroupedSectionsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sections = load_knowledge_sections(GUIDE_DIRECTORY)

    def test_every_section_of_the_guide_has_a_group(self) -> None:
        grouped = {title for titles in GROUPS.values() for title in titles}
        self.assertEqual([section.title for section in self.sections if section.title not in grouped], [])
        # And every grouped title is a section of the guide, so none is listed by a stale name.
        self.assertEqual(grouped - {section.title for section in self.sections}, set())

    def test_the_open_workspace_comes_first_and_developer_topics_only_in_developer_mode(self) -> None:
        personal = [group.name for group in grouped_sections(self.sections, business=False, developer=False)]
        self.assertEqual(personal, [GETTING_STARTED, PERSONAL, BUSINESS, QUESTIONS, PRIVACY])
        business = [group.name for group in grouped_sections(self.sections, business=True, developer=True)]
        self.assertEqual(business, [GETTING_STARTED, BUSINESS, PERSONAL, QUESTIONS, PRIVACY, DEVELOPER])

    def test_a_section_in_no_group_is_listed_under_more_topics(self) -> None:
        extra = KnowledgeSection("HausKompass", "A topic added later", "Text.")
        groups = grouped_sections([*self.sections, extra], business=False, developer=False)
        self.assertEqual((groups[-1].name, groups[-1].sections), (MORE, [extra]))
        shown = [section for group in groups for section in group.sections]
        self.assertEqual(len(shown), len(self.sections) - len(GROUPS[DEVELOPER]) + 1)


if __name__ == "__main__":
    unittest.main()
