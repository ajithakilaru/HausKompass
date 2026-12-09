"""The pages of each workspace are grouped into menus of the top bar, so all of them fit."""

import unittest

from streamlit.testing.v1 import AppTest


def _sections_app(business: bool) -> None:
    import streamlit as st

    from document_assistant import ui
    from document_assistant.workspaces import BUSINESS, Workspace

    workspace = Workspace("w1", BUSINESS, "Muster")
    sections = ui._business_pages("issuer|anna", workspace) if business else ui._personal_pages()
    for name, pages in sections.items():
        st.text(f"{name or '-'}: " + ", ".join(page.title for page in pages))


def _deletion_note_app(demo: bool, business: bool) -> None:
    import streamlit as st

    from document_assistant import ui

    if demo:
        st.session_state[ui.DEMO_SESSION_KEY] = True
    st.text(ui._account_deletion_elsewhere(business) or "-")
    st.text(f"shared: {ui._in_shared_demo()}")


class AccountDeletionTests(unittest.TestCase):
    def _note(self, demo: bool, business: bool) -> tuple[str, str]:
        app = AppTest.from_function(_deletion_note_app, args=(demo, business), default_timeout=60).run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app.text[0].value, app.text[1].value

    def test_the_account_is_deleted_from_the_personal_workspace_and_never_in_the_demo(self) -> None:
        self.assertEqual(self._note(demo=False, business=False), ("-", "shared: False"))
        note, shared = self._note(demo=False, business=True)
        self.assertIn("open Your data in your Personal workspace", note)
        self.assertEqual(shared, "shared: False")
        # In the demo the page offers neither the download nor any deletion (test_account_data).
        self.assertEqual(self._note(demo=True, business=False)[1], "shared: True")


class SectionTests(unittest.TestCase):
    def _sections(self, business: bool) -> list[str]:
        app = AppTest.from_function(_sections_app, args=(business,), default_timeout=60).run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return [text.value for text in app.text]

    def test_the_personal_pages_are_in_three_groups(self) -> None:
        self.assertEqual(
            self._sections(False),
            [
                "-: Documents, Calendar, Conversations",
                "Forms & tax: Key data, Form assistant, Tax deductions",
                "More: Reference notes, Your data, Help",
            ],
        )

    def test_the_business_pages_are_in_four_groups_with_contracts_in_a_menu_name(self) -> None:
        self.assertEqual(
            self._sections(True),
            [
                "-: Dashboard, Action center, Calendar",
                "Money: Invoices, Cash flow",
                "Documents & contracts: Profile & inbox, Documents, Contracts & insurance, Business forms",
                "More: Conversations, Your data, Help",
            ],
        )


if __name__ == "__main__":
    unittest.main()
