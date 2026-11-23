import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import database_key  # noqa: F401  (a key for the temporary test databases)
from streamlit.testing.v1 import AppTest

from document_assistant import document_store
from document_assistant.calendar_store import (
    NewCalendarEvent,
    add_calendar_events,
    list_calendar_events,
)
from document_assistant.conversation_store import list_conversations, save_conversation
from document_assistant.document_store import (
    NotSignedInError,
    list_documents,
    save_document,
    set_user_id_provider,
    user_database_path,
)

PROJECT_DIRECTORY = Path(__file__).resolve().parent.parent


class AccountIsolationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.current_user: str | None = None
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        patcher = mock.patch.object(
            document_store, "USERS_DIRECTORY", Path(directory.name) / "users"
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        set_user_id_provider(lambda: self.current_user)
        self.addCleanup(set_user_id_provider, None)

    def test_each_account_sees_only_its_own_data(self) -> None:
        self.current_user = "issuer|alice"
        save_document("doc-a", "alice.pdf", "Tax", "Alice's letter", b"%PDF-a")
        add_calendar_events(
            [NewCalendarEvent("doc-a", "alice.pdf", date(2026, 12, 1), "Pay", None, 7)]
        )
        save_conversation("conv-a", "library", "Saved documents", [])

        self.current_user = "issuer|bob"
        self.assertEqual(list_documents(), [])
        self.assertEqual(list_calendar_events(), [])
        self.assertEqual(list_conversations(), [])
        save_document("doc-b", "bob.pdf", "Rent", "Bob's letter", b"%PDF-b")

        self.assertEqual([d.filename for d in list_documents()], ["bob.pdf"])
        self.current_user = "issuer|alice"
        self.assertEqual([d.filename for d in list_documents()], ["alice.pdf"])
        self.assertEqual(len(list_calendar_events()), 1)

    def test_same_subject_from_another_issuer_is_another_account(self) -> None:
        self.assertNotEqual(
            user_database_path("https://a.example|42"),
            user_database_path("https://b.example|42"),
        )

    def test_no_signed_in_account_never_falls_back_to_shared_data(self) -> None:
        self.current_user = None
        with self.assertRaises(NotSignedInError):
            list_documents()

    def test_explicit_paths_are_used_as_given(self) -> None:
        self.current_user = None
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "other.db"
            save_document("doc", "x.pdf", "Misc", "s", b"%PDF", path)
            self.assertEqual(len(list_documents(path)), 1)


def _demo_gate() -> None:
    """The sign-in page, then the account ID once past it."""
    import streamlit as st

    from document_assistant.ui import (
        _render_account,
        _require_sign_in,
        _signed_in_user_id,
    )

    _require_sign_in()
    _render_account()
    st.text(str(_signed_in_user_id()))


def _signed_in_gate(email: str, verified: bool) -> None:
    """The sign-in page as an account that has signed in with this address."""
    from unittest import mock

    import streamlit as st

    from document_assistant.ui import _require_sign_in

    account = {
        "is_logged_in": True,
        "iss": "https://issuer.example",
        "sub": "42",
        "email": email,
        "email_verified": verified,
    }
    with mock.patch.object(st, "user", account):
        _require_sign_in()
        st.text("inside the app")


def _labels(app: AppTest) -> list[str]:
    return [button.label for button in [*app.button, *app.sidebar.button]]


class AllowedAccountsTests(unittest.TestCase):
    def test_addresses_and_domains_can_be_allowed(self) -> None:
        from document_assistant.ui import allowed_accounts, email_is_allowed

        with mock.patch.dict(
            "os.environ",
            {"HAUSKOMPASS_ALLOWED_EMAILS": "Laura@Example.org, @family.example;max@x.de"},
        ):
            allowed = allowed_accounts()

        self.assertEqual(allowed, ["laura@example.org", "@family.example", "max@x.de"])
        self.assertTrue(email_is_allowed("laura@example.org", allowed))
        self.assertTrue(email_is_allowed(" LAURA@example.org ", allowed))
        self.assertTrue(email_is_allowed("anyone@family.example", allowed))
        self.assertFalse(email_is_allowed("laura@example.org.evil.example", allowed))
        self.assertFalse(email_is_allowed("x@notfamily.example.org", allowed))
        self.assertFalse(email_is_allowed(None, allowed))
        # Without a list, everyone who can sign in may use the app.
        self.assertTrue(email_is_allowed("anyone@anywhere.example", []))

    def _gate(self, allowed: str, email: str, verified: bool = True) -> AppTest:
        with mock.patch.dict("os.environ", {"HAUSKOMPASS_ALLOWED_EMAILS": allowed}):
            return AppTest.from_function(
                _signed_in_gate, args=(email, verified), default_timeout=30
            ).run()

    def test_only_listed_accounts_get_past_the_sign_in_page(self) -> None:
        app = self._gate("laura@example.org", "laura@example.org")
        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertEqual(app.text[0].value, "inside the app")

        for email, verified in [("max@example.org", True), ("laura@example.org", False)]:
            with self.subTest(email=email, verified=verified):
                app = self._gate("laura@example.org", email, verified)
                self.assertEqual(len(app.text), 0)
                self.assertIn("may not use this app", app.error[0].value)
                self.assertIn("Sign out", _labels(app))

    def test_without_a_list_every_signed_in_account_gets_in(self) -> None:
        app = self._gate("", "anyone@anywhere.example")
        self.assertEqual(app.text[0].value, "inside the app")


class SignInGateTests(unittest.TestCase):
    def tearDown(self) -> None:
        set_user_id_provider(None)

    def test_signed_out_visitor_sees_only_the_sign_in_page(self) -> None:
        app = AppTest.from_file(str(PROJECT_DIRECTORY / "app.py"), default_timeout=30)
        with mock.patch.dict("os.environ", {"HAUSKOMPASS_DEMO_MODE": "1"}):
            app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "Sign in to HausKompass")
        # No document upload or navigation is reachable before signing in.
        self.assertEqual(len(app.get("file_uploader")), 0)
        # The demo is offered next to signing in, but not entered by itself.
        self.assertIn("Try the demo", _labels(app))

    def test_the_demo_button_opens_one_shared_account_until_it_is_left(self) -> None:
        with mock.patch.dict("os.environ", {"HAUSKOMPASS_DEMO_MODE": "1"}):
            app = AppTest.from_function(_demo_gate, default_timeout=30).run()
            self.assertEqual(len(app.text), 0)

            next(b for b in app.button if b.label == "Try the demo").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.text[0].value, "local-demo|demo")

            next(
                b for b in app.sidebar.button if b.label == "Leave the demo"
            ).click().run()
            self.assertEqual(app.title[0].value, "Sign in to HausKompass")
            self.assertEqual(len(app.text), 0)

    def test_the_demo_is_offered_only_when_it_is_switched_on(self) -> None:
        # An empty value is not overwritten by the developer's own `.env`.
        for value in ["", "0", "off"]:
            with (
                self.subTest(value=value),
                mock.patch.dict("os.environ", {"HAUSKOMPASS_DEMO_MODE": value}),
            ):
                app = AppTest.from_function(_demo_gate, default_timeout=30).run()
                self.assertNotIn("Try the demo", _labels(app))

    def test_the_demo_can_be_switched_off(self) -> None:
        with mock.patch.dict("os.environ", {"HAUSKOMPASS_DEMO_MODE": "0"}):
            app = AppTest.from_function(_demo_gate, default_timeout=30).run()
            self.assertNotIn("Try the demo", _labels(app))
            # A session that chose the demo earlier is signed out as well.
            app.session_state["demo_account"] = True
            app.run()
            self.assertEqual(app.title[0].value, "Sign in to HausKompass")
            self.assertEqual(len(app.text), 0)


if __name__ == "__main__":
    unittest.main()
