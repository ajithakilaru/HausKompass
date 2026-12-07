"""Personal and business workspaces: what an account may open, and what stays apart."""

import io
import tempfile
import unittest
import zipfile
from contextlib import closing
from datetime import date
from pathlib import Path
from unittest import mock

import database_key  # noqa: F401  (a key for the temporary test databases)
import numpy as np
from speed import slow
from streamlit.testing.v1 import AppTest

from document_assistant import database, document_store
from document_assistant.account_data import (
    account_summary,
    delete_account,
    delete_workspace,
    export_account,
)
from document_assistant.calendar_store import (
    NewCalendarEvent,
    add_calendar_events,
    list_calendar_events,
)
from document_assistant.conversation_store import list_conversations, save_conversation
from document_assistant.document_search import library_vectors, rank_saved_documents
from document_assistant.document_store import (
    SCHEMA_VERSION,
    WorkspaceAccessError,
    _connect,
    _create_tables,
    account_databases,
    account_of,
    get_document,
    initialize_database,
    key_name_of,
    list_documents,
    migrate,
    save_document,
    save_document_embeddings,
    set_user_id_provider,
    set_workspace_provider,
    user_database_path,
    workspace_database_path,
)
from document_assistant.memory_store import add_memory, list_memories
from document_assistant.schema_rollback import rollback_database, schema_version
from document_assistant.usage_limit import record_requests, requests_today
from document_assistant.workspaces import (
    MOST_BUSINESS_WORKSPACES,
    PERSONAL_WORKSPACE,
    SAME_NAME,
    TOO_MANY,
    WorkspaceError,
    complete_onboarding,
    create_business_workspace,
    is_onboarded,
    list_workspaces,
    remember_open_workspace,
    remembered_workspace,
    workspace_of_account,
)

ANNA = "issuer|anna"
BEN = "issuer|ben"
MODEL = "test-model"
# The heading of the Documents page, the first page of the Personal workspace.
PERSONAL_TITLE = "HausKompass - Your personal document assistant"


class _WorkspaceTestCase(unittest.TestCase):
    """Accounts in a temporary folder; the test says who is signed in and where."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.users = Path(directory.name) / "users"
        patcher = mock.patch.object(document_store, "USERS_DIRECTORY", self.users)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.user: str | None = ANNA
        self.workspace_id: str | None = None
        set_user_id_provider(lambda: self.user)
        set_workspace_provider(lambda: self.workspace_id)
        self.addCleanup(set_user_id_provider, None)
        self.addCleanup(set_workspace_provider, None)

    def _fill(self, name: str, vector: list[float]) -> None:
        """A letter with its search vector, a deadline, a conversation, a memory."""
        save_document(f"doc-{name}", f"{name}.pdf", "Other", f"Summary of {name}", b"%PDF-" + name.encode())
        save_document_embeddings(f"doc-{name}", MODEL, np.array([vector], dtype=np.float32))
        add_calendar_events([NewCalendarEvent(f"doc-{name}", f"{name}.pdf", date(2027, 1, 15), f"Pay {name}", 1, 7)])
        save_conversation(f"conversation-{name}", "library", "Saved documents", [])
        add_memory(f"A fact about {name}.")


class ExistingAccountTests(_WorkspaceTestCase):
    def _account_from_before_workspaces(self) -> None:
        with mock.patch.object(document_store, "_MIGRATIONS", (_create_tables,)):
            save_document("doc-old", "old.pdf", "Tax", "From before", b"%PDF-old")
        # A deadline as the app of version 1 wrote it, without the columns added since.
        with closing(document_store._connect(user_database_path(ANNA))) as connection, connection:
            connection.execute(
                "INSERT INTO calendar_events (document_id, filename, due_date, title, page, "
                "remind_days_before, created_at) VALUES ('doc-old', 'old.pdf', '2027-03-01', 'Pay', NULL, 7, '')"
            )
        self.assertEqual(schema_version(user_database_path(ANNA)), 1)

    def test_an_existing_account_keeps_its_personal_data_and_is_not_asked(self) -> None:
        self._account_from_before_workspaces()

        self.assertTrue(is_onboarded(ANNA))

        self.assertEqual(schema_version(user_database_path(ANNA)), SCHEMA_VERSION)
        self.assertEqual([document.filename for document in list_documents()], ["old.pdf"])
        self.assertEqual(get_document("doc-old").pdf_bytes, b"%PDF-old")
        self.assertEqual(len(list_calendar_events()), 1)
        self.assertEqual(list_workspaces(ANNA), [PERSONAL_WORKSPACE])
        self.assertEqual(remembered_workspace(ANNA), PERSONAL_WORKSPACE)

    def test_a_new_account_is_asked_once(self) -> None:
        self.assertFalse(is_onboarded(ANNA))

        complete_onboarding(ANNA)

        self.assertTrue(is_onboarded(ANNA))

    def test_the_personal_database_stays_where_it_was(self) -> None:
        self.assertEqual(workspace_database_path(ANNA, None), user_database_path(ANNA))
        save_document("doc-1", "a.pdf", "Other", "Summary", b"%PDF-1")
        self.assertTrue(user_database_path(ANNA).is_file())
        self.assertEqual(account_databases(user_database_path(ANNA)), [user_database_path(ANNA)])


class CreateWorkspaceTests(_WorkspaceTestCase):
    def test_a_new_account_creates_a_business_workspace(self) -> None:
        workspace = create_business_workspace(ANNA, "  Anna   Beispiel Design ")

        self.assertEqual(workspace.name, "Anna Beispiel Design")
        self.assertTrue(workspace.is_business)
        self.assertEqual(list_workspaces(ANNA), [PERSONAL_WORKSPACE, workspace])
        self.assertEqual(workspace_of_account(ANNA, workspace.workspace_id), workspace)
        path = workspace_database_path(ANNA, workspace.workspace_id)
        self.assertEqual(path.parent.parent.parent, user_database_path(ANNA).parent)
        self.assertEqual(account_of(path), user_database_path(ANNA).parent.name)

    def test_a_workspace_is_encrypted_with_a_key_of_its_own(self) -> None:
        workspace = create_business_workspace(ANNA, "Studio")
        path = workspace_database_path(ANNA, workspace.workspace_id)
        personal = user_database_path(ANNA)
        initialize_database(personal)

        self.assertNotEqual(key_name_of(path), key_name_of(personal))
        # The key of the Personal database does not open the workspace.
        with self.assertRaises(database.DatabaseKeyError):
            database._open(path, database.account_key(database.database_key(), key_name_of(personal)))
        self.assertFalse(database.is_plaintext(path))

    def test_names_are_checked(self) -> None:
        create_business_workspace(ANNA, "Studio")
        with self.assertRaises(WorkspaceError) as same:
            create_business_workspace(ANNA, "studio")
        self.assertEqual(same.exception.reason, SAME_NAME)
        for name in ("", "   ", "x" * 61):
            with self.subTest(name=name), self.assertRaises(WorkspaceError):
                create_business_workspace(ANNA, name)
        self.assertEqual(len(list_workspaces(ANNA)), 2)

    def test_an_account_has_a_limited_number_of_workspaces(self) -> None:
        for number in range(MOST_BUSINESS_WORKSPACES):
            create_business_workspace(ANNA, f"Business {number}")

        with self.assertRaises(WorkspaceError) as error:
            create_business_workspace(ANNA, "One more")

        self.assertEqual(error.exception.reason, TOO_MANY)

    def test_a_failed_creation_leaves_nothing_behind(self) -> None:
        with (
            mock.patch("document_assistant.workspaces._save_settings", side_effect=database.Error("disk")),
            self.assertRaises(database.Error),
        ):
            create_business_workspace(ANNA, "Studio")

        self.assertEqual(list_workspaces(ANNA), [PERSONAL_WORKSPACE])
        self.assertEqual(account_databases(user_database_path(ANNA)), [user_database_path(ANNA)])

    def test_the_open_workspace_is_remembered_in_the_account(self) -> None:
        workspace = create_business_workspace(ANNA, "Studio")

        remember_open_workspace(ANNA, workspace.workspace_id)
        self.assertEqual(remembered_workspace(ANNA), workspace)

        # It is kept in the encrypted Personal database.
        with closing(_connect(user_database_path(ANNA))) as connection:
            rows = connection.execute("SELECT value FROM workspace_settings WHERE name = 'open_workspace'").fetchall()
        self.assertEqual([row[0] for row in rows], [workspace.workspace_id])

        delete_workspace(ANNA, workspace.workspace_id, confirmed_by_user=True)
        self.assertEqual(remembered_workspace(ANNA), PERSONAL_WORKSPACE)


class IsolationTests(_WorkspaceTestCase):
    def setUp(self) -> None:
        super().setUp()
        self._fill("personal", [1.0, 0.0])
        self.business = create_business_workspace(ANNA, "Studio")
        self.workspace_id = self.business.workspace_id
        self._fill("business", [0.0, 1.0])

    def test_one_account_switches_between_both_workspaces(self) -> None:
        for workspace_id, name in ((None, "personal"), (self.business.workspace_id, "business"), (None, "personal")):
            self.workspace_id = workspace_id
            with self.subTest(workspace=name):
                self.assertEqual([document.filename for document in list_documents()], [f"{name}.pdf"])
                self.assertEqual([event.title for event in list_calendar_events()], [f"Pay {name}"])
                self.assertEqual(
                    [conversation.conversation_id for conversation in list_conversations()],
                    [f"conversation-{name}"],
                )
                self.assertEqual([memory.text for memory in list_memories()], [f"A fact about {name}."])

    def test_a_document_of_the_other_workspace_cannot_be_read(self) -> None:
        self.assertIsNone(get_document("doc-personal"))
        self.workspace_id = None
        self.assertIsNone(get_document("doc-business"))
        self.assertEqual(get_document("doc-personal").pdf_bytes, b"%PDF-personal")

    def test_vector_retrieval_never_returns_another_workspaces_data(self) -> None:
        # A query that matches the Personal letter exactly.
        query = np.array([1.0, 0.0], dtype=np.float32)

        in_business = rank_saved_documents(query, MODEL)
        self.assertEqual([hit.document_id for hit in in_business], ["doc-business"])
        self.assertEqual(library_vectors(MODEL)[0], ["doc-business"])

        self.workspace_id = None
        in_personal = rank_saved_documents(query, MODEL)
        self.assertEqual([hit.document_id for hit in in_personal], ["doc-personal"])
        # The vectors kept in memory are kept per workspace.
        self.assertEqual(library_vectors(MODEL)[0], ["doc-personal"])
        self.workspace_id = self.business.workspace_id
        self.assertEqual(library_vectors(MODEL)[0], ["doc-business"])

    def test_personal_features_work_as_before_next_to_a_business_workspace(self) -> None:
        self.workspace_id = None
        save_document("doc-2", "second.pdf", "Tax", "Another", b"%PDF-2")
        self.assertEqual(len(list_documents()), 2)
        self.assertEqual(user_database_path(ANNA), document_store.resolve_database_path(document_store.DATABASE_PATH))
        # Without a workspace provider, as in every earlier test and script.
        set_workspace_provider(None)
        self.assertEqual(len(list_documents()), 2)


class AuthorizationTests(_WorkspaceTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.annas = create_business_workspace(ANNA, "Annas Studio")
        self.workspace_id = self.annas.workspace_id
        save_document("doc-secret", "secret.pdf", "Other", "Anna's business letter", b"%PDF-secret")
        self.workspace_id = None

    def test_another_accounts_workspace_id_opens_nothing(self) -> None:
        self.user = BEN
        save_document("doc-ben", "ben.pdf", "Other", "Ben's letter", b"%PDF-ben")
        # Ben's session claims Anna's workspace.
        self.workspace_id = self.annas.workspace_id

        for read in (list_documents, lambda: get_document("doc-secret"), list_calendar_events, list_conversations):
            with self.subTest(read=read), self.assertRaises(WorkspaceAccessError):
                read()
        with self.assertRaises(WorkspaceAccessError):
            save_document("doc-x", "x.pdf", "Other", "Planted", b"%PDF-x")
        with self.assertRaises(WorkspaceAccessError):
            rank_saved_documents(np.array([1.0, 0.0], dtype=np.float32), MODEL)
        with self.assertRaises(WorkspaceAccessError):
            export_account()
        # Nothing was created for Ben under that ID, and Anna's file is as it was.
        self.assertFalse(workspace_database_path(BEN, self.annas.workspace_id).parent.exists())
        self.user, self.workspace_id = ANNA, self.annas.workspace_id
        self.assertEqual([document.document_id for document in list_documents()], ["doc-secret"])

    def test_the_check_before_opening_refuses_what_is_not_the_accounts(self) -> None:
        with self.assertRaises(WorkspaceAccessError):
            workspace_of_account(BEN, self.annas.workspace_id)
        with self.assertRaises(WorkspaceAccessError):
            remember_open_workspace(BEN, self.annas.workspace_id)
        with self.assertRaises(WorkspaceAccessError):
            delete_workspace(BEN, self.annas.workspace_id, confirmed_by_user=True)
        self.assertTrue(workspace_database_path(ANNA, self.annas.workspace_id).is_file())
        self.assertEqual(list_workspaces(BEN), [PERSONAL_WORKSPACE])

    def test_an_id_cannot_name_a_path(self) -> None:
        anna_folder = user_database_path(ANNA).parent.name
        for workspace_id in (
            "..",
            "../..",
            f"../../{anna_folder}",
            f"..\\..\\{anna_folder}\\workspaces\\{self.annas.workspace_id}",
            self.annas.workspace_id.upper(),
            self.annas.workspace_id + "/",
            "",
            "personal",
            42,
        ):
            self.user, self.workspace_id = BEN, workspace_id  # type: ignore[assignment]
            with self.subTest(workspace_id=workspace_id), self.assertRaises(WorkspaceAccessError):
                list_documents()

    def test_a_deleted_workspace_is_not_opened_again(self) -> None:
        delete_workspace(ANNA, self.annas.workspace_id, confirmed_by_user=True)
        self.workspace_id = self.annas.workspace_id

        with self.assertRaises(WorkspaceAccessError):
            list_documents()

    def test_without_a_signed_in_account_no_workspace_is_opened(self) -> None:
        self.user, self.workspace_id = None, self.annas.workspace_id

        with self.assertRaises(document_store.NotSignedInError):
            list_documents()


class AccountWideTests(_WorkspaceTestCase):
    def setUp(self) -> None:
        super().setUp()
        self._fill("personal", [1.0, 0.0])
        record_requests("chat", 3)
        self.business = create_business_workspace(ANNA, "Studio")
        self.workspace_id = self.business.workspace_id
        self._fill("business", [0.0, 1.0])
        record_requests("chat", 4)

    def test_the_daily_limit_counts_every_workspace_of_the_account(self) -> None:
        self.assertEqual(requests_today(), 7)
        self.workspace_id = None
        self.assertEqual(requests_today(), 7)
        self.user = BEN
        self.assertEqual(requests_today(), 0)

    def test_deleting_a_workspace_removes_it_alone_and_keeps_todays_count(self) -> None:
        folder = workspace_database_path(ANNA, self.business.workspace_id).parent
        self.workspace_id = None

        delete_workspace(ANNA, self.business.workspace_id, confirmed_by_user=True)

        self.assertFalse(folder.exists())
        self.assertEqual(list_workspaces(ANNA), [PERSONAL_WORKSPACE])
        self.assertEqual([document.filename for document in list_documents()], ["personal.pdf"])
        self.assertEqual(requests_today(), 7)

    def test_the_download_holds_every_workspace_each_in_its_place(self) -> None:
        archive = zipfile.ZipFile(io.BytesIO(export_account()))
        names = archive.namelist()

        self.assertEqual(archive.read("documents/personal.pdf"), b"%PDF-personal")
        self.assertEqual(archive.read("business-Studio/documents/business.pdf"), b"%PDF-business")
        self.assertIn("business-Studio/calendar.ics", names)
        self.assertNotIn("documents/business.pdf", names)
        self.assertNotIn("business-Studio/documents/personal.pdf", names)
        # The same zip, whichever workspace is open.
        self.workspace_id = None
        self.assertEqual(sorted(zipfile.ZipFile(io.BytesIO(export_account())).namelist()), sorted(names))
        self.assertEqual(account_summary().documents, 2)

    def test_deleting_the_account_removes_every_workspace(self) -> None:
        folder = user_database_path(ANNA).parent

        # From inside the business workspace.
        delete_account(confirmed_by_user=True)

        self.assertFalse(folder.exists())
        self.workspace_id = None
        # A new, empty account under the same sign-in still has today's count.
        self.assertEqual(requests_today(), 7)
        self.assertEqual(list_documents(), [])


class RollbackTests(_WorkspaceTestCase):
    def test_a_step_back_keeps_the_data_and_the_earlier_app_opens_it(self) -> None:
        self._fill("personal", [1.0, 0.0])
        business = create_business_workspace(ANNA, "Studio")
        personal = user_database_path(ANNA)

        self.assertEqual(rollback_database(personal, 1), SCHEMA_VERSION)

        self.assertEqual(schema_version(personal), 1)
        with closing(_connect(personal)) as connection:
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            # The ladder of the earlier app accepts the database.
            migrate(connection, (_create_tables,))
            documents = connection.execute("SELECT filename FROM documents").fetchall()
        self.assertNotIn("workspace_settings", tables)
        self.assertEqual([row[0] for row in documents], ["personal.pdf"])
        # Taking it back twice changes nothing.
        self.assertEqual(rollback_database(personal, 1), 1)

        # The newer app again: the data, the account's standing and the workspace are back.
        self.assertEqual([document.filename for document in list_documents()], ["personal.pdf"])
        self.assertTrue(is_onboarded(ANNA))
        self.assertEqual(list_workspaces(ANNA), [PERSONAL_WORKSPACE, business])

    def test_a_failing_step_changes_nothing(self) -> None:
        save_document("doc-1", "a.pdf", "Other", "Summary", b"%PDF-1")
        complete_onboarding(ANNA)
        personal = user_database_path(ANNA)

        def fail(connection: database.Connection) -> None:
            connection.execute("DROP TABLE workspace_settings")
            raise RuntimeError("stopped")

        with (
            mock.patch.dict("document_assistant.schema_rollback.ROLLBACKS", {2: fail}),
            self.assertRaises(RuntimeError),
        ):
            rollback_database(personal, 1)

        self.assertEqual(schema_version(personal), SCHEMA_VERSION)
        self.assertTrue(is_onboarded(ANNA))

    def test_only_known_versions_are_accepted(self) -> None:
        initialize_database(user_database_path(ANNA))
        for version in (0, SCHEMA_VERSION + 1):
            with self.subTest(version=version), self.assertRaises(ValueError):
                rollback_database(user_database_path(ANNA), version)


def _workspace_app() -> None:
    """The part of the app that chooses the workspace, then what the workspace holds."""
    import streamlit as st

    from document_assistant.business_dashboard_ui import render_business_dashboard
    from document_assistant.document_store import list_documents
    from document_assistant.workspace_ui import (
        open_workspace,
        render_delete_workspace,
        render_onboarding,
        render_workspace_switch,
    )

    user_id = "issuer|anna"
    render_onboarding(user_id)
    workspace = open_workspace(user_id)
    render_workspace_switch(user_id, workspace)
    if workspace.is_business:
        render_business_dashboard(workspace, user_id)
        render_delete_workspace(user_id, workspace)
    else:
        st.title("Documents")
    # What a page run leaves in the session, such as the open letter.
    st.session_state.setdefault("document_text", f"letter opened in {workspace.kind}")
    st.text(st.session_state.document_text)
    for document in list_documents():
        st.text(f"saved: {document.filename}")


@slow
class WorkspacePagesTests(_WorkspaceTestCase):
    def setUp(self) -> None:
        super().setUp()
        from document_assistant.workspace_ui import session_workspace_id

        set_workspace_provider(lambda: session_workspace_id(ANNA))

    def _run(self, app: AppTest) -> AppTest:
        app.run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def _texts(self, app: AppTest) -> list[str]:
        return [element.value for element in app.text]

    def _button(self, app: AppTest, label: str):
        return next(button for button in [*app.button, *app.sidebar.button] if button.label == label)

    def test_a_new_account_is_asked_and_personal_opens_the_app_as_it_was(self) -> None:
        app = self._run(AppTest.from_function(_workspace_app, default_timeout=30))
        self.assertEqual(app.title[0].value, "How would you like to use HausKompass?")
        self.assertEqual(self._texts(app), [])

        self._button(app, "Use it personally").click()
        self._run(app)

        self.assertEqual(app.title[0].value, "Documents")
        self.assertTrue(is_onboarded(ANNA))
        self.assertEqual(list_workspaces(ANNA), [PERSONAL_WORKSPACE])
        # One workspace: nothing to choose from.
        self.assertEqual(len(app.sidebar.selectbox), 0)

    def test_a_new_account_creates_a_business_workspace_and_lands_on_its_dashboard(self) -> None:
        app = self._run(AppTest.from_function(_workspace_app, default_timeout=30))

        self._button(app, "Create business workspace").click()
        self._run(app)
        self.assertEqual(app.error[0].value, "Give the workspace a name.")
        self.assertFalse(is_onboarded(ANNA))

        app.text_input[0].set_value("Beispiel Design")
        self._button(app, "Create business workspace").click()
        self._run(app)

        self.assertEqual(app.title[0].value, "Beispiel Design")
        # A new business workspace asks for its profile first.
        self.assertEqual(app.subheader[0].value, "Set up your business profile")
        self.assertTrue(is_onboarded(ANNA))
        self.assertEqual(remembered_workspace(ANNA).name, "Beispiel Design")

    def test_an_existing_account_logs_in_to_its_personal_workspace(self) -> None:
        save_document("doc-old", "old.pdf", "Tax", "From before", b"%PDF-old")
        record_requests("chat", 1)
        with closing(_connect(user_database_path(ANNA))) as connection, connection:
            # As the step leaves an account that used the app before it.
            connection.execute("INSERT OR REPLACE INTO workspace_settings VALUES ('onboarded', '1')")

        app = self._run(AppTest.from_function(_workspace_app, default_timeout=30))

        self.assertEqual(app.title[0].value, "Documents")
        self.assertIn("saved: old.pdf", self._texts(app))

    def test_switching_shows_only_the_workspace_and_empties_the_session(self) -> None:
        complete_onboarding(ANNA)
        save_document("doc-p", "personal.pdf", "Other", "Summary", b"%PDF-p")
        business = create_business_workspace(ANNA, "Studio")
        save_document(
            "doc-b",
            "business.pdf",
            "Other",
            "Summary",
            b"%PDF-b",
            workspace_database_path(ANNA, business.workspace_id),
        )
        app = self._run(AppTest.from_function(_workspace_app, default_timeout=30))
        self.assertEqual(self._texts(app), ["letter opened in personal", "saved: personal.pdf"])

        app.sidebar.selectbox[0].select(business.workspace_id)
        self._run(app)

        self.assertEqual(app.title[0].value, "Studio")
        self.assertEqual(self._texts(app), ["letter opened in business", "saved: business.pdf"])
        self.assertEqual(remembered_workspace(ANNA), business)

        # A new session starts where the account left off.
        again = self._run(AppTest.from_function(_workspace_app, default_timeout=30))
        self.assertEqual(again.title[0].value, "Studio")

        app.sidebar.selectbox[0].select("")
        self._run(app)
        self.assertEqual(self._texts(app), ["letter opened in personal", "saved: personal.pdf"])

    def test_a_workspace_id_put_into_the_session_for_another_account_is_ignored(self) -> None:
        complete_onboarding(ANNA)
        save_document("doc-p", "personal.pdf", "Other", "Summary", b"%PDF-p")
        bens = create_business_workspace(BEN, "Bens Laden")
        save_document(
            "doc-ben", "ben.pdf", "Other", "Summary", b"%PDF-ben", workspace_database_path(BEN, bens.workspace_id)
        )
        app = AppTest.from_function(_workspace_app, default_timeout=30)

        # Left over from Ben's sign-in in the same browser session.
        app.session_state["open_workspace"] = (BEN, bens.workspace_id)
        self._run(app)
        self.assertEqual(self._texts(app)[1:], ["saved: personal.pdf"])

        # Claimed for Anna, who has no such workspace.
        app.session_state["open_workspace"] = (ANNA, bens.workspace_id)
        self._run(app)
        self.assertEqual(app.title[0].value, "Documents")
        self.assertEqual(self._texts(app)[1:], ["saved: personal.pdf"])

    def test_a_business_workspace_is_deleted_only_after_confirmation(self) -> None:
        complete_onboarding(ANNA)
        business = create_business_workspace(ANNA, "Studio")
        remember_open_workspace(ANNA, business.workspace_id)
        app = self._run(AppTest.from_function(_workspace_app, default_timeout=30))
        self.assertTrue(self._button(app, "Delete this workspace").disabled)

        app.checkbox[0].check()
        self._run(app)
        self._button(app, "Delete this workspace").click()
        self._run(app)

        self.assertEqual(app.title[0].value, "Documents")
        self.assertEqual(list_workspaces(ANNA), [PERSONAL_WORKSPACE])


@slow
class WholeAppTests(_WorkspaceTestCase):
    """The app itself, from the sign-in page on, in the demo account."""

    def setUp(self) -> None:
        super().setUp()
        patcher = mock.patch.dict("os.environ", {"HAUSKOMPASS_DEMO_MODE": "1", "OPENROUTER_API_KEY": ""})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.app = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=120)

    def _run(self) -> AppTest:
        self.app.run()
        self.assertEqual(len(self.app.exception), 0, self.app.exception)
        return self.app

    def _click(self, label: str) -> AppTest:
        app = self.app
        next(button for button in [*app.button, *app.sidebar.button] if button.label == label).click()
        return self._run()

    def test_personal_is_the_app_as_it_was_and_business_opens_the_dashboard(self) -> None:
        self._run()
        app = self._click("Try the demo")
        self.assertEqual(app.title[0].value, "How would you like to use HausKompass?")
        # Nothing of the app is reachable before the choice.
        self.assertNotIn("Leave the demo", [button.label for button in app.sidebar.button])

        app = self._click("Use it personally")
        self.assertEqual(app.title[0].value, PERSONAL_TITLE)
        self.assertEqual(len(app.sidebar.selectbox), 1)  # the language only

        next(field for field in app.sidebar.text_input if field.label == "Name of the business").set_value("Demo GmbH")
        app = self._click("Create business workspace")
        self.assertEqual(app.title[0].value, "Demo GmbH")
        self.assertEqual(app.subheader[0].value, "Set up your business profile")
        demo = document_store.DEMO_USER_ID
        self.assertEqual([workspace.name for workspace in list_workspaces(demo)], ["", "Demo GmbH"])

        choice = next(box for box in app.sidebar.selectbox if box.label == "Workspace")
        choice.select("")
        app = self._run()
        self.assertEqual(app.title[0].value, PERSONAL_TITLE)
        self.assertEqual(len(app.metric), 0)
        # Still the demo account: the sign-in survives the switch.
        self.assertIn("Leave the demo", [button.label for button in app.sidebar.button])


if __name__ == "__main__":
    unittest.main()
