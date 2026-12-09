import tempfile
import unittest
from contextlib import closing
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest import mock

import database_key  # noqa: F401  (a key for the temporary test databases)
from langchain_core.messages import AIMessage, HumanMessage
from test_chat_tools import RecordingEmbeddings, ScriptedChatModel

from document_assistant import document_store
from document_assistant.chat_graph import (
    CHECKPOINTER,
    PausedAnswerLostError,
    PendingConfirmation,
    Resume,
    answer_question,
)
from document_assistant.chat_records import ToolCallRecord
from document_assistant.chat_retrieval import ChatContext, Retrieved
from document_assistant.chat_tools import build_chat_tools
from document_assistant.checkpoint_store import DATABASE_KEY, KEPT_HOURS, AccountCheckpointer
from document_assistant.document_store import DEMO_USER_ID, _connect, user_database_path
from document_assistant.paused_answers import (
    PAUSED_HOURS,
    PausedChat,
    delete_paused_chat,
    load_paused_chat,
    save_paused_chat,
)
from document_assistant.pii_masking import PiiMasker
from document_assistant.rag_trace import RetrievalTrace

TODAY = date(2026, 10, 28)
CHAT = "library_conversation_id"


class PausedAnswerTests(unittest.TestCase):
    """A paused answer is taken up again after the process that held it is gone."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database_path = Path(directory.name) / "documents.db"
        self.masker = PiiMasker()
        self.suggestion = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "suggest_calendar_entry",
                    "args": {"due_date": "2026-12-24", "title": "Pay the bill"},
                    "id": "call_1",
                }
            ],
        )
        self.model = ScriptedChatModel(self.suggestion, AIMessage(content="Done."))
        self.saved: list[str] = []
        self.context = ChatContext(
            self.model,
            build_chat_tools(RecordingEmbeddings(), "test-model", self.masker, None, TODAY, self.database_path),
            lambda: Retrieved(
                ["[Page 1]\nZahlbar bis 24.12.2026"],
                RetrievalTrace("masked", "test-model", 3, "1 passages", []),
            ),
            TODAY,
            add_calendar_entry=self._save,
            checkpoint_database=self.database_path,
        )

    def _save(self, result: str) -> bool:
        self.saved.append(result)
        return True

    def _pause(self, now: datetime | None = None) -> PendingConfirmation:
        """Ask, let the answer pause, and keep the paused chat."""
        pending = answer_question(self.context, [HumanMessage(content="Remind me.")])
        self.assertIsInstance(pending, PendingConfirmation)
        name = self.masker.mask("Frau Laura Beispiel")
        messages = [
            {"role": "user", "content": "Who wrote?"},
            {
                "role": "assistant",
                "content": f"{name} wrote.",
                "tool_calls": [ToolCallRecord("calculate_date", {"amount": 1}, "{}")],
                "sources": ["[Page 1]\nBrief"],
            },
            {"role": "user", "content": "Remind me."},
        ]
        save_paused_chat(
            CHAT,
            PausedChat(pending, "conversation-1", messages, self.masker.state(), ["retrieve", "model"]),
            self.database_path,
            now,
        )
        return pending

    def test_the_paused_graph_is_kept_in_the_encrypted_database(self) -> None:
        pending = self._pause()
        config = {"configurable": {"thread_id": pending.thread_id, DATABASE_KEY: self.database_path}}
        # Another server process, or the app after a restart, finds it there.
        elsewhere = AccountCheckpointer(serde=CHECKPOINTER.serde)
        self.assertIsNotNone(elsewhere.get_tuple(config))
        with closing(_connect(self.database_path)) as connection:
            stored = connection.execute("SELECT count(*) FROM graph_checkpoints").fetchone()[0]
        # Written once, when the run paused, not after every step.
        self.assertEqual(stored, 1)

        answer_question(self.context, [], resume=Resume(pending, True))

        # Once answered, it is gone.
        self.assertIsNone(elsewhere.get_tuple(config))
        with closing(_connect(self.database_path)) as connection:
            left = [
                connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                for table in ("graph_checkpoints", "graph_writes")
            ]
        self.assertEqual(left, [0, 0])

    def test_an_answer_that_is_never_decided_is_deleted_after_a_day(self) -> None:
        pending = self._pause()
        config = {"configurable": {"thread_id": pending.thread_id, DATABASE_KEY: self.database_path}}
        later = datetime.now(UTC) + timedelta(hours=KEPT_HOURS + 1)
        with mock.patch("document_assistant.checkpoint_store.datetime") as clock:
            clock.now.return_value = later
            # The next answer saved sweeps the abandoned one away.
            answer_question(self.context, [HumanMessage(content="Anything else?")])

        self.assertIsNone(CHECKPOINTER.get_tuple(config))
        with self.assertRaises(PausedAnswerLostError):
            answer_question(self.context, [], resume=Resume(pending, True))

    def test_a_paused_answer_is_resumed_after_a_restart(self) -> None:
        pending = self._pause()

        paused = load_paused_chat(CHAT, self.database_path)

        self.assertEqual(paused.pending, pending)
        self.assertEqual(paused.conversation_id, "conversation-1")
        self.assertEqual(paused.path, ["retrieve", "model"])
        self.assertEqual([m["role"] for m in paused.messages], ["user", "assistant", "user"])
        self.assertEqual(
            paused.messages[1]["tool_calls"],
            [ToolCallRecord("calculate_date", {"amount": 1}, "{}")],
        )
        # A new masker gives the old placeholders their values back.
        masker = PiiMasker()
        masker.restore(paused.masker_state)
        self.assertEqual(masker.unmask(paused.messages[1]["content"]), "Frau Laura Beispiel wrote.")
        self.assertEqual(masker.mask("Frau Laura Beispiel"), self.masker.mask("Frau Laura Beispiel"))

        answer = answer_question(self.context, [], resume=Resume(paused.pending, True))

        self.assertEqual(answer.text, "Done.")
        self.assertEqual(len(self.saved), 1)
        self.assertIn("added to the calendar", self.model.received[1][-1].content)
        # What was found before the pause came back with the graph.
        self.assertEqual(answer.sources, ["[Page 1]\nZahlbar bis 24.12.2026"])
        self.assertEqual(answer.retrieval.masked_query, "masked")

    def test_the_copy_stays_until_it_is_deleted(self) -> None:
        pending = self._pause()

        # Still there for a second restart before the user has decided.
        self.assertIsNotNone(load_paused_chat(CHAT, self.database_path))
        self.assertIsNotNone(load_paused_chat(CHAT, self.database_path))
        self.assertIsNone(load_paused_chat("another_chat", self.database_path))

        delete_paused_chat(CHAT, self.database_path)

        self.assertIsNone(load_paused_chat(CHAT, self.database_path))
        # Deleting the chat leaves the paused graph alone.
        config = {"configurable": {"thread_id": pending.thread_id, DATABASE_KEY: self.database_path}}
        self.assertIsNotNone(CHECKPOINTER.get_tuple(config))

    def test_a_chat_whose_graph_is_gone_is_removed(self) -> None:
        # For example one paused by an earlier version, which kept the graph in memory.
        pending = self._pause()
        CHECKPOINTER.delete_thread_in(pending.thread_id, self.database_path)

        self.assertIsNone(load_paused_chat(CHAT, self.database_path))
        with closing(_connect(self.database_path)) as connection:
            self.assertEqual(connection.execute("SELECT count(*) FROM paused_answers").fetchone()[0], 0)

    def test_an_answer_that_waited_too_long_is_not_brought_back(self) -> None:
        asked = datetime(2026, 10, 28, 9, 0, tzinfo=UTC)
        self._pause(asked)

        in_time = asked + timedelta(hours=PAUSED_HOURS - 1)
        self.assertIsNotNone(load_paused_chat(CHAT, self.database_path, in_time))
        too_late = asked + timedelta(hours=PAUSED_HOURS + 1)
        self.assertIsNone(load_paused_chat(CHAT, self.database_path, too_late))
        # It was removed, not only skipped.
        self.assertIsNone(load_paused_chat(CHAT, self.database_path, in_time))

    def test_a_copy_this_version_cannot_read_is_removed(self) -> None:
        self._pause()
        with closing(_connect(self.database_path)) as connection, connection:
            connection.execute("UPDATE paused_answers SET paused_json = '{\"thread_id\": 1}'")

        self.assertIsNone(load_paused_chat(CHAT, self.database_path))

        with closing(_connect(self.database_path)) as connection:
            rows = connection.execute("SELECT count(*) FROM paused_answers").fetchone()[0]
        self.assertEqual(rows, 0)

    def test_a_new_pause_replaces_the_one_before(self) -> None:
        self._pause()
        self.model.replies = [self.suggestion, AIMessage(content="Done.")]
        second = answer_question(self.context, [HumanMessage(content="Remind me again.")])
        save_paused_chat(CHAT, PausedChat(second, "conversation-2", [], PiiMasker().state(), []), self.database_path)

        self.assertEqual(load_paused_chat(CHAT, self.database_path).pending, second)

    def test_the_shared_demo_account_keeps_no_paused_chat(self) -> None:
        # Everybody in the demo shares one account: one visitor's question
        # must not come up in the next visitor's chat.
        with mock.patch.object(document_store, "USERS_DIRECTORY", self.database_path.parent):
            demo_path = user_database_path(DEMO_USER_ID)
            save_paused_chat(
                CHAT,
                PausedChat(PendingConfirmation("thread-3", []), "c", [], PiiMasker().state(), []),
                demo_path,
            )

            self.assertFalse(demo_path.exists())
            self.assertIsNone(load_paused_chat(CHAT, demo_path))


if __name__ == "__main__":
    unittest.main()
