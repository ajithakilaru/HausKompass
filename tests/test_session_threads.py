"""The steps of the chat's graph run in the page's session, also on the threads of a streamed answer."""

import unittest
from pathlib import Path

import database_key  # noqa: F401  (a key for the temporary test databases)
from streamlit.testing.v1 import AppTest

from document_assistant.document_store import set_user_id_provider


def _streamed_chat(carry: bool) -> None:
    """A streamed answer whose search needs the signed-in account, as the library chat's does."""
    import sys
    from contextlib import nullcontext
    from datetime import date

    import streamlit as st
    from langchain_core.messages import HumanMessage

    from document_assistant import document_store
    from document_assistant.chat_graph import answer_question
    from document_assistant.chat_retrieval import ChatContext, Retrieved
    from document_assistant.rag_trace import RetrievalTrace
    from document_assistant.session_threads import carry_session

    StreamingModel = sys.modules["test_answer_drafts"].StreamingModel
    st.session_state.setdefault("signed_in", "anna@example.com")
    # As ui.py does: the account is the session's.
    document_store.set_user_id_provider(lambda: st.session_state.get("signed_in"))
    searched: list[str] = []

    def search() -> Retrieved:
        searched.append(str(document_store.resolve_database_path(document_store.DATABASE_PATH)))
        return Retrieved(["[Page 1]\nZahlbar bis 24.12.2026"], RetrievalTrace("masked", "m", 3, "1", []))

    try:
        with carry_session() if carry else nullcontext():
            answer = answer_question(
                ChatContext(StreamingModel(reply="The bill is due on 24.12.2026."), [], search, date(2026, 10, 28)),
                [HumanMessage(content="When is it due?")],
                # A draft callback: the answer streams, its steps run on worker threads.
                on_draft=lambda draft: None,
            )
        st.write(answer.text)
        st.write(searched[0])
    except document_store.NotSignedInError as error:
        st.error(type(error).__name__)


class StreamedAnswerSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        import test_answer_drafts  # noqa: F401  (the streaming model the app script uses)

        self.addCleanup(set_user_id_provider, None)

    def _run(self, carry: bool) -> AppTest:
        app = AppTest.from_function(_streamed_chat, args=(carry,), default_timeout=60)
        app.run()
        self.assertFalse(app.exception, app.exception)
        return app

    def test_the_search_of_a_streamed_answer_finds_the_signed_in_account(self) -> None:
        app = self._run(carry=True)

        self.assertEqual(app.error, [])
        texts = [element.value for element in app.markdown]
        self.assertTrue(texts[0].startswith("The bill is due on 24.12.2026."))
        self.assertIn("users", Path(texts[1]).parts)

    def test_without_the_session_the_steps_would_not_know_the_account(self) -> None:
        # What the chat did before: the reason carry_session is there.
        app = self._run(carry=False)

        self.assertEqual([element.value for element in app.error], ["NotSignedInError"])


if __name__ == "__main__":
    unittest.main()
