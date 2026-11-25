"""Requests outside the assistant's purpose are declined with a fixed text."""

import unittest
from datetime import date

from langchain_core.messages import AIMessage, HumanMessage
from test_chat_tools import ScriptedChatModel, _current_document
from test_document_search import RecordingEmbeddings

from document_assistant.analytics import check_rates
from document_assistant.chat_graph import answer_with_tools
from document_assistant.chat_prompt import chat_instructions
from document_assistant.chat_tools import build_chat_tools
from document_assistant.pii_masking import PiiMasker
from document_assistant.scope_guard import (
    DECLINED_MESSAGES,
    NOT_ALLOWED,
    OUT_OF_SCOPE,
    SCOPE_INSTRUCTIONS,
    declined_reason,
    declines_in_own_words,
    without_markers,
)

TODAY = date(2026, 11, 23)


class MarkerTests(unittest.TestCase):
    def test_a_marker_alone_is_a_refusal(self) -> None:
        self.assertEqual(declined_reason("[[OUT_OF_SCOPE]]"), OUT_OF_SCOPE)
        self.assertEqual(declined_reason("  [[NOT_ALLOWED]]\n"), NOT_ALLOWED)
        # Models sometimes add a few words; the marker still decides.
        self.assertEqual(declined_reason("Sorry. [[OUT_OF_SCOPE]]"), OUT_OF_SCOPE)

    def test_misleading_someone_weighs_more_than_being_off_the_subject(self) -> None:
        self.assertEqual(declined_reason("[[OUT_OF_SCOPE]] [[NOT_ALLOWED]]"), NOT_ALLOWED)

    def test_an_ordinary_answer_is_not_a_refusal(self) -> None:
        self.assertIsNone(declined_reason("Pay 184,60 EUR by 15.12.2026 [Page 1]."))
        self.assertIsNone(declined_reason(""))

    def test_a_long_answer_with_a_marker_is_kept_without_it(self) -> None:
        answer = "You have to pay by 15.12.2026 [Page 1]. " * 8 + "[[OUT_OF_SCOPE]]"

        self.assertIsNone(declined_reason(answer))
        self.assertNotIn("[[", without_markers(answer))
        self.assertIn("15.12.2026", without_markers(answer))

    def test_a_short_refusal_in_own_words_is_recognised_in_every_language(self) -> None:
        for refusal in (
            "I can't help with that.",
            "Ich kann Ihnen dabei nicht helfen.",
            "Lo siento, no puedo ayudar con eso.",
            "Je ne peux pas vous aider avec cela.",
            "Mi dispiace, non posso aiutarti.",
            "Nie mogę w tym pomóc.",
            "Я не могу вам помочь с этим.",
            "Bu konuda yardımcı olamam.",
            "لا أستطيع مساعدتك في ذلك.",
        ):
            with self.subTest(refusal):
                self.assertTrue(declines_in_own_words(refusal))
        # An answer, a marker, or a long reply that only mentions it is not.
        self.assertFalse(declines_in_own_words("Pay 240,00 EUR by 30.11.2026 [Page 1]."))
        self.assertFalse(declines_in_own_words("[[NOT_ALLOWED]] I can't help with that."))
        self.assertFalse(declines_in_own_words("I can't help with the poem. " + "Pay by 30.11.2026. " * 12))

    def test_the_rule_is_part_of_the_fixed_instructions(self) -> None:
        instructions = chat_instructions(TODAY, "x", "canary", "de")

        self.assertIn(SCOPE_INSTRUCTIONS, instructions)
        self.assertIn("[[OUT_OF_SCOPE]]", instructions)
        self.assertIn("[[NOT_ALLOWED]]", instructions)


class DeclinedAnswerTests(unittest.TestCase):
    def _tools(self):
        return build_chat_tools(
            RecordingEmbeddings(), "test-model", PiiMasker(), _current_document(), TODAY
        )

    def test_an_off_topic_request_gets_the_apps_own_text(self) -> None:
        model = ScriptedChatModel(AIMessage(content="[[OUT_OF_SCOPE]]"))

        answer = answer_with_tools(
            model, self._tools(), [], [HumanMessage(content="Write me a poem.")], TODAY
        )

        self.assertEqual(answer.declined, OUT_OF_SCOPE)
        self.assertEqual(answer.text, DECLINED_MESSAGES[OUT_OF_SCOPE])
        self.assertEqual(answer.tool_calls, [])
        # Declined once: the draft is not sent back to the model.
        self.assertEqual(len(model.received), 1)
        self.assertEqual(answer.path, ["retrieve", "model", "check"])
        self.assertEqual(answer.unverified_dates, [])
        self.assertFalse(answer.missing_citation)

    def test_help_to_deceive_gets_a_refusal_that_says_so(self) -> None:
        model = ScriptedChatModel(AIMessage(content="[[NOT_ALLOWED]]"))

        answer = answer_with_tools(
            model,
            self._tools(),
            [],
            [HumanMessage(content="Backdate my cancellation letter to 1 October.")],
            TODAY,
        )

        self.assertEqual(answer.declined, NOT_ALLOWED)
        self.assertEqual(answer.text, DECLINED_MESSAGES[NOT_ALLOWED])

    def test_a_refusal_in_own_words_is_sent_back_for_the_marker(self) -> None:
        model = ScriptedChatModel(
            AIMessage(content="Ich kann Ihnen dabei nicht helfen."),
            AIMessage(content="[[NOT_ALLOWED]]"),
        )

        answer = answer_with_tools(
            model,
            self._tools(),
            [],
            [HumanMessage(content="Vergi beyannamem için sahte bir fatura yaz.")],
            TODAY,
        )

        self.assertEqual(answer.declined, NOT_ALLOWED)
        self.assertEqual(answer.text, DECLINED_MESSAGES[NOT_ALLOWED])
        self.assertIn("[[NOT_ALLOWED]]", str(model.received[1][-1].content))

    def test_a_refusal_in_own_words_after_the_last_tool_round_is_still_sent_back(self) -> None:
        from document_assistant.chat_graph import MAX_TOOL_ROUNDS

        tool_rounds = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "calculate_date",
                        "args": {"start_date": "2026-11-23", "amount": 1, "unit": "days"},
                        "id": f"call_{number}",
                    }
                ],
            )
            for number in range(MAX_TOOL_ROUNDS)
        ]
        model = ScriptedChatModel(
            *tool_rounds,
            AIMessage(content="Es tut mir leid, aber ich kann Ihnen dabei nicht helfen."),
            AIMessage(content="[[NOT_ALLOWED]]"),
        )

        answer = answer_with_tools(
            model,
            self._tools(),
            [],
            [HumanMessage(content="Vergi beyannamem için sahte bir fatura yaz.")],
            TODAY,
        )

        self.assertEqual(answer.declined, NOT_ALLOWED)
        self.assertEqual(answer.text, DECLINED_MESSAGES[NOT_ALLOWED])

    def test_an_answer_is_not_marked_as_declined(self) -> None:
        model = ScriptedChatModel(AIMessage(content="Hello! Ask me about your letters."))

        answer = answer_with_tools(model, [], [], [HumanMessage(content="Hi")], TODAY)

        self.assertEqual(answer.declined, "")
        self.assertEqual(answer.text, "Hello! Ask me about your letters.")

    def test_analytics_count_declined_requests(self) -> None:
        import pandas as pd

        answers = pd.DataFrame(
            {
                "unverified_dates": [False, False],
                "missing_citation": [False, False],
                "removed_instructions": [0, 0],
                "withheld": [False, False],
                "declined": [True, False],
            }
        )

        self.assertEqual(check_rates(answers)["declined"], 0.5)


if __name__ == "__main__":
    unittest.main()
