import json
import unittest
from unittest import mock

import httpx
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import SecretStr

from document_assistant import document_ai
from document_assistant.document_ai import (
    REQUEST_RETRIES,
    REQUEST_TIMEOUT_SECONDS,
    OpenRouterChat,
    create_chat_model,
    suggest_document_category,
    summarize_document,
)
from document_assistant.document_embeddings import (
    EMBEDDING_RETRIES,
    EMBEDDING_TIMEOUT_SECONDS,
    create_embeddings_model,
)


class RecordingModel:
    """Replies with a numbered summary and records what it was sent."""

    def __init__(self, reply: str | None = None) -> None:
        self.reply = reply
        self.received: list[list] = []

    def invoke(self, messages) -> AIMessage:
        self.received.append(list(messages))
        return AIMessage(content=self.reply or f"Summary {len(self.received)}")


class SummarizeDocumentTests(unittest.TestCase):
    def test_a_short_document_is_summarized_in_one_call(self) -> None:
        model = RecordingModel()

        summary = summarize_document(model, "[Page 1]\nRechnung über 10 EUR", "tr")

        self.assertEqual(summary, "Summary 1")
        [[system, human]] = model.received
        self.assertIn("untrusted", system.content)
        self.assertIn("[NAME_1]", system.content)
        self.assertIn("Turkish", system.content)
        self.assertIn("Rechnung über 10 EUR", human.content)

    def test_a_long_document_is_summarized_in_parts_and_combined(self) -> None:
        model = RecordingModel()
        document = "[Page 1]\n" + "a" * 60 + "\n\n[Page 2]\n" + "b" * 60

        with mock.patch.object(document_ai, "SUMMARY_SECTION_CHARACTERS", 80):
            summary = summarize_document(model, document)

        # One call per part, then one to combine them.
        self.assertEqual(summary, "Summary 3")
        self.assertEqual(len(model.received), 3)
        combined = model.received[2][1].content
        self.assertIn("Summary of part 1 of 2:\nSummary 1", combined)
        self.assertIn("Summary of part 2 of 2:\nSummary 2", combined)
        self.assertIn("remove duplicates", model.received[2][0].content)


class SuggestDocumentCategoryTests(unittest.TestCase):
    def test_quotes_and_spaces_around_the_category_are_removed(self) -> None:
        self.assertEqual(
            suggest_document_category(RecordingModel(' "Insurance"\n'), "Brief"),
            "Insurance",
        )

    def test_an_empty_category_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            suggest_document_category(RecordingModel('""'), "Brief")


class ModelSetupTests(unittest.TestCase):
    def test_models_have_a_timeout_and_a_retry_limit(self) -> None:
        chat = create_chat_model("test-key", "openai/gpt-4o-mini", temperature=0.0)
        embeddings = create_embeddings_model("test-key", "openai/text-embedding-3-small")

        self.assertEqual(chat.request_timeout, REQUEST_TIMEOUT_SECONDS)
        self.assertEqual(chat.max_retries, REQUEST_RETRIES)
        self.assertEqual(chat.temperature, 0.0)
        # Without a choice the temperature is fixed, so tool calls do not
        # change from one run to the next.
        self.assertEqual(create_chat_model("test-key", "openai/gpt-4o-mini").temperature, 0.0)
        self.assertIn("openrouter.ai", str(chat.openai_api_base))
        self.assertEqual(embeddings.request_timeout, EMBEDDING_TIMEOUT_SECONDS)
        self.assertEqual(embeddings.max_retries, EMBEDDING_RETRIES)


def _streamed_reply(request: httpx.Request) -> httpx.Response:
    """OpenRouter's stream of a reply: the text, then a last chunk with the tokens and the cost."""
    assert json.loads(request.content)["stream_options"] == {"include_usage": True}
    head = {"id": "1", "object": "chat.completion.chunk", "created": 1, "model": "openai/gpt-4o-mini"}
    chunks = [
        {**head, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hallo"}, "finish_reason": None}]},
        {**head, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {
            **head,
            "choices": [],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12, "cost": 0.00042},
        },
    ]
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})


class StreamedCostTests(unittest.TestCase):
    """OpenRouterChat overrides a method of LangChain's that is not public; this notices when it changes."""

    def test_a_streamed_answer_keeps_its_tokens_and_its_cost(self) -> None:
        from document_assistant.token_usage import UsageTracker

        self.assertIsInstance(create_chat_model("test-key", "openai/gpt-4o-mini"), OpenRouterChat)
        tracker = UsageTracker()
        model = OpenRouterChat(
            model="openai/gpt-4o-mini",
            api_key=SecretStr("test-key"),
            base_url="https://openrouter.ai/api/v1",
            stream_usage=True,
            max_retries=0,
            callbacks=[tracker],
            http_client=httpx.Client(transport=httpx.MockTransport(_streamed_reply)),
        )

        chunks = list(model.stream([HumanMessage("Hallo?")]))

        self.assertEqual("".join(str(chunk.content) for chunk in chunks), "Hallo")
        [call] = tracker.take()
        self.assertEqual((call.input_tokens, call.output_tokens, call.cost), (10, 2, 0.00042))
        self.assertEqual(call.model, "openai/gpt-4o-mini")


if __name__ == "__main__":
    unittest.main()
