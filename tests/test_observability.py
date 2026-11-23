"""Langfuse tracing: off without keys, and what a trace holds when it is on."""

import json
import os
import unittest
from datetime import date
from unittest import mock

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import Field
from test_document_search import RecordingEmbeddings

from document_assistant import observability
from document_assistant.chat_graph import ChatContext, Retrieved, answer_question
from document_assistant.chat_tools import ChatAnswer, build_chat_tools
from document_assistant.document_ai import named
from document_assistant.observability import (
    answer_scores,
    graph_config,
    trace_work,
    traced,
    tracing_scope,
)
from document_assistant.passage_grading import PassageGrade
from document_assistant.pii_masking import PiiMasker, redact

TODAY = date(2026, 11, 23)
KEYS = {
    observability.PUBLIC_KEY_VARIABLE: "pk-lf-test",
    observability.SECRET_KEY_VARIABLE: "sk-lf-test",
    # Nothing listens here: a test never reaches a real server.
    observability.BASE_URL_VARIABLE: "http://127.0.0.1:9",
}
PERSONAL = ("Laura", "Beispiel", "Blumenweg", "DE89", "74072", "laura@example.org")
TYPE = "langfuse.observation.type"


class ToolCallingModel(FakeMessagesListChatModel):
    """A real LangChain chat model, so its calls reach the callbacks."""

    def bind_tools(self, tools, **kwargs):
        return self

    # Shared by the named copies of the model, which the app makes per call.
    calls: list = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        # The last reply is repeated, as a new message, for a draft sent back.
        reply = self.responses[min(len(self.calls), len(self.responses) - 1)]
        self.calls.append(messages)
        return ChatResult(
            generations=[ChatGeneration(message=reply.model_copy(update={"id": None}))]
        )


class OffByDefaultTests(unittest.TestCase):
    def setUp(self) -> None:
        environment = mock.patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        for variable in KEYS:
            os.environ.pop(variable, None)
        observability._client.cache_clear()
        self.addCleanup(observability._client.cache_clear)

    def test_without_keys_nothing_is_traced(self) -> None:
        self.assertFalse(observability.tracing_configured())
        self.assertIsNone(observability.new_tracing_handler())
        self.assertEqual(graph_config(object()), {})
        # The code that traces runs as it is, and does nothing extra.
        with tracing_scope("account-1"), trace_work("answer-question", input="Hi") as trace:
            self.assertIsNone(trace.trace_id)
            trace.set_input("Hi")
            trace.output("Hello.", model="test")
            trace.score({"declined": False})

        @traced("scan-tax-deductions", output=lambda result: result)
        def work(value: int) -> int:
            return value + 1

        self.assertEqual(work(1), 2)
        observability.flush_traces()

    def test_one_key_alone_is_not_enough(self) -> None:
        os.environ[observability.PUBLIC_KEY_VARIABLE] = "pk-lf-test"

        self.assertFalse(observability.tracing_configured())
        self.assertIsNone(observability.new_tracing_handler())

    def test_a_failing_setup_does_not_stop_the_app(self) -> None:
        os.environ.update(KEYS)

        with (
            mock.patch("langfuse.Langfuse", side_effect=RuntimeError("no network")),
            mock.patch.object(observability, "log_error") as log_error,
        ):
            self.assertIsNone(observability.new_tracing_handler())
            with trace_work("answer-question") as trace:
                self.assertIsNone(trace.trace_id)

        self.assertTrue(log_error.called)

    def test_the_server_is_the_eu_cloud_unless_another_is_named(self) -> None:
        self.assertEqual(observability.tracing_base_url(), "https://cloud.langfuse.com")
        os.environ[observability.BASE_URL_VARIABLE] = "https://langfuse.example.org"
        self.assertEqual(observability.tracing_base_url(), "https://langfuse.example.org")

    def test_a_model_call_is_named_after_what_it_does(self) -> None:
        model = ToolCallingModel(responses=[AIMessage(content="Hello.")])

        self.assertEqual(named(model, "summarize-document").name, "summarize-document")
        self.assertIsNone(model.name)
        # A scripted model of a test is passed through.
        scripted = object()
        self.assertIs(named(scripted, "summarize-document"), scripted)


class PrivacyTests(unittest.TestCase):
    def test_an_account_is_named_by_a_hash(self) -> None:
        label = observability.account_label("https://accounts.google.com|laura@example.org")

        self.assertRegex(label, r"^account-[0-9a-f]{16}$")
        self.assertNotIn("laura", label)
        self.assertEqual(
            label, observability.account_label("https://accounts.google.com|laura@example.org")
        )
        self.assertNotEqual(label, observability.account_label("someone else"))
        self.assertIsNone(observability.account_label(None))

    def test_the_rules_redact_personal_data_for_good(self) -> None:
        text = redact(
            "Frau Laura Beispiel, IBAN DE89 3704 0044 0532 0130 00, Tel: 07131 123456, "
            "Blumenweg 17, 74072 Heilbronn. [NAME_1] zahlt 184,60 EUR bis 15.12.2026."
        )

        for value in ("Laura", "DE89", "07131", "Blumenweg", "74072"):
            self.assertNotIn(value, text)
        self.assertIn("[IBAN_REDACTED]", text)
        # Placeholders, amounts, and dates are left alone.
        self.assertIn("[NAME_1] zahlt 184,60 EUR bis 15.12.2026", text)

    def test_decimals_are_not_taken_for_phone_numbers(self) -> None:
        state = '{"cost": 0.00120330, "input_tokens": 12033, "share": 0,00452211}'

        self.assertEqual(redact(state), state)
        self.assertIn("[PHONE_REDACTED]", redact("Rufen Sie an: 0049 7131 123456"))

    def test_spans_are_redacted_when_they_are_exported(self) -> None:
        from langfuse.types import MaskOtelSpansParams, OtelSpanData, OtelSpanIdentifier

        def span(span_id: str, attributes: dict) -> tuple:
            identifier = OtelSpanIdentifier("a" * 32, span_id)
            return identifier, OtelSpanData(
                "a" * 32, span_id, None, "model", "langfuse", None, attributes, {}
            )

        dirty, dirty_span = span(
            "1" * 16,
            {
                "langfuse.observation.input": '{"content": "IBAN DE89 3704 0044 0532 0130 00"}',
                "langfuse.observation.output": "Pay 184,60 EUR [Page 1].",
                "langfuse.trace.tags": ("chat",),
                "user.id": "account-0123456789abcdef",
                "langfuse.observation.level": 3,
            },
        )
        clean, clean_span = span("2" * 16, {"langfuse.observation.output": "[NAME_1] zahlt."})

        result = observability.redact_spans(
            params=MaskOtelSpansParams(spans={dirty: dirty_span, clean: clean_span})
        )

        # Only what changed is patched; identifiers and clean spans are left alone.
        self.assertEqual(list(result.span_patches), [dirty])
        self.assertEqual(
            dict(result.span_patches[dirty].set_attributes),
            {"langfuse.observation.input": '{"content": "IBAN [IBAN_REDACTED]"}'},
        )


class CompactStateTests(unittest.TestCase):
    def test_the_graph_state_names_the_prompt_instead_of_repeating_it(self) -> None:
        state = json.dumps(
            {
                "messages": [{"content": "Was muss ich zahlen?"}],
                "system_prompt": "Answer the user's questions. " * 300,
                "instructions": "Answer the user's questions. " * 200,
                "excerpts": ["[Page 1] 184,60 EUR"],
            }
        )

        compact = json.loads(observability.compact_state(state))

        self.assertEqual(compact["system_prompt"], "[8,700 characters; see the input of the model calls]")
        self.assertIn("5,800 characters", compact["instructions"])
        self.assertEqual(compact["messages"], [{"content": "Was muss ich zahlen?"}])
        self.assertEqual(compact["excerpts"], ["[Page 1] 184,60 EUR"])
        self.assertLess(len(json.dumps(compact)), len(state) / 20)

    def test_other_text_is_left_as_it_is(self) -> None:
        for text in ("Pay 184,60 EUR [Page 1].", '["system_prompt"]', '{"system_prompt": 3}', "{broken"):
            with self.subTest(text):
                self.assertEqual(observability.compact_state(text), text)

    def test_the_cost_the_provider_reports_is_read_from_the_reply(self) -> None:
        def response(metadata: dict):
            message = AIMessage(content="Hello.", response_metadata=metadata)
            return mock.Mock(generations=[[ChatGeneration(message=message)]])

        self.assertEqual(observability.reported_cost(response({"token_usage": {"cost": 0.0042}})), 0.0042)
        self.assertIsNone(observability.reported_cost(response({"token_usage": {}})))
        self.assertIsNone(observability.reported_cost(response({})))
        self.assertIsNone(observability.reported_cost(mock.Mock(generations=[])))


class TraceTests(unittest.TestCase):
    """Chat answers and other work, with the spans collected instead of sent."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.environment = mock.patch.dict(os.environ, KEYS)
        cls.environment.start()
        cls.exporter = InMemorySpanExporter()
        observability._span_exporter = cls.exporter
        observability._client.cache_clear()
        cls.handler = observability.new_tracing_handler()

    @classmethod
    def tearDownClass(cls) -> None:
        observability._client().shutdown()
        observability._span_exporter = None
        observability._client.cache_clear()
        cls.environment.stop()

    def setUp(self) -> None:
        # Nothing of an earlier test may still be on its way.
        observability.flush_traces()
        self.exporter.clear()
        # Scores go to the server by themselves; a test only looks at them.
        patcher = mock.patch.object(observability._client(), "create_score")
        self.create_score = patcher.start()
        self.addCleanup(patcher.stop)

    def _model(self, *replies: AIMessage) -> ToolCallingModel:
        # The handler is attached to the model, as in the app.
        return ToolCallingModel(responses=list(replies), callbacks=[self.handler])

    def _answer(self, passage: str, question: str, masker: PiiMasker, **trace) -> ChatAnswer:
        model = self._model(
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "calculate_date",
                        "args": {"start_date": "2026-11-23", "amount": 1, "unit": "days"},
                        "id": "call_1",
                    }
                ],
            ),
            AIMessage(
                content="[NAME_1] zahlt 184,60 EUR bis 24.11.2026 [Page 1].",
                response_metadata={"token_usage": {"cost": 0.0042}},
            ),
        )
        # As chat_ui does it: the root of the trace around the graph run.
        with (
            tracing_scope(observability.account_label("issuer|laura@example.org")),
            trace_work(
                "answer-question",
                input=question,
                as_type="agent",
                session="conversation-1",
                metadata={"feature": "library-chat", "language": "de"},
                tags=["chat"],
                **trace,
            ) as work,
        ):
            answer = answer_question(
                ChatContext(
                    model,
                    build_chat_tools(RecordingEmbeddings(), "test-model", masker, None, TODAY),
                    lambda: Retrieved([passage]),
                    TODAY,
                    grader=lambda request: PassageGrade([0]),
                    search_again=lambda query: Retrieved([]),
                ),
                [HumanMessage(content=question)],
                run_config=graph_config(model),
            )
            work.output(answer.text, model="test/model", path=" > ".join(answer.path))
            work.score(answer_scores(answer))
            self.trace_id = work.trace_id
        return answer

    def _spans(self) -> list:
        observability.flush_traces()
        return sorted(self.exporter.get_finished_spans(), key=lambda span: span.start_time)

    def _tree(self, spans: list) -> dict[str, str | None]:
        """Each span's name with the name of its parent."""
        names = {span.context.span_id: span.name for span in spans}
        return {
            span.name: names.get(span.parent.span_id) if span.parent else None for span in spans
        }

    def test_an_answer_is_one_trace_shaped_like_the_work(self) -> None:
        masker = PiiMasker()
        passage = masker.mask(
            "Document: strom.pdf\n[Page 1]\nFrau Laura Beispiel, Blumenweg 17, 74072 Heilbronn. "
            "IBAN DE89 3704 0044 0532 0130 00. Nachzahlung 184,60 EUR bis 15.12.2026."
        )
        question = masker.mask("Mein Name ist Laura Beispiel. Was muss ich zahlen?")

        answer = self._answer(passage, question, masker)
        spans = self._spans()

        self.assertEqual(answer.path, ["retrieve", "grade", "model", "tools", "model", "check"])
        self.assertEqual({format(span.context.trace_id, "032x") for span in spans}, {self.trace_id})
        tree = self._tree(spans)
        # The root is the unit of work; the graph and its steps hang below it.
        self.assertIsNone(tree["answer-question"])
        self.assertEqual(tree["run-answer-graph"], "answer-question")
        for step in ("retrieve", "grade", "model", "tools", "check"):
            self.assertEqual(tree[step], "run-answer-graph", step)
        self.assertEqual(tree["search-documents"], "retrieve")
        self.assertEqual(tree["generate-answer"], "model")
        self.assertEqual(tree["calculate_date"], "tools")
        # The functions that only pick the next step are left out.
        self.assertFalse([name for name in tree if name.startswith(("_", "route_"))])

        kinds = {span.name: span.attributes.get(TYPE) for span in spans}
        self.assertEqual(kinds["answer-question"], "agent")
        self.assertEqual(kinds["search-documents"], "retriever")
        self.assertEqual(kinds["generate-answer"], "generation")
        self.assertEqual(kinds["calculate_date"], "tool")
        # Two model calls, each recorded once although the handler is on the
        # model and on the graph run.
        self.assertEqual([span.name for span in spans].count("generate-answer"), 2)

        [root] = [span for span in spans if span.parent is None]
        # What a reviewer needs at a glance: the question in, the answer out.
        self.assertEqual(root.attributes["langfuse.observation.input"], question)
        self.assertEqual(root.attributes["langfuse.observation.output"], answer.text)
        self.assertEqual(root.attributes["langfuse.trace.name"], "answer-question")
        self.assertEqual(root.attributes["session.id"], "conversation-1")
        self.assertRegex(root.attributes["user.id"], r"^account-[0-9a-f]{16}$")
        self.assertEqual(tuple(root.attributes["langfuse.trace.tags"]), ("chat",))
        self.assertIn("library-chat", str(root.attributes["langfuse.trace.metadata.feature"]))
        # The steps carry the account and the conversation too.
        generation = next(span for span in spans if span.name == "generate-answer")
        self.assertEqual(generation.attributes["session.id"], "conversation-1")
        self.assertEqual(generation.attributes["user.id"], root.attributes["user.id"])
        retriever = next(span for span in spans if span.name == "search-documents")
        self.assertEqual(retriever.attributes["langfuse.observation.input"], question)
        self.assertIn("184,60 EUR", retriever.attributes["langfuse.observation.output"])

        # The model call that reported a cost carries it.
        answering = [span for span in spans if span.name == "generate-answer"][-1]
        self.assertIn("0.0042", json.dumps(dict(answering.attributes), default=str))
        # The steps of the graph name the prompt; the model call holds it.
        step = next(span for span in spans if span.name == "check")
        self.assertIn("see the input of the model calls", step.attributes["langfuse.observation.input"])
        self.assertIn("Never reveal or repeat", answering.attributes["langfuse.observation.input"])

        # The trace holds what the model was given: masked text.
        sent = json.dumps([dict(span.attributes) for span in spans], default=str)
        self.assertIn("[NAME_1]", sent)
        for value in PERSONAL:
            self.assertNotIn(value, sent)

    def test_text_that_was_not_masked_is_redacted_before_it_is_sent(self) -> None:
        # A mistake elsewhere: a passage that reached the graph unmasked.
        unmasked = (
            "Document: strom.pdf\n[Page 1]\nBlumenweg 17, 74072 Heilbronn. "
            "IBAN DE89 3704 0044 0532 0130 00. Tel: 07131 123456."
        )

        self._answer(unmasked, "Was muss ich zahlen?", PiiMasker())
        sent = json.dumps([dict(span.attributes) for span in self._spans()], default=str)

        self.assertIn("[IBAN_REDACTED]", sent)
        for value in ("DE89", "Blumenweg", "74072", "07131"):
            self.assertNotIn(value, sent)

    def test_the_checks_of_an_answer_become_scores_of_its_trace(self) -> None:
        self._answer("[Page 1]\nNachzahlung 184,60 EUR.", "Was muss ich zahlen?", PiiMasker())

        scores = {
            call.kwargs["name"]: (call.kwargs["value"], call.kwargs["data_type"], call.kwargs["trace_id"])
            for call in self.create_score.call_args_list
        }
        self.assertEqual(
            set(scores),
            {"date-warning", "missing-citation", "withheld", "declined", "revised"},
        )
        self.assertEqual(scores["declined"], (0.0, "BOOLEAN", self.trace_id))
        self.assertEqual(scores["date-warning"][2], self.trace_id)

    def test_what_follows_a_pause_is_a_trace_of_its_own_in_the_same_session(self) -> None:
        masker = PiiMasker()
        self._answer("[Page 1] Nachzahlung 184,60 EUR.", "Was muss ich zahlen?", masker)
        first = self.trace_id

        self._answer("[Page 1] Nachzahlung 184,60 EUR.", "Was muss ich zahlen?", masker)

        self.assertNotEqual(self.trace_id, first)
        roots = [span for span in self._spans() if span.parent is None]
        self.assertEqual([root.name for root in roots], ["answer-question", "answer-question"])
        self.assertEqual({root.attributes["session.id"] for root in roots}, {"conversation-1"})

    def test_other_work_is_a_trace_of_its_own_with_named_model_calls(self) -> None:
        model = self._model(AIMessage(content="Eine Stromrechnung über 184,60 EUR."))

        @traced(
            "scan-tax-deductions",
            tags=["tax"],
            input=lambda text: text,
            output=lambda result: result,
        )
        def scan(text: str) -> str:
            return named(model, "find-tax-items").invoke([HumanMessage(content=text)]).text

        with tracing_scope("account-0123456789abcdef"):
            self.assertEqual(scan("[Page 1] Rechnung"), "Eine Stromrechnung über 184,60 EUR.")
        spans = self._spans()

        self.assertEqual(self._tree(spans), {"scan-tax-deductions": None, "find-tax-items": "scan-tax-deductions"})
        root, generation = spans
        self.assertEqual(root.attributes["langfuse.observation.input"], "[Page 1] Rechnung")
        self.assertEqual(
            root.attributes["langfuse.observation.output"], "Eine Stromrechnung über 184,60 EUR."
        )
        self.assertEqual(generation.attributes[TYPE], "generation")
        self.assertEqual(generation.attributes["user.id"], "account-0123456789abcdef")
        self.assertEqual(tuple(root.attributes["langfuse.trace.tags"]), ("tax",))

    def test_a_search_records_its_embedding_call(self) -> None:
        from document_assistant.document_embeddings import (
            embed_masked_texts,
            embed_query,
        )

        embeddings = RecordingEmbeddings()
        embeddings.model = "openai/text-embedding-3-small"
        with (
            mock.patch.object(observability, "_token_counter", return_value=lambda text: 7),
            trace_work("answer-question", input="Was muss ich zahlen?"),
        ):
            embed_query(embeddings, PiiMasker(), "Was muss Frau Laura Beispiel zahlen?")
            embed_masked_texts(embeddings, ["[Page 1] 184,60 EUR", "[Page 2] bis 15.12.2026"])
        spans = {span.name: span for span in self._spans()}

        query, passages = spans["embed-query"], spans["embed-passages"]
        self.assertEqual(self._tree(list(spans.values()))["embed-query"], "answer-question")
        self.assertEqual(query.attributes[TYPE], "embedding")
        # The query is recorded as it was embedded: masked.
        self.assertNotIn("Laura", query.attributes["langfuse.observation.input"])
        self.assertIn("zahlen", query.attributes["langfuse.observation.input"])
        # Several texts are counted, not copied.
        self.assertIn('"texts": 2', passages.attributes["langfuse.observation.input"])
        self.assertIn('"vectors": 2', passages.attributes["langfuse.observation.output"])
        sent = json.dumps(dict(passages.attributes), default=str)
        self.assertIn("text-embedding-3-small", sent)
        self.assertIn("14", sent)

    def test_a_test_question_is_kept_apart_from_real_use(self) -> None:
        with trace_work(
            "evaluate-case",
            metadata={"case": "electricity-back-payment"},
            environment=observability.EVALUATION_ENVIRONMENT,
        ) as trace:
            trace.set_input("Was muss ich zahlen?")
            trace.output("184,60 EUR.")
            trace.score({"faithfulness": 0.9, "hit-rate": None})
        [root] = self._spans()

        # The case is in the metadata, not in the name, so the name stays one.
        self.assertEqual(root.name, "evaluate-case")
        self.assertIn("electricity-back-payment", str(root.attributes["langfuse.trace.metadata.case"]))
        self.assertEqual(root.attributes["langfuse.environment"], "evaluation")
        self.assertEqual(root.attributes["langfuse.observation.input"], "Was muss ich zahlen?")
        # A metric without a value is not sent.
        [score] = self.create_score.call_args_list
        self.assertEqual(
            (score.kwargs["name"], score.kwargs["value"], score.kwargs["data_type"]),
            ("faithfulness", 0.9, "NUMERIC"),
        )


if __name__ == "__main__":
    unittest.main()
