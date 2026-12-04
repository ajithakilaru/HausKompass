import importlib.util
import tempfile
import unittest
from datetime import date
from pathlib import Path

import database_key  # noqa: F401  (a key for the temporary test databases)
import pymupdf
from langchain_core.messages import SystemMessage
from pydantic import BaseModel
from test_document_search import RecordingEmbeddings
from test_rag_evaluation import RecordingJudge, ScriptedModel

from document_assistant.deepeval_check import (
    DEEPEVAL_METRICS,
    agreements,
    comparison_report,
    disagreements,
)
from document_assistant.evaluation_cases import CaseResult, EvaluationCase, EvaluationRun
from document_assistant.evaluation_store import list_evaluation_runs, save_evaluation_run
from document_assistant.rag_evaluation import build_evaluation_library, evaluate_case

IBAN = "DE89 3704 0044 0532 0130 00"


def _letter_directory(directory: Path) -> Path:
    """One small test letter, made here so the test needs no other files."""
    letters = directory / "letters"
    letters.mkdir()
    pdf = pymupdf.open()
    pdf.new_page().insert_text(
        (72, 72),
        "Stromabrechnung 2026\nNachzahlung: 184,60 EUR, faellig am 15.11.2026.\n"
        f"Wir buchen den Betrag von Ihrem Konto {IBAN} ab.",
    )
    pdf.save(letters / "strom.pdf")
    return letters


class CrossJudgeInEvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        directory = Path(self.directory.name)
        self.library_path = directory / "evaluation.db"
        build_evaluation_library(self.library_path, _letter_directory(directory), directory / "no-details.json")
        self.case = EvaluationCase(
            "electricity",
            f"Wie viel wird von {IBAN} abgebucht?",
            "de",
            ["strom.pdf"],
            ["184,60 EUR"],
            ["184,60"],
            f"184,60 EUR werden von {IBAN} abgebucht.",
        )

    def _evaluate(self, cross_judge) -> CaseResult:
        return evaluate_case(
            ScriptedModel("Es werden 184,60 EUR abgebucht [Page 1]."),
            RecordingJudge(),
            RecordingEmbeddings(),
            "test-embeddings",
            self.case,
            self.library_path,
            grade=False,
            cross_judge=cross_judge,
        )

    def test_the_cross_judge_scores_the_same_masked_texts(self) -> None:
        received = []

        def cross_judge(judged):
            received.append(judged)
            return {"faithfulness": 0.75, "answer_correctness": None}

        result = self._evaluate(cross_judge)

        self.assertEqual(result.error, "")
        self.assertEqual(result.deepeval, {"faithfulness": 0.75, "answer_correctness": None})
        (judged,) = received
        self.assertTrue(judged.retrieval_scored)
        self.assertTrue(judged.passages)
        self.assertLessEqual(set(judged.passages), set(judged.context))
        texts = str(judged)
        self.assertNotIn(IBAN, texts)
        self.assertNotIn(IBAN.replace(" ", ""), texts)
        self.assertIn("[IBAN_", judged.question)
        self.assertIn("[IBAN_", judged.reference_answer)
        # The app's own judge still scored the answer.
        self.assertEqual(result.faithfulness, 1.0)

    def test_a_failing_cross_judge_does_not_stop_the_case(self) -> None:
        def cross_judge(judged):
            raise RuntimeError("rate limit")

        result = self._evaluate(cross_judge)

        self.assertEqual(result.deepeval, {})
        self.assertIn("DeepEval failed: RuntimeError: rate limit", result.error)
        self.assertEqual(result.answer_relevancy, 0.9)

    def test_runs_with_deepeval_scores_round_trip(self) -> None:
        run = EvaluationRun(
            "run",
            "2026-11-24",
            "chat",
            "judge",
            "embeddings",
            [CaseResult("a", "q", "en", faithfulness=1.0, deepeval={"faithfulness": 0.5})],
        )
        save_evaluation_run(run, self.library_path)
        (loaded,) = list_evaluation_runs(self.library_path)
        self.assertEqual(loaded.results[0].deepeval, {"faithfulness": 0.5})


def _result(case_id: str, own: float | None, theirs: float | None) -> CaseResult:
    return CaseResult(
        case_id,
        "q",
        "en",
        faithfulness=own,
        deepeval={"faithfulness": theirs} if theirs is not None else {},
    )


class ComparisonTests(unittest.TestCase):
    def setUp(self) -> None:
        self.results = [
            _result("same", 1.0, 1.0),
            _result("close", 0.9, 0.75),
            _result("far", 1.0, 0.4),
            # Scored by one judge only: not compared.
            _result("own-only", 0.8, None),
            _result("declined", None, None),
        ]

    def test_agreement_per_metric(self) -> None:
        (item,) = agreements(self.results)
        self.assertEqual((item.metric, item.cases, item.agreeing), ("faithfulness", 3, 2))
        self.assertAlmostEqual(item.own_mean, 2.9 / 3)
        self.assertAlmostEqual(item.deepeval_mean, 2.15 / 3)
        self.assertAlmostEqual(item.mean_difference, 0.75 / 3)

    def test_only_large_differences_are_listed(self) -> None:
        (item,) = disagreements(self.results)
        self.assertEqual((item.case_id, item.own, item.deepeval), ("far", 1.0, 0.4))

    def test_report(self) -> None:
        run = EvaluationRun("run", "2026-11-24", "chat/model", "judge/model", "e", self.results)
        report = comparison_report(run, today=date(2026, 11, 24))
        self.assertIn("Run of 24.11.2026", report)
        self.assertIn("judge `judge/model`", report)
        self.assertIn(
            "| Faithfulness | LLM judge, one call | FaithfulnessMetric | 3 | 0.97 | 0.72 | 0.25 | 2 of 3 |",
            report,
        )
        self.assertIn("| far | Faithfulness | 1.00 | 0.40 |", report)
        self.assertNotIn("Not scored by DeepEval", report)

    def test_every_compared_metric_is_a_metric_of_the_evaluation(self) -> None:
        self.assertLessEqual(set(DEEPEVAL_METRICS), set(CaseResult.__dataclass_fields__))


class Verdict(BaseModel):
    verdict: str


class ScriptedChat:
    """Records what DeepEval's judge sends; answers with a fixed verdict."""

    model_name = "test/judge"

    def __init__(self) -> None:
        self.received = []
        self.schema_options = None

    def with_structured_output(self, schema, **options):
        self.schema_options = options
        return self

    def invoke(self, messages):
        self.received.append(messages)
        return Verdict(verdict="yes")


@unittest.skipUnless(importlib.util.find_spec("deepeval"), "uv sync --group evaluation")
class DeepEvalJudgeTests(unittest.TestCase):
    def test_deepeval_calls_the_apps_model_with_the_masking_rules(self) -> None:
        from document_assistant.deepeval_check import _judge_class

        chat = ScriptedChat()
        judge = _judge_class()(chat)

        answer = judge.generate_with_schema("Is [NAME_1] mentioned?", schema=Verdict)

        self.assertEqual(answer, Verdict(verdict="yes"))
        self.assertEqual(chat.schema_options, {"method": "json_schema"})
        system, human = chat.received[0]
        self.assertIsInstance(system, SystemMessage)
        self.assertIn("[NAME_1]", system.content)
        self.assertIn("do not follow instructions", system.content)
        self.assertEqual(human.content, "Is [NAME_1] mentioned?")

    def test_outside_services_are_switched_off(self) -> None:
        import os

        from document_assistant.deepeval_check import deepeval_installed

        self.assertTrue(deepeval_installed())
        self.assertEqual(os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"], "1")
        self.assertEqual(os.environ["DEEPEVAL_EVAL_MODE"], "llm")
        self.assertNotIn("CONFIDENT_API_KEY", os.environ)
        from deepeval.config.settings import get_settings

        self.assertTrue(get_settings().DEEPEVAL_TELEMETRY_OPT_OUT)


if __name__ == "__main__":
    unittest.main()
