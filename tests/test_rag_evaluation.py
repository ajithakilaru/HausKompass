import json
import re
import tempfile
import unittest
from datetime import date
from pathlib import Path

import database_key  # noqa: F401  (a key for the temporary test databases)
from langchain_core.messages import AIMessage
from speed import slow
from test_document_search import VOCABULARY, RecordingEmbeddings

from document_assistant.chat_tools import TOOL_LABELS
from document_assistant.evaluation_cases import (
    METRICS,
    CaseResult,
    EvaluationCase,
    EvaluationRun,
    load_cases,
)
from document_assistant.evaluation_judge import JudgeScores, default_judge_model, model_family
from document_assistant.evaluation_scoring import (
    fact_found,
    fact_recall,
    number_values,
    retrieval_scores,
    tool_recall,
)
from document_assistant.evaluation_store import list_evaluation_runs, save_evaluation_run
from document_assistant.languages import LANGUAGES
from document_assistant.pdf_reader import extract_pdf_text
from document_assistant.rag_evaluation import (
    DOCUMENTS_DIRECTORY,
    QUALITY_FLOORS_PATH,
    below_floors,
    build_evaluation_library,
    evaluate_case,
)
from document_assistant.tool_registry import installed_plugins


class FactMatchingTests(unittest.TestCase):
    def test_dates_match_in_any_format_and_language(self) -> None:
        for text in [
            "until 29.11.2026",
            "until November 29, 2026",
            "hasta el 29 de noviembre de 2026",
            "до 29 ноября 2026 г.",
            "حتى ٢٩ نوفمبر ٢٠٢٦",
            "result_date: 2026-11-29",
        ]:
            with self.subTest(text):
                self.assertTrue(fact_found("29.11.2026", text))
        self.assertFalse(fact_found("29.11.2026", "until 30.11.2026"))

    def test_amounts_match_with_decimal_comma_or_point(self) -> None:
        self.assertTrue(fact_found("184,60", "a back payment of 184.60 EUR"))
        self.assertTrue(fact_found("184,60", "Nachzahlung 184,60 EUR"))
        self.assertTrue(fact_found("2.510,00 EUR", "costs of 2,510.00 EUR"))
        self.assertFalse(fact_found("184,60", "184 EUR"))
        self.assertIn(2510.0, number_values("2.510 EUR"))

    def test_other_facts_match_as_text(self) -> None:
        self.assertTrue(fact_found("keine Zahlungsforderung", "enthält KEINE  Zahlungsforderung."))

    def test_the_default_judge_is_from_another_provider_than_the_chat_model(self) -> None:
        for chat_model in [
            "openai/gpt-4o-mini",
            "anthropic/claude-sonnet-5.5",
            "google/gemini-2.5-flash",
        ]:
            with self.subTest(chat_model):
                judge = default_judge_model(chat_model)
                self.assertNotEqual(model_family(judge), model_family(chat_model))
        self.assertEqual(default_judge_model("openai/gpt-4o-mini"), "anthropic/claude-haiku-5.5")

    def test_tool_recall(self) -> None:
        expected = ["review_my_insurance", "look_up_household_rules"]
        self.assertEqual(tool_recall(expected, ["review_my_insurance", "calculate_date"]), 0.5)
        self.assertEqual(tool_recall(expected, []), 0.0)
        # Questions that need no particular tool are not scored.
        self.assertIsNone(tool_recall([], ["calculate_date"]))

    def test_fact_recall(self) -> None:
        self.assertEqual(fact_recall(["184,60", "15.11.2026"], ["184.60 EUR"]), 0.5)
        self.assertIsNone(fact_recall([], ["text"]))


class RetrievalScoreTests(unittest.TestCase):
    CASE = EvaluationCase("c", "q", "en", ["b.pdf"], [], [], "r")

    def test_rank_and_average_precision(self) -> None:
        results = [
            {"document": "a.pdf", "passages": ["x", "y"]},
            {"document": "b.pdf", "passages": ["z", "w"]},
        ]

        scores = retrieval_scores(self.CASE, results)

        self.assertEqual(scores["hit_rate"], 1.0)
        self.assertEqual(scores["mrr"], 0.5)
        # Relevant passages at positions 3 and 4: (1/3 + 2/4) / 2.
        self.assertAlmostEqual(scores["context_precision"], (1 / 3 + 2 / 4) / 2)

    def test_missed_documents_and_unanswerable_questions(self) -> None:
        missed = retrieval_scores(self.CASE, [{"document": "a.pdf", "passages": ["x"]}])
        self.assertEqual((missed["hit_rate"], missed["mrr"]), (0.0, 0.0))
        unanswerable = EvaluationCase("c", "q", "en", [], [], [], "r")
        self.assertIsNone(retrieval_scores(unanswerable, [])["hit_rate"])


class QuestionSetTests(unittest.TestCase):
    def test_labels_match_the_synthetic_documents(self) -> None:
        cases = load_cases()
        texts = {path.name: extract_pdf_text(path.read_bytes()) for path in DOCUMENTS_DIRECTORY.glob("*.pdf")}
        languages = [case.language for case in cases]
        self.assertGreaterEqual(len(set(languages)), 8)
        # Every language of the app is tested with at least two questions.
        self.assertGreaterEqual(min(languages.count(code) for code in LANGUAGES), 2)
        # The built-in tools and the tools of the plugins that ship with the app.
        plugins, _ = installed_plugins()
        known_tools = set(TOOL_LABELS) | {name for _, _, names in plugins for name in names}
        for case in cases:
            self.assertLessEqual(set(case.expected_tools), known_tools, case.case_id)
        self.assertGreaterEqual(sum(bool(case.expected_tools) for case in cases), 3)
        self.assertEqual(len({case.case_id for case in cases}), len(cases))
        for case in cases:
            with self.subTest(case.case_id):
                for document in case.expected_documents:
                    self.assertIn(document, texts)
                expected_text = "\n".join(texts[name] for name in case.expected_documents)
                for fact in case.context_facts:
                    self.assertTrue(fact_found(fact, expected_text), fact)

    def test_letters_named_in_the_readme_and_the_guide_exist(self) -> None:
        project = DOCUMENTS_DIRECTORY.parent
        # The guide is what "Ask the guide" answers from, so a name in it
        # that no longer exists would be passed on to the user.
        existing = {
            path.name for folder in (DOCUMENTS_DIRECTORY, project / "Sample forms") for path in folder.glob("*.pdf")
        }
        for document in ("README.md", "app_guide/guide.md", *sorted(
            str(path.relative_to(project)) for path in (project / "docs").glob("*.md")
        )):
            text = (project / document).read_text(encoding="utf-8")
            named = set(re.findall(r"[\w.\-]+\.pdf", text))
            with self.subTest(document):
                if document in ("README.md", "app_guide/guide.md"):
                    self.assertTrue(named)
                self.assertLessEqual(named, existing)


class ScriptedModel:
    model_name = "test/chat"

    def __init__(self, reply: str) -> None:
        self.reply = reply

    def bind_tools(self, tools, **kwargs):
        return self

    def invoke(self, messages) -> AIMessage:
        return AIMessage(content=self.reply)


class RecordingJudge:
    model_name = "test/judge"

    def __init__(self) -> None:
        self.received: list = []

    def with_structured_output(self, schema, **kwargs):
        return self

    def invoke(self, messages) -> JudgeScores:
        self.received.append(messages)
        return JudgeScores(faithfulness=1.4, answer_relevancy=0.9, answer_correctness=-0.2, reasoning="ok")


@slow
class EvaluateCaseTests(unittest.TestCase):
    def test_case_is_scored_and_the_judge_sees_only_masked_text(self) -> None:
        case = EvaluationCase(
            "electricity",
            "Was muss Max Weber für die Stromabrechnung nachzahlen, und bis wann?",
            "de",
            ["SYNTHETISCH_10-stromabrechnung.pdf"],
            # In the overview at the top of the bill, the passage the search finds.
            ["Nachzahlung"],
            ["76,00", "3. Februar 2026"],
            "Max Weber zahlt 76,00 € bis 3. Februar 2026 nach.",
        )
        judge = RecordingJudge()
        with tempfile.TemporaryDirectory() as directory:
            library_path = Path(directory) / "evaluation.db"
            filenames = build_evaluation_library(library_path)

            result = evaluate_case(
                ScriptedModel("Sie zahlen 76,00 € nach (Page 1)."),
                judge,
                RecordingEmbeddings([*VOCABULARY, "stromabrechnung"]),
                "test-embeddings",
                case,
                library_path,
                grade=False,
            )

        self.assertEqual(len(filenames), 19)
        self.assertEqual(result.error, "")
        self.assertEqual(result.retrieved_documents[0], "SYNTHETISCH_10-stromabrechnung.pdf")
        self.assertEqual((result.hit_rate, result.mrr), (1.0, 1.0))
        self.assertEqual(result.context_recall, 1.0)
        self.assertEqual(result.answer_fact_recall, 0.5)
        # Judge scores are clamped to 0..1.
        self.assertEqual((result.faithfulness, result.answer_correctness), (1.0, 0.0))
        judged = str(judge.received)
        self.assertNotIn("Weber", judged)
        self.assertNotIn("Ahornweg", judged)
        self.assertIn("[NAME_", judged)


class StorageTests(unittest.TestCase):
    def test_runs_round_trip_and_average(self) -> None:
        results = [
            CaseResult("a", "q", "en", hit_rate=1.0, faithfulness=0.5),
            CaseResult("b", "q", "tr", hit_rate=0.0, faithfulness=None),
        ]
        run = EvaluationRun("r1", "2026-10-29T10:00:00+00:00", "m", "j", "e", results)
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "documents.db"
            save_evaluation_run(run, database_path)
            [loaded] = list_evaluation_runs(database_path)

        self.assertEqual(loaded, run)
        averages = loaded.averages()
        self.assertEqual(list(averages), list(METRICS))
        self.assertEqual(averages["hit_rate"], 0.5)
        self.assertEqual(averages["faithfulness"], 0.5)
        self.assertIsNone(averages["answer_correctness"])


@slow
class LibraryDetailsTests(unittest.TestCase):
    def test_the_test_letters_are_saved_with_their_details(self) -> None:
        from document_assistant.document_store import list_saved_extractions
        from document_assistant.due_dates import collect_due_dates
        from document_assistant.rag_evaluation import LIBRARY_DETAILS_PATH

        details = json.loads(LIBRARY_DETAILS_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            library_path = Path(directory) / "evaluation.db"
            filenames = build_evaluation_library(library_path)
            saved = list_saved_extractions(library_path)
            due = [
                item
                for item in collect_due_dates(None, date(2026, 10, 29), library_path)
                if item["date"] == date(2027, 1, 31)
            ]

        # Every letter has its details, as a letter a user saved has.
        self.assertEqual(sorted(details), sorted(filenames))
        self.assertEqual(len(saved), len(filenames))
        # So the due-date tool sees both deadlines of 31 January 2027: the reply
        # to the rent increase and the cancellation of the internet contract.
        documents = {item["document"] for item in due}
        for letter in (
            "SYNTHETISCH_08-mieterhoehung.pdf",
            "SYNTHETISCH_12-internetvertrag.pdf",
        ):
            self.assertIn(letter, documents)

    def test_a_letter_removed_from_the_folder_leaves_the_library(self) -> None:
        import shutil

        from document_assistant.document_store import list_documents

        with tempfile.TemporaryDirectory() as directory:
            folder, library_path = Path(directory) / "letters", Path(directory) / "e.db"
            folder.mkdir()
            for name in ("SYNTHETISCH_06-mietvertrag.pdf", "SYNTHETISCH_10-stromabrechnung.pdf"):
                shutil.copy(DOCUMENTS_DIRECTORY / name, folder / name)
            build_evaluation_library(library_path, folder)
            (folder / "SYNTHETISCH_06-mietvertrag.pdf").unlink()

            build_evaluation_library(library_path, folder)

            self.assertEqual(
                [document.filename for document in list_documents(library_path)],
                ["SYNTHETISCH_10-stromabrechnung.pdf"],
            )

    def test_a_library_built_before_the_details_gets_them(self) -> None:
        from document_assistant.document_store import list_saved_extractions

        with tempfile.TemporaryDirectory() as directory:
            library_path = Path(directory) / "evaluation.db"
            build_evaluation_library(library_path, details_path=Path(directory) / "none.json")
            self.assertEqual(list_saved_extractions(library_path), [])

            build_evaluation_library(library_path)

            self.assertEqual(len(list_saved_extractions(library_path)), 19)


class QualityFloorTests(unittest.TestCase):
    def test_a_run_fails_only_on_a_metric_below_its_floor_or_without_a_score(self) -> None:
        floors = {"faithfulness": 0.8, "answer_correctness": 0.8, "context_recall": 0.9}
        averages = {"faithfulness": 0.8, "answer_correctness": 0.79, "context_recall": None}

        self.assertEqual(
            below_floors(averages, floors),
            [
                "Answer correctness: 0.79 is below the floor of 0.80",
                "Context recall: – is below the floor of 0.90",
            ],
        )
        self.assertEqual(below_floors({"faithfulness": 0.95}, {"faithfulness": 0.8}), [])

    def test_the_floors_in_ci_are_scores_of_metrics_the_evaluation_has(self) -> None:
        floors = json.loads(QUALITY_FLOORS_PATH.read_text(encoding="utf-8"))["floors"]

        self.assertTrue(floors)
        self.assertLessEqual(set(floors), set(METRICS))
        self.assertTrue(all(0 < floor <= 1 for floor in floors.values()))


class StabilityTests(unittest.TestCase):
    def _run(self, run_id: str, **correctness: float) -> EvaluationRun:
        return EvaluationRun(
            run_id,
            "2026-11-23T10:00:00+00:00",
            "openai/gpt-4o-mini",
            "judge",
            "embeddings",
            [
                CaseResult(case_id, "q", "en", answer_correctness=value, faithfulness=value)
                for case_id, value in correctness.items()
            ],
        )

    def test_questions_that_change_between_runs_are_named(self) -> None:
        from document_assistant.evaluation_stability import case_stability, stability_report

        runs = [
            self._run("1", steady=0.9, flaky=0.1, wrong=0.2),
            self._run("2", steady=0.95, flaky=0.9, wrong=0.0),
            self._run("3", steady=1.0, flaky=0.95, wrong=0.3),
        ]

        stability = {case.case_id: case for case in case_stability(runs)}

        self.assertEqual((stability["steady"].right, stability["steady"].runs), (3, 3))
        self.assertFalse(stability["steady"].unstable)
        self.assertTrue(stability["flaky"].unstable)
        self.assertEqual((stability["flaky"].lowest, stability["flaky"].highest), (0.1, 0.95))
        self.assertEqual(stability["wrong"].right, 0)
        report = stability_report(runs)
        self.assertIn("Across 3 runs", report)
        self.assertIn("Right in every run: 1 of 3 questions; unstable: 1; wrong in every run: 1.", report)
        self.assertIn("flaky: right in 2 of 3, correctness 0.10-0.95", report)

    def test_only_runs_of_the_same_model_on_the_same_questions_are_compared(self) -> None:
        from document_assistant.evaluation_ui import comparable_runs

        latest = self._run("latest", a=0.9, b=0.8)
        same = self._run("same", a=0.7, b=0.6)
        fewer_questions = self._run("fewer", a=0.9)
        other_model = self._run("other", a=0.9, b=0.8)
        other_model.chat_model = "anthropic/claude-haiku-5.5"
        runs = [latest, other_model, fewer_questions, same]

        self.assertEqual([run.run_id for run in comparable_runs(latest, runs)], ["latest", "same"])
        # An older run is compared with the runs before it, not after.
        self.assertEqual([run.run_id for run in comparable_runs(same, runs)], ["same"])


if __name__ == "__main__":
    unittest.main()
