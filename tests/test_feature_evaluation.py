import unittest
from datetime import date

import pymupdf
from langchain_core.messages import AIMessage

from document_assistant.document_extraction import (
    DOCUMENT_TYPES,
    Amount,
    DueDate,
    build_extraction_model,
)
from document_assistant.evaluation_cases import EvaluationCase
from document_assistant.feature_evaluation import (
    METRICS,
    LetterCase,
    LetterResult,
    averages,
    evaluate_letter,
    letter_facts,
    load_letter_cases,
    report,
    tax_scores,
)
from document_assistant.rag_evaluation import DOCUMENTS_DIRECTORY
from document_assistant.tax_deductions import TaxItem, TaxScanResult
from document_assistant.tax_rules import TAX_RULES

LETTER = (
    "An: Laura Beispiel\nVersicherungsnummer: MS-HR-2026-1042\n"
    "Der neue Jahresbeitrag von 124,80 EUR wird am 05.01.2027 eingezogen.\n"
    "Spende an den Verein: 50,00 EUR"
)


def _pdf(text: str) -> bytes:
    document = pymupdf.open()
    document.new_page().insert_textbox(pymupdf.Rect(50, 50, 550, 800), text)
    return document.tobytes()


def _tax_item(category: str, amount: str, quote: str) -> TaxItem:
    return TaxItem(
        category=category,
        description="A cost",
        amount_text=amount,
        labour_cost_text=None,
        payments_per_year=1,
        payment_date=None,
        period_year=None,
        page=1,
        quote=quote,
    )


class FakeModel:
    """Stands in for the chat model in every step, and records what it read."""

    def __init__(self, summary: str = "", fail: str = "") -> None:
        self.summary = summary
        self.fail = fail
        self.received: list[str] = []

    def with_structured_output(self, schema, **_kwargs):
        return _Structured(self, schema)

    def invoke(self, messages) -> AIMessage:
        self.received.append(str(messages[-1].content))
        if self.fail == "summary":
            raise TimeoutError("the model did not answer")
        return AIMessage(content=self.summary)


class _Structured:
    def __init__(self, model: FakeModel, schema) -> None:
        self.model = model
        self.schema = schema

    def invoke(self, messages):
        self.model.received.append(str(messages[-1].content))
        if self.schema is TaxScanResult:
            if self.model.fail == "tax":
                raise TimeoutError("the model did not answer")
            return TaxScanResult(
                items=[
                    _tax_item("other_insurance", "124,80 EUR", "Jahresbeitrag von 124,80 EUR"),
                    _tax_item("donations", "50,00 EUR", "Spende an den Verein: 50,00 EUR"),
                    # Not in the letter: the check removes it.
                    _tax_item("childcare", "300,00 EUR", "Kita-Beitrag 300,00 EUR"),
                    _tax_item("not_deductible", "124,80 EUR", "Jahresbeitrag von 124,80 EUR"),
                ],
                unstated_categories=[],
            )
        if self.schema.__name__ == "_Classification":
            return self.schema(document_type="insurance")
        evidence = self.schema.model_fields["source_evidence"].annotation.__args__[0]
        return self.schema(
            document_type="insurance",
            reference_number="MS-HR-2026-1042",
            recipient_name="[NAME_1]",
            recipient_address=None,
            tax_id=None,
            personal_id_number=None,
            insurance_type="Household contents insurance",
            premium=Amount(amount="124,80 EUR", billing_period="yearly", page=1),
            coverage_amount=None,
            deductible=None,
            requested_documents=[],
            due_dates=[
                DueDate(date="2027-01-05", description="Premium collected", page=1),
                # Not written in the letter: the check marks it as calculated.
                DueDate(date="2027-03-31", description="Cancel by", page=1),
            ],
            summary="Premium notice.",
            required_action="No action required",
            source_evidence=[
                evidence(supports="premium", quote="Jahresbeitrag von 124,80 EUR", page=1),
                evidence(supports="premium", quote="This is not in the letter", page=1),
            ],
        )


CASE = LetterCase("letter.pdf", ["insurance"], ["other_insurance", "church_tax"], [])


class EvaluateLetterTests(unittest.TestCase):
    def test_every_step_is_scored_against_the_letter(self) -> None:
        model = FakeModel("[NAME_1] pays 124,80 EUR on 05.01.2027.")

        result = evaluate_letter(
            model, CASE, _pdf(LETTER), ["124,80 EUR", "05.01.2027", "999,00 EUR", "Laura Beispiel"]
        )

        self.assertEqual(result.errors, {})
        self.assertEqual(result.document_type, "insurance")
        self.assertEqual(result.type_correct, 1.0)
        # One of the two quotes, and one of the two dates, stand in the letter.
        self.assertEqual(result.evidence_kept, 0.5)
        self.assertEqual(result.dates_written, 0.5)
        # The name is found although the summary holds its placeholder.
        self.assertEqual(result.summary_facts, 0.75)
        # One of the two categories the letter holds was found.
        self.assertEqual(result.tax_found, 0.5)
        self.assertEqual(result.tax_unexpected, ["donations"])
        self.assertEqual(result.tax_removed, 1)

    def test_the_model_reads_only_masked_text(self) -> None:
        model = FakeModel("A summary.")

        evaluate_letter(model, CASE, _pdf(LETTER))

        self.assertEqual(len(model.received), 4)
        for text in model.received:
            self.assertNotIn("Laura", text)
            self.assertNotIn("Beispiel", text)

    def test_a_step_that_fails_is_noted_and_the_others_are_scored(self) -> None:
        result = evaluate_letter(FakeModel("x", fail="summary"), CASE, _pdf(LETTER), ["124,80 EUR"])

        self.assertEqual(list(result.errors), ["summary"])
        self.assertIn("TimeoutError", result.errors["summary"])
        self.assertIsNone(result.summary_facts)
        self.assertEqual(result.type_correct, 1.0)
        self.assertEqual(result.tax_found, 0.5)

    def test_a_wrong_type_scores_zero(self) -> None:
        case = LetterCase("letter.pdf", ["rental", "other"], [], [])

        result = evaluate_letter(FakeModel("x"), case, _pdf(LETTER))

        self.assertEqual(result.type_correct, 0.0)
        # A letter that holds no deduction has no share to find.
        self.assertIsNone(result.tax_found)
        self.assertEqual(result.tax_unexpected, ["donations", "other_insurance"])


class ScoringTests(unittest.TestCase):
    def test_allowed_categories_are_neither_required_nor_unexpected(self) -> None:
        case = LetterCase("a.pdf", ["other"], ["childcare"], ["work_telecom"])

        self.assertEqual(tax_scores(case, ["childcare", "work_telecom"]), (1.0, []))
        self.assertEqual(tax_scores(case, ["donations", "not_deductible"]), (0.0, ["donations"]))

    def test_a_letter_gets_the_facts_of_the_questions_about_it_alone(self) -> None:
        def case(case_id: str, documents: list[str], facts: list[str]) -> EvaluationCase:
            return EvaluationCase(case_id, "q", "en", documents, facts, [], "")

        facts = letter_facts(
            [
                case("one", ["a.pdf"], ["76,00 EUR", "03.02.2026"]),
                case("again", ["a.pdf"], ["76,00 EUR", "KD-1"]),
                case("two letters", ["a.pdf", "b.pdf"], ["240,00 EUR"]),
                case("no letter", [], ["nothing"]),
            ]
        )

        self.assertEqual(facts, {"a.pdf": ["76,00 EUR", "03.02.2026", "KD-1"]})

    def test_averages_leave_out_what_was_not_scored(self) -> None:
        results = [
            LetterResult("a.pdf", type_correct=1.0, tax_found=1.0),
            LetterResult("b.pdf", type_correct=0.0),
        ]

        means = averages(results)

        self.assertEqual(means["type_correct"], 0.5)
        self.assertEqual(means["tax_found"], 1.0)
        self.assertIsNone(means["summary_facts"])
        self.assertEqual(list(means), list(METRICS))

    def test_the_report_shows_the_averages_and_every_letter(self) -> None:
        results = [
            LetterResult("a.pdf", "insurance", 1.0, 0.5, None, 0.75, 1.0, ["donations"], 2),
            LetterResult("b.pdf", errors={"tax": "TimeoutError: slow"}),
        ]

        text = report(results, "test/model", date(2026, 11, 30))

        self.assertIn("Run of 30.11.2026 with `test/model` on 2 letters", text)
        self.assertIn("| 1.00 | 0.50 | – | 0.75 | 1.00 | 1 | 1 |", text)
        self.assertIn("| a.pdf | insurance | 1.00 | 0.50 | – | 0.75 | 1.00 | donations | 2 | – |", text)
        self.assertIn("| b.pdf | – | – | – | – | – | – | – | 0 | tax: TimeoutError: slow |", text)


class LetterCaseTests(unittest.TestCase):
    def test_the_cases_name_real_letters_types_and_categories(self) -> None:
        cases = load_letter_cases()

        self.assertEqual(
            sorted(case.filename for case in cases),
            sorted(path.name for path in DOCUMENTS_DIRECTORY.glob("SYNTHETISCH_*.pdf")),
        )
        for case in cases:
            with self.subTest(case.filename):
                self.assertTrue(case.document_types)
                self.assertLessEqual(set(case.document_types), set(DOCUMENT_TYPES))
                self.assertLessEqual(set(case.tax_required) | set(case.tax_allowed), set(TAX_RULES))
                self.assertFalse(set(case.tax_required) & set(case.tax_allowed))
        # The set must test both: letters with a deduction and letters without.
        self.assertTrue(any(case.tax_required for case in cases))
        self.assertTrue(any(not case.tax_required and not case.tax_allowed for case in cases))

    def test_the_extraction_schema_of_the_stand_in_is_the_apps(self) -> None:
        # The stand-in model above fills the insurance schema by hand.
        self.assertIn("premium", build_extraction_model("insurance").model_fields)


if __name__ == "__main__":
    unittest.main()
