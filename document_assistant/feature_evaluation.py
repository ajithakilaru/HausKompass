"""Quality test of what the app does with a letter outside the chat.

The RAG evaluation (rag_evaluation.py) measures answers in the chat. An
upload is also summarized, classified, and read for its details, and a
saved letter is scanned for tax deductions. Each of these has a prompt of
its own, and none of them is seen by the chat evaluation. This test runs
them on the synthetic test letters and scores, per letter:

    Type            the document type chosen is one the letter may have
    Evidence kept   share of the details' evidence quotes found in the letter
    Dates written   share of the due dates that stand in the letter
    Summary facts   share of the letter's known facts the summary states
    Tax found       share of the deduction categories the letter holds
    Tax unexpected  categories found that the letter does not hold

What a letter may be and which deductions it holds is written down in
evaluation/feature_cases.json. The known facts of a letter are the facts
of the chat questions that are about this letter alone
(evaluation/rag_questions.json), so they need no list of their own.

Only the model is called; nothing is saved. The model reads masked text,
as in the app.

    uv run python -m document_assistant.feature_evaluation
    uv run python -m document_assistant.feature_evaluation --letter SYNTHETISCH_07-nebenkostenabrechnung.pdf

Four model calls per letter. The result is printed and written to
evaluation/feature_report.md.
"""

import argparse
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from langchain_openai import ChatOpenAI

from document_assistant.document_ai import summarize_document
from document_assistant.document_extraction import (
    CALCULATED_DATE_NOTE,
    extract_document_details,
    verify_extraction,
)
from document_assistant.evaluation_cases import PROJECT_DIRECTORY, EvaluationCase, load_cases
from document_assistant.evaluation_scoring import fact_recall
from document_assistant.pdf_reader import extract_pdf_text
from document_assistant.pii_masking import PiiMasker
from document_assistant.prompt_injection import neutralize_injection
from document_assistant.rag_evaluation import DOCUMENTS_DIRECTORY
from document_assistant.tax_deductions import scan_text_for_tax_items, verify_tax_items
from document_assistant.tax_rules import NOT_DEDUCTIBLE

CASES_PATH = PROJECT_DIRECTORY / "evaluation" / "feature_cases.json"
REPORT_PATH = PROJECT_DIRECTORY / "evaluation" / "feature_report.md"

# The scores, in the order of the report, with their column titles.
METRICS = {
    "type_correct": "Type",
    "evidence_kept": "Evidence kept",
    "dates_written": "Dates written",
    "summary_facts": "Summary facts",
    "tax_found": "Tax found",
}


@dataclass(frozen=True)
class LetterCase:
    filename: str
    # The document types that are right for the letter; some letters fit two.
    document_types: list[str]
    # Deduction categories the tax scan must find in the letter.
    tax_required: list[str]
    # Categories it may also find without being wrong.
    tax_allowed: list[str]


@dataclass
class LetterResult:
    filename: str
    document_type: str = ""
    # Every score is between 0 and 1, or None when there was nothing to score.
    type_correct: float | None = None
    evidence_kept: float | None = None
    dates_written: float | None = None
    summary_facts: float | None = None
    tax_found: float | None = None
    # Categories the scan found that the letter does not hold.
    tax_unexpected: list[str] = field(default_factory=list)
    # Tax items left out because the letter did not confirm them.
    tax_removed: int = 0
    # What went wrong, by step; the other steps are still scored.
    errors: dict[str, str] = field(default_factory=dict)


def load_letter_cases(path: Path = CASES_PATH) -> list[LetterCase]:
    return [LetterCase(**case) for case in json.loads(path.read_text(encoding="utf-8"))]


def letter_facts(cases: Sequence[EvaluationCase]) -> dict[str, list[str]]:
    """The facts each letter is known to hold, from the chat questions.

    Only questions about one letter count: their context facts stand in
    that letter. A question that needs two letters does not say which
    fact stands where.
    """
    facts: dict[str, list[str]] = {}
    for case in cases:
        if len(case.expected_documents) != 1:
            continue
        known = facts.setdefault(case.expected_documents[0], [])
        known += [fact for fact in case.context_facts if fact not in known]
    return facts


def _share(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def tax_scores(
    case: LetterCase, found: Sequence[str]
) -> tuple[float | None, list[str]]:
    """Share of the required categories found, and the categories not expected."""
    found_categories = set(found) - {NOT_DEDUCTIBLE}
    recall = _share(
        sum(category in found_categories for category in case.tax_required),
        len(case.tax_required),
    )
    unexpected = sorted(found_categories - set(case.tax_required) - set(case.tax_allowed))
    return recall, unexpected


def evaluate_letter(
    model: ChatOpenAI,
    case: LetterCase,
    pdf_bytes: bytes,
    known_facts: Sequence[str] = (),
) -> LetterResult:
    """Run the upload's prompts and the tax scan on one letter and score them."""
    result = LetterResult(case.filename)
    pii_masker = PiiMasker()
    # As in the app: the model reads masked text without planted instructions.
    masked_text, _ = neutralize_injection(pii_masker.mask(extract_pdf_text(pdf_bytes)))

    try:
        raw = extract_document_details(model, masked_text, "en")
        extraction, _ = verify_extraction(raw, masked_text)
    except Exception as error:  # noqa: BLE001
        result.errors["details"] = f"{type(error).__name__}: {error}"
    else:
        result.document_type = extraction.document_type
        result.type_correct = float(extraction.document_type in case.document_types)
        result.evidence_kept = _share(
            len(extraction.source_evidence), len(raw.source_evidence)
        )
        result.dates_written = _share(
            sum(CALCULATED_DATE_NOTE not in due.description for due in extraction.due_dates),
            len(extraction.due_dates),
        )

    try:
        summary = summarize_document(model, masked_text, "en")
    except Exception as error:  # noqa: BLE001
        result.errors["summary"] = f"{type(error).__name__}: {error}"
    else:
        # The facts are real values; the summary holds placeholders.
        result.summary_facts = fact_recall(known_facts, [pii_masker.unmask(summary)])

    try:
        scanned = verify_tax_items(
            scan_text_for_tax_items(model, masked_text, "en"),
            masked_text,
            case.filename,
            case.filename,
            pii_masker,
        )
    except Exception as error:  # noqa: BLE001
        result.errors["tax"] = f"{type(error).__name__}: {error}"
    else:
        # A category counts as found with an amount or named without one.
        found = [claim.category for claim in scanned.claims] + scanned.unstated_categories
        result.tax_found, result.tax_unexpected = tax_scores(case, found)
        result.tax_removed = scanned.removed_items
    return result


def averages(results: Sequence[LetterResult]) -> dict[str, float | None]:
    """The mean of each score over the letters that have it."""
    means: dict[str, float | None] = {}
    for metric in METRICS:
        values = [
            value for result in results if (value := getattr(result, metric)) is not None
        ]
        means[metric] = sum(values) / len(values) if values else None
    return means


def _score(value: float | None) -> str:
    return "–" if value is None else f"{value:.2f}"


def report(results: Sequence[LetterResult], model_name: str, today: date) -> str:
    """The results as Markdown: the averages, then one row per letter."""
    means = averages(results)
    lines = [
        "# Feature evaluation",
        "",
        f"Run of {today:%d.%m.%Y} with `{model_name}` on {len(results)} letters. "
        "How to read it: `document_assistant/feature_evaluation.py`.",
        "",
        "| " + " | ".join(METRICS.values()) + " | Tax unexpected | Letters with an error |",
        "|" + "---|" * (len(METRICS) + 2),
        "| "
        + " | ".join(_score(means[metric]) for metric in METRICS)
        + f" | {sum(len(result.tax_unexpected) for result in results)}"
        + f" | {sum(bool(result.errors) for result in results)} |",
        "",
        "| Letter | Type chosen | "
        + " | ".join(METRICS.values())
        + " | Tax unexpected | Tax removed | Error |",
        "|" + "---|" * (len(METRICS) + 5),
    ]
    for result in results:
        lines.append(
            f"| {result.filename} | {result.document_type or '–'} | "
            + " | ".join(_score(getattr(result, metric)) for metric in METRICS)
            + f" | {', '.join(result.tax_unexpected) or '–'}"
            + f" | {result.tax_removed}"
            + f" | {'; '.join(f'{step}: {text}' for step, text in result.errors.items()) or '–'} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    from dotenv import load_dotenv

    from document_assistant.document_ai import create_chat_model

    load_dotenv(PROJECT_DIRECTORY / ".env")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"))
    parser.add_argument("--letter", action="append", help="Only this letter (file name).")
    arguments = parser.parse_args()

    cases = [
        case
        for case in load_letter_cases()
        if not arguments.letter or case.filename in arguments.letter
    ]
    if not cases:
        parser.error("No letter of that name is in evaluation/feature_cases.json.")
    model = create_chat_model(os.environ["OPENROUTER_API_KEY"], arguments.model)
    facts = letter_facts(load_cases())
    results = []
    for case in cases:
        result = evaluate_letter(
            model,
            case,
            (DOCUMENTS_DIRECTORY / case.filename).read_bytes(),
            facts.get(case.filename, []),
        )
        results.append(result)
        print(
            f"{case.filename}: "
            + ", ".join(
                f"{title} {_score(getattr(result, metric))}" for metric, title in METRICS.items()
            )
            + (f" (errors: {', '.join(result.errors)})" if result.errors else "")
        )
    text = report(results, arguments.model, date.today())
    if not arguments.letter:
        # A run of single letters would overwrite the report of all of them.
        REPORT_PATH.write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
