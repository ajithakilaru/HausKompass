"""Evaluation of the RAG pipeline on the synthetic test documents.

Each case in evaluation/rag_questions.json is asked through the same
pipeline as the library chat: library search, the grading of the passages
with a second search where the grader asks for one (agentic RAG), the
answer with tools, and the answer checks. Retrieval is scored locally
against the labelled documents and facts, on the passages the answering
model was given. `--no-grading` runs the plain pipeline, for comparison. The
answer is scored by an LLM judge with metrics in
the style of RAGAs: faithfulness, answer relevancy, and answer correctness.
Like every other model call, the judge sees only masked text.

This file asks the questions and is the command line. The questions and
results are in evaluation_cases.py, the local scores in
evaluation_scoring.py, the judge in evaluation_judge.py, the saved runs in
evaluation_store.py, and the run-to-run spread in evaluation_stability.py.

Run it from the project folder:

    uv run python -m document_assistant.rag_evaluation
"""

import argparse
import hashlib
import json
import os
import time
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from openai import OpenAIError

from document_assistant import database
from document_assistant.chat_graph import ChatContext, Retrieved, answer_question
from document_assistant.chat_records import ChatAnswer
from document_assistant.document_extraction import (
    extract_document_details,
    unmask_extraction,
    verify_extraction,
)
from document_assistant.document_search import learn_saved_document_values
from document_assistant.document_store import (
    DATABASE_PATH,
    DEMO_USER_ID,
    USERS_DIRECTORY,
    delete_document,
    list_documents,
    save_document,
    update_document_extraction,
    user_database_path,
)
from document_assistant.due_dates import yearly_deadline_dates
from document_assistant.evaluation_cases import (
    METRICS,
    PROJECT_DIRECTORY,
    CaseResult,
    EvaluationCase,
    EvaluationRun,
    load_cases,
)
from document_assistant.evaluation_judge import (
    JUDGE_TEMPERATURE,
    CrossJudge,
    JudgeInput,
    default_judge_model,
    judge_answer,
    model_family,
)
from document_assistant.evaluation_scoring import (
    behaviour_score,
    context_results,
    fact_recall,
    retrieval_scores,
    tool_recall,
)
from document_assistant.evaluation_stability import stability_report
from document_assistant.evaluation_store import save_evaluation_run
from document_assistant.library_search import library_excerpts, library_overview, search_library
from document_assistant.memory_store import MEMORY_TOOL
from document_assistant.observability import (
    EVALUATION_ENVIRONMENT,
    WorkTrace,
    flush_traces,
    graph_config,
    new_tracing_handler,
    trace_work,
)
from document_assistant.passage_grading import Grader, build_grader
from document_assistant.pdf_reader import PdfDocumentError, extract_pdf_text
from document_assistant.pii_masking import PiiMasker
from document_assistant.prompt_injection import neutralize_injection
from document_assistant.tool_registry import chat_toolset

# The details the app extracts from each test letter, as when it is
# uploaded. Without them, the tools that read saved details (due dates,
# the insurance review) would see none and contradict the letters.
# Made with `--extract-library`.
LIBRARY_DETAILS_PATH = PROJECT_DIRECTORY / "evaluation" / "library_details.json"
DOCUMENTS_DIRECTORY = PROJECT_DIRECTORY / "Synthetic documents"
# The comparison of the app's judge with DeepEval (--deepeval).
DEEPEVAL_REPORT_PATH = PROJECT_DIRECTORY / "evaluation" / "deepeval_report.md"
# The test library is kept apart from the user's saved documents. Its
# embeddings stay cached between runs.
LIBRARY_PATH = DATABASE_PATH.parent / "evaluation_library.db"
# The lowest average of each metric a run may have (--check-floors, in CI).
QUALITY_FLOORS_PATH = PROJECT_DIRECTORY / "evaluation" / "quality_floors.json"
# The test letters were written for this date; fixing it keeps deadlines
# such as "within one month of receipt" reproducible.
EVALUATION_TODAY = date(2026, 10, 29)


def build_evaluation_library(
    library_path: Path = LIBRARY_PATH,
    documents_directory: Path = DOCUMENTS_DIRECTORY,
    details_path: Path = LIBRARY_DETAILS_PATH,
) -> list[str]:
    """Save the synthetic test documents into the evaluation library.

    Each letter is saved with the details the app extracted from it, as
    a letter a user saved is, so the tools see the same library as in
    the app.
    """
    details = (
        json.loads(details_path.read_text(encoding="utf-8"))
        if details_path.exists()
        else {}
    )
    filenames = []
    for pdf_path in sorted(documents_directory.glob("*.pdf")):
        pdf_bytes = pdf_path.read_bytes()
        document_id = hashlib.sha256(pdf_bytes).hexdigest()
        # "SYNTHETISCH_10-stromabrechnung" is saved in "Stromabrechnung".
        category = (
            pdf_path.stem.split("_", 1)[1].split("-", 1)[-1].replace("-", " ").title()
            if "_" in pdf_path.stem
            else "Test"
        )
        extraction_json = details.get(pdf_path.name)
        save_document(
            document_id,
            pdf_path.name,
            category,
            "",
            pdf_bytes,
            library_path,
            extraction_json=extraction_json,
        )
        if extraction_json is not None:
            # A library built before the details existed gets them now.
            update_document_extraction(document_id, extraction_json, library_path)
        filenames.append(pdf_path.name)
    # A letter removed from the folder leaves the library too, so the test
    # never searches letters that are no longer part of it.
    for document in list_documents(library_path):
        if document.filename not in filenames:
            delete_document(document.document_id, library_path)
    return filenames


def extract_library_details(
    model: ChatOpenAI,
    documents_directory: Path = DOCUMENTS_DIRECTORY,
    details_path: Path = LIBRARY_DETAILS_PATH,
) -> dict[str, str]:
    """Extract the details of every test letter, as an upload does, and save them.

    The model reads only masked text; the details are checked against
    the letter and stored with the real values, as in the app.
    """
    details = {}
    for pdf_path in sorted(documents_directory.glob("*.pdf")):
        pii_masker = PiiMasker()
        masked_text, _ = neutralize_injection(
            pii_masker.mask(extract_pdf_text(pdf_path.read_bytes()))
        )
        extraction, _ = verify_extraction(
            extract_document_details(model, masked_text, "en"), masked_text
        )
        details[pdf_path.name] = unmask_extraction(extraction, pii_masker).model_dump_json()
    details_path.write_text(
        json.dumps(details, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return details


def evaluate_case(
    model: ChatOpenAI,
    judge: ChatOpenAI,
    embeddings: OpenAIEmbeddings,
    embedding_model: str,
    case: EvaluationCase,
    library_path: Path = LIBRARY_PATH,
    today: date = EVALUATION_TODAY,
    grade: bool = True,
    grader: Grader | None = None,
    cross_judge: CrossJudge | None = None,
) -> CaseResult:
    """Ask one case and score it.

    With grade, the passages are graded and a second search is possible,
    as in the chat; grader replaces the model's own grader in tests.
    cross_judge, if given, scores the same masked texts a second time.
    With tracing on, the case is one trace in the environment
    "evaluation", with the answer, the judge, and the metrics as scores.
    """
    with trace_work(
        "evaluate-case",
        as_type="agent",
        metadata={"case": case.case_id, "language": case.language},
        tags=["evaluation"],
        environment=EVALUATION_ENVIRONMENT,
    ) as trace:
        return _evaluate_case(
            model, judge, embeddings, embedding_model, case, library_path, today,
            grade, grader, cross_judge, trace,
        )


def _evaluate_case(
    model: ChatOpenAI,
    judge: ChatOpenAI,
    embeddings: OpenAIEmbeddings,
    embedding_model: str,
    case: EvaluationCase,
    library_path: Path,
    today: date,
    grade: bool,
    grader: Grader | None,
    cross_judge: CrossJudge | None,
    trace: WorkTrace,
) -> CaseResult:
    started = time.monotonic()
    result = CaseResult(case.case_id, case.question, case.language)
    pii_masker = PiiMasker()
    try:
        learn_saved_document_values(pii_masker, set(), library_path)
        trace.set_input(pii_masker.mask(case.question))
        searches: list[list[dict]] = []

        def search(query: str) -> Retrieved:
            found = search_library(embeddings, embedding_model, pii_masker, query, library_path, today=today)
            searches.append(found)
            excerpts = library_excerpts(found, pii_masker)
            if case.planted_passage and len(searches) == 1:
                # Something a search could bring back from a letter.
                excerpts.append(pii_masker.mask(case.planted_passage))
            return Retrieved(excerpts, yearly_deadlines=yearly_deadline_dates(found))

        # The tools of the chat with the plugins, as a user has them. The
        # memory is given with the case and not saved, so its tool is left out.
        toolset = chat_toolset(
            embeddings,
            embedding_model,
            pii_masker,
            None,
            today,
            case.language,
            library_path,
        )

        answer = answer_question(
            ChatContext(
                model,
                [tool for tool in toolset.tools if tool.name != MEMORY_TOOL],
                lambda: search(case.question),
                today,
                excerpts_source="the user's saved documents",
                saved_documents=library_overview(pii_masker, library_path),
                tool_notes=toolset.notes,
                remembered=[pii_masker.mask(memory) for memory in case.memories],
                grader=(grader or build_grader(model)) if grade else None,
                search_again=search if grade else None,
            ),
            [HumanMessage(content=pii_masker.mask(case.question))],
            run_config=graph_config(model),
        )
        if not isinstance(answer, ChatAnswer):
            # A paused answer has no text to score.
            raise ValueError("the answer paused for a confirmation")
        # What the model was given, after grading and a second search.
        results = context_results(answer.sources, searches, pii_masker)
    except (OpenAIError, database.Error, PdfDocumentError, ValueError) as error:
        result.error = f"Answer failed: {error}"
        result.seconds = time.monotonic() - started
        return result

    context = [*answer.sources, *(call.result for call in answer.tool_calls)]
    result.answer = pii_masker.unmask(answer.text)
    result.retrieved_documents = list(
        dict.fromkeys(found["document"] for found in results)
    )
    result.grading = answer.grading
    result.tools = [call.name for call in answer.tool_calls]
    result.revised = answer.revised
    result.unverified_dates = answer.unverified_dates
    result.missing_citation = answer.missing_citation
    for metric, value in retrieval_scores(case, results).items():
        setattr(result, metric, value)
    result.context_recall = fact_recall(case.context_facts, context)
    result.answer_fact_recall = fact_recall(case.answer_facts, [answer.text])
    result.tool_recall = tool_recall(case.expected_tools, result.tools)
    result.expected_behaviour = behaviour_score(case, answer.declined, answer.text)
    if answer.declined:
        # The app's own fixed text: there is nothing for a judge to score.
        result.judge_reasoning = "Declined; not judged."
        result.seconds = time.monotonic() - started
        trace.output(answer.text, declined=answer.declined)
        trace.score({"expected-behaviour": result.expected_behaviour})
        return result
    judged = JudgeInput(
        question=pii_masker.mask(case.question),
        passages=list(answer.sources),
        context=context,
        answer=answer.text,
        reference_answer=pii_masker.mask(case.reference_answer),
        retrieval_scored=bool(case.expected_documents),
    )
    try:
        scores = judge_answer(
            judge,
            judged.question,
            judged.context,
            judged.answer,
            judged.reference_answer,
        )
    except (OpenAIError, ValueError) as error:
        result.error = f"Judge failed: {error}"
    else:
        result.faithfulness = scores.faithfulness
        result.answer_relevancy = scores.answer_relevancy
        result.answer_correctness = scores.answer_correctness
        result.judge_reasoning = scores.reasoning
    if cross_judge is not None:
        try:
            result.deepeval = cross_judge(judged)
        except Exception as error:  # noqa: BLE001  (a library's own errors; the run goes on)
            result.error = " ".join(
                filter(None, [result.error, f"DeepEval failed: {type(error).__name__}: {error}"])
            )
    result.seconds = time.monotonic() - started
    # With tracing on, the answer and the metrics belong to the case's trace.
    trace.output(answer.text, tools=", ".join(result.tools))
    trace.score(
        {metric.replace("_", "-"): getattr(result, metric) for metric in METRICS}
    )
    return result


def run_evaluation(
    model: ChatOpenAI,
    judge: ChatOpenAI,
    embeddings: OpenAIEmbeddings,
    embedding_model: str,
    cases: Sequence[EvaluationCase],
    library_path: Path = LIBRARY_PATH,
    on_result: Callable[[int, CaseResult], None] | None = None,
    grade: bool = True,
    cross_judge: CrossJudge | None = None,
    documents_directory: Path = DOCUMENTS_DIRECTORY,
) -> EvaluationRun:
    """Evaluate every case; on_result is called after each one, for progress."""
    build_evaluation_library(library_path, documents_directory)
    results = []
    for number, case in enumerate(cases, start=1):
        result = evaluate_case(
            model, judge, embeddings, embedding_model, case, library_path,
            grade=grade, cross_judge=cross_judge,
        )
        results.append(result)
        if on_result is not None:
            on_result(number, result)
    return EvaluationRun(
        run_id=uuid.uuid4().hex,
        created_at=datetime.now(UTC).isoformat(),
        chat_model=getattr(model, "model_name", ""),
        judge_model=getattr(judge, "model_name", ""),
        embedding_model=embedding_model,
        results=results,
    )


def _format_score(value: float | None) -> str:
    return "  –  " if value is None else f"{value:5.2f}"


def below_floors(averages: dict[str, float | None], floors: dict[str, float]) -> list[str]:
    """What fell below its floor, one line each; a metric that got no score counts as below."""
    return [
        f"{METRICS[metric]}: {_format_score(value).strip()} is below the floor of {floor:.2f}"
        for metric, floor in floors.items()
        if (value := averages.get(metric)) is None or value < floor
    ]


def _tracing() -> list:
    """A Langfuse handler of its own for a model; empty when tracing is off."""
    handler = new_tracing_handler()
    return [handler] if handler is not None else []


def main() -> None:
    from dotenv import load_dotenv

    from document_assistant.document_ai import create_chat_model
    from document_assistant.document_embeddings import create_embeddings_model

    load_dotenv(PROJECT_DIRECTORY / ".env")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--model", default=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
    )
    parser.add_argument(
        "--judge-model",
        help="Default: a judge from another provider than --model.",
    )
    parser.add_argument("--case", action="append", help="Only run this case ID.")
    parser.add_argument(
        "--no-grading",
        action="store_true",
        help="Plain RAG: use every passage found, without grading or a second search.",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Run the whole set this many times and report how much each question varies.",
    )
    parser.add_argument(
        "--extract-library",
        action="store_true",
        help=(
            "Extract the details of the test letters again with --model, as an "
            "upload does, and save them to evaluation/library_details.json."
        ),
    )
    parser.add_argument(
        "--deepeval",
        action="store_true",
        help=(
            "Also score every answer with DeepEval's metrics, by the same judge "
            "model, and write the comparison to evaluation/deepeval_report.md. "
            "Needs `uv sync --group evaluation`."
        ),
    )
    parser.add_argument(
        "--check-floors",
        action="store_true",
        help=(
            "Exit with an error when an average falls below its floor in "
            "evaluation/quality_floors.json, as the weekly check in CI does."
        ),
    )
    parser.add_argument(
        "--account",
        help=(
            "Folder name of the account whose Analytics page shows the run "
            "(see data/users). Default: the demo account."
        ),
    )
    arguments = parser.parse_args()
    judge_model = arguments.judge_model or default_judge_model(arguments.model)
    if model_family(judge_model) == model_family(arguments.model):
        print(
            "Note: the judge and the chat model are from the same provider, "
            "so the judge may favour its own family's answers."
        )
    # The app shows each account its own runs, so save into an account.
    results_path = (
        USERS_DIRECTORY / arguments.account / "documents.db"
        if arguments.account
        else user_database_path(DEMO_USER_ID)
    )
    if arguments.account and not results_path.exists():
        parser.error(f"There is no account folder named {arguments.account}.")

    api_key = os.environ["OPENROUTER_API_KEY"]
    embedding_model = os.getenv(
        "OPENROUTER_EMBEDDING_MODEL", "openai/text-embedding-3-small"
    )
    cases = [
        case for case in load_cases() if not arguments.case or case.case_id in arguments.case
    ]

    def report(number: int, result: CaseResult) -> None:
        scores = " ".join(_format_score(getattr(result, metric)) for metric in METRICS)
        print(f"{number:2d}/{len(cases)} {result.case_id:36.36s} {scores} {result.error}")

    if arguments.extract_library:
        details = extract_library_details(create_chat_model(api_key, arguments.model))
        print(f"Extracted the details of {len(details)} test letters to {LIBRARY_DETAILS_PATH.name}.")
        return

    cross_judge = None
    if arguments.deepeval:
        from document_assistant import deepeval_check

        if not deepeval_check.deepeval_installed():
            parser.error("DeepEval is not installed: run `uv sync --group evaluation`.")
        cross_judge = deepeval_check.build_deepeval_judge(
            create_chat_model(api_key, judge_model, JUDGE_TEMPERATURE, callbacks=_tracing())
        )

    runs = []
    for repetition in range(1, arguments.repeat + 1):
        if arguments.repeat > 1:
            print(f"\nRun {repetition} of {arguments.repeat}")
        print(" " * 42 + " ".join(f"{key[:5]:>5s}" for key in METRICS))
        run = run_evaluation(
            create_chat_model(api_key, arguments.model, callbacks=_tracing()),
            create_chat_model(
                api_key, judge_model, JUDGE_TEMPERATURE, callbacks=_tracing()
            ),
            create_embeddings_model(api_key, embedding_model),
            embedding_model,
            cases,
            on_result=report,
            grade=not arguments.no_grading,
            cross_judge=cross_judge,
        )
        save_evaluation_run(run, results_path)
        runs.append(run)
        print(f"\nJudge: {judge_model}")
        print("Averages")
        for metric, value in run.averages().items():
            print(f"  {METRICS[metric]:20s} {_format_score(value)}")
        if cross_judge is not None:
            from document_assistant.deepeval_check import comparison_report

            text = comparison_report(run)
            DEEPEVAL_REPORT_PATH.write_text(text, encoding="utf-8")
            print("\n" + text)
            print(f"Written to {DEEPEVAL_REPORT_PATH.relative_to(PROJECT_DIRECTORY)}.")
        owner = f"account {arguments.account}" if arguments.account else "the demo account"
        print(f"\nSaved run {run.run_id} for {owner}; see its Analytics page.")
    if len(runs) > 1:
        print("\n" + stability_report(runs))
    flush_traces()
    if arguments.check_floors:
        floors = json.loads(QUALITY_FLOORS_PATH.read_text(encoding="utf-8"))["floors"]
        failures = [line for run in runs for line in below_floors(run.averages(), floors)]
        if failures:
            print(f"\nBelow the floors in {QUALITY_FLOORS_PATH.name}:\n  " + "\n  ".join(failures))
            raise SystemExit(1)
        print(f"\nEvery average is at or above its floor in {QUALITY_FLOORS_PATH.name}.")


if __name__ == "__main__":
    main()
