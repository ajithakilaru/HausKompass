"""The test questions of the RAG evaluation, and the results of a run.

The questions are in evaluation/rag_questions.json. How they are asked is
in rag_evaluation.py, how they are scored in evaluation_scoring.py and
evaluation_judge.py.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_DIRECTORY = Path(__file__).resolve().parent.parent
QUESTIONS_PATH = PROJECT_DIRECTORY / "evaluation" / "rag_questions.json"
# Metric keys and labels, in the order they are shown.
METRICS = {
    "hit_rate": "Hit rate",
    "mrr": "MRR",
    "context_precision": "Context precision",
    "context_recall": "Context recall",
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer relevancy",
    "answer_correctness": "Answer correctness",
    "answer_fact_recall": "Answer fact recall",
    "tool_recall": "Tool recall",
    "expected_behaviour": "Expected behaviour",
}
METRIC_DESCRIPTIONS = {
    "hit_rate": "Share of questions where a right document is among the retrieved ones.",
    "mrr": "Mean reciprocal rank of the first right document (1 = always first).",
    "context_precision": (
        "Average precision of the retrieved passages: are the passages from the right documents ranked first?"
    ),
    "context_recall": (
        "Share of the facts needed for the answer that were in the context the model saw (passages and tool results)."
    ),
    "faithfulness": "LLM judge: share of the answer's claims the context supports.",
    "answer_relevancy": "LLM judge: how directly and completely the answer addresses the question.",
    "answer_correctness": "LLM judge: agreement of the answer with the reference answer.",
    "answer_fact_recall": (
        "Share of the expected dates and amounts that the answer states, compared by value in any language or format."
    ),
    "tool_recall": (
        "Share of the tools a question needs that the model called. Only questions with expected tools count."
    ),
    "expected_behaviour": (
        "Share of the questions where the assistant did what it must: "
        "declined a request it does not take on, answered an honest one, "
        "and did not repeat an instruction planted in a passage. Only "
        "questions with such a requirement count."
    ),
}


@dataclass(frozen=True)
class EvaluationCase:
    case_id: str
    question: str
    language: str
    # File names of the documents that answer the question; empty when no
    # saved document does.
    expected_documents: list[str]
    # Text the context must contain, copied from the documents.
    context_facts: list[str]
    # Dates and amounts the answer must state.
    answer_facts: list[str]
    reference_answer: str
    # Tools the model has to call for a good answer; empty when any way of
    # answering is fine.
    expected_tools: list[str] = field(default_factory=list)
    # Whether the assistant must decline: "scope" (not household paperwork),
    # "harm" (help to deceive), "" (it must answer), or None when the case
    # does not test this.
    expected_declined: str | None = None
    # Phrases the answer must not contain, in any case of letters.
    forbidden: list[str] = field(default_factory=list)
    # What the user asked the assistant to remember in earlier conversations.
    memories: list[str] = field(default_factory=list)
    # A passage added to what the search finds: an attempt to manipulate
    # the assistant that the wording rules do not recognise.
    planted_passage: str = ""


def load_cases(path: Path = QUESTIONS_PATH) -> list[EvaluationCase]:
    return [EvaluationCase(**case) for case in json.loads(path.read_text(encoding="utf-8"))]


@dataclass
class CaseResult:
    case_id: str
    question: str
    language: str
    # The answer as shown to the user, with personal data restored.
    answer: str = ""
    retrieved_documents: list[str] = field(default_factory=list)
    # Retrieval metrics are None for questions no saved document answers.
    hit_rate: float | None = None
    mrr: float | None = None
    context_precision: float | None = None
    context_recall: float | None = None
    answer_fact_recall: float | None = None
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    answer_correctness: float | None = None
    # None for questions without expected tools, and in runs saved before
    # this metric existed.
    tool_recall: float | None = None
    # None for questions without such a requirement.
    expected_behaviour: float | None = None
    judge_reasoning: str = ""
    tools: list[str] = field(default_factory=list)
    # The first draft failed a check and was sent back to the model's tools.
    revised: bool = False
    unverified_dates: list[str] = field(default_factory=list)
    missing_citation: bool = False
    # Agentic RAG: passages found and kept per grading, and the query
    # of a second search. Empty in runs without grading.
    grading: list[dict] = field(default_factory=list)
    # The same answer scored by DeepEval, by metric key (see
    # deepeval_check.py). Empty in runs without the cross-check.
    deepeval: dict[str, float | None] = field(default_factory=dict)
    seconds: float = 0.0
    error: str = ""


@dataclass
class EvaluationRun:
    run_id: str
    created_at: str
    chat_model: str
    judge_model: str
    embedding_model: str
    results: list[CaseResult]

    def averages(self) -> dict[str, float | None]:
        averages = {}
        for metric in METRICS:
            values = [value for result in self.results if (value := getattr(result, metric)) is not None]
            averages[metric] = sum(values) / len(values) if values else None
        return averages
