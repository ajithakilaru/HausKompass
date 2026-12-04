"""How much the results of the RAG evaluation change from run to run."""

from collections.abc import Sequence
from dataclasses import dataclass

from document_assistant.evaluation_cases import METRICS, EvaluationRun

# A question is answered right when the judge scores its correctness at
# least this high, and unstable when it is right in some runs and not in
# others.
RIGHT_ANSWER = 0.7


@dataclass(frozen=True)
class CaseStability:
    case_id: str
    # How many runs scored the question, and in how many it was right.
    runs: int
    right: int
    lowest: float
    highest: float

    @property
    def unstable(self) -> bool:
        return 0 < self.right < self.runs


def case_stability(runs: Sequence[EvaluationRun]) -> list[CaseStability]:
    """How each question fared across runs, from its answer correctness."""
    scores: dict[str, list[float]] = {}
    for run in runs:
        for result in run.results:
            if result.answer_correctness is not None:
                scores.setdefault(result.case_id, []).append(result.answer_correctness)
    return [
        CaseStability(
            case_id,
            len(values),
            sum(value >= RIGHT_ANSWER for value in values),
            min(values),
            max(values),
        )
        for case_id, values in scores.items()
    ]


def metric_spread(runs: Sequence[EvaluationRun]) -> dict[str, tuple[float, float, float]]:
    """Mean, lowest, and highest average of each metric across runs."""
    spread = {}
    for metric in METRICS:
        values = [value for run in runs if (value := run.averages()[metric]) is not None]
        if values:
            spread[metric] = (sum(values) / len(values), min(values), max(values))
    return spread


def stability_report(runs: Sequence[EvaluationRun]) -> str:
    """The spread of the averages and the questions that change between runs."""
    lines = [f"Across {len(runs)} runs (mean, lowest-highest):"]
    for metric, (mean, lowest, highest) in metric_spread(runs).items():
        lines.append(f"  {METRICS[metric]:20s} {mean:.2f}  ({lowest:.2f}-{highest:.2f})")
    stability = case_stability(runs)
    unstable = [case for case in stability if case.unstable]
    always_wrong = [case for case in stability if case.right == 0]
    lines.append(
        f"Right in every run: {sum(case.right == case.runs for case in stability)} "
        f"of {len(stability)} questions; unstable: {len(unstable)}; "
        f"wrong in every run: {len(always_wrong)}."
    )
    for case in [*unstable, *always_wrong]:
        lines.append(
            f"  {case.case_id}: right in {case.right} of {case.runs}, correctness {case.lowest:.2f}-{case.highest:.2f}"
        )
    return "\n".join(lines)
