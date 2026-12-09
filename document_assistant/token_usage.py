"""Tokens and cost of every call to the AI model, per account.

OpenRouter reports with each answer how many tokens went in and came out
and what the call cost in US dollars. A callback on the chat model notes
these figures for every call: chat answers, summaries, document details,
form fields, tax scans, the guide, and the quality test. The page run that
made the calls then adds them up in the account's database, by day, kind
of work, and model.

Only numbers and labels are kept, never text. Embeddings are not counted:
their calls report no usage through LangChain, and they cost a small
fraction of a model call.
"""

from collections.abc import Iterable, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from threading import Lock

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from document_assistant.document_store import (
    DATABASE_PATH,
    _connect,
    initialize_database,
)

# The kind of work for calls made before any work was announced.
OTHER_KIND = "other"
# The kinds of work that use_ai_requests() announces, with their names on
# screen.
KIND_LABELS = {
    "question": "Chat answers",
    "document": "Reading documents",
    "key data": "Key data",
    "form": "Form assistant",
    "tax scan": "Tax deductions",
    "help": "Ask the guide",
    "evaluation": "RAG evaluation",
    OTHER_KIND: "Other",
}


@dataclass(frozen=True)
class ModelCall:
    """What one call to the AI model used."""

    kind: str
    model: str
    input_tokens: int
    output_tokens: int
    # In US dollars; None when OpenRouter reported no cost.
    cost: float | None


@dataclass(frozen=True)
class Usage:
    """The sum of some model calls."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    # Calls whose cost is missing from the sum.
    calls_without_cost: int = 0

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.calls + other.calls,
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cost + other.cost,
            self.calls_without_cost + other.calls_without_cost,
        )


@dataclass(frozen=True)
class UsageRecord:
    """The usage of one day, kind of work, and model."""

    day: date
    kind: str
    model: str
    usage: Usage


def usage_of(calls: Iterable[ModelCall]) -> Usage:
    calls = list(calls)
    return Usage(
        calls=len(calls),
        input_tokens=sum(call.input_tokens for call in calls),
        output_tokens=sum(call.output_tokens for call in calls),
        cost=sum(call.cost or 0.0 for call in calls),
        calls_without_cost=sum(call.cost is None for call in calls),
    )


def total(usages: Iterable[Usage]) -> Usage:
    return sum(usages, Usage())


class UsageTracker(BaseCallbackHandler):
    """Notes the tokens and cost of each call of the models it is attached to.

    One tracker belongs to one browser session. Model calls may finish on
    other threads, so the tracker only collects; take() hands the collected
    calls to the page run, which saves them.
    """

    def __init__(self) -> None:
        # The kind of work the next calls belong to.
        self.kind = OTHER_KIND
        self._calls: list[ModelCall] = []
        self._lock = Lock()

    def on_llm_end(self, response: LLMResult, **kwargs) -> None:
        calls = []
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                usage = getattr(message, "usage_metadata", None)
                if message is None or not usage:
                    continue
                metadata = message.response_metadata or {}
                cost = (metadata.get("token_usage") or {}).get("cost")
                calls.append(
                    ModelCall(
                        kind=self.kind,
                        model=metadata.get("model_name") or "unknown",
                        input_tokens=int(usage.get("input_tokens") or 0),
                        output_tokens=int(usage.get("output_tokens") or 0),
                        cost=float(cost) if isinstance(cost, (int, float)) else None,
                    )
                )
        with self._lock:
            self._calls.extend(calls)

    def pending(self) -> bool:
        """Whether calls were noted since the last take()."""
        with self._lock:
            return bool(self._calls)

    def take(self) -> list[ModelCall]:
        """The calls noted since the last take()."""
        with self._lock:
            calls, self._calls = self._calls, []
        return calls


def record_model_calls(
    calls: Sequence[ModelCall],
    database_path: Path = DATABASE_PATH,
    today: date | None = None,
) -> None:
    """Add calls to the account's totals of the day."""
    if not calls:
        return
    day = (today or date.today()).isoformat()
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        connection.executemany(
            """
            INSERT INTO token_usage (
                day, kind, model, calls, input_tokens, output_tokens, cost,
                calls_without_cost
            ) VALUES (?, ?, ?, 1, ?, ?, ?, ?)
            ON CONFLICT (day, kind, model) DO UPDATE SET
                calls = calls + 1,
                input_tokens = input_tokens + excluded.input_tokens,
                output_tokens = output_tokens + excluded.output_tokens,
                cost = cost + excluded.cost,
                calls_without_cost = calls_without_cost + excluded.calls_without_cost
            """,
            [
                (
                    day,
                    call.kind,
                    call.model,
                    call.input_tokens,
                    call.output_tokens,
                    call.cost or 0.0,
                    int(call.cost is None),
                )
                for call in calls
            ],
        )


def usage_records(
    start: date | None = None, database_path: Path = DATABASE_PATH
) -> list[UsageRecord]:
    """The account's usage from start on (all of it for None), oldest first."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            """
            SELECT day, kind, model, calls, input_tokens, output_tokens, cost,
                   calls_without_cost
            FROM token_usage
            WHERE day >= ?
            ORDER BY day, kind, model
            """,
            (start.isoformat() if start else "",),
        ).fetchall()
    return [
        UsageRecord(date.fromisoformat(day), kind, model, Usage(*figures))
        for day, kind, model, *figures in rows
    ]


def usage_by(records: Iterable[UsageRecord], key: str) -> dict[str, Usage]:
    """Usage summed by "kind" or "model", most expensive first."""
    sums: dict[str, Usage] = {}
    for record in records:
        name = getattr(record, key)
        sums[name] = sums.get(name, Usage()) + record.usage
    return dict(
        sorted(sums.items(), key=lambda item: (-item[1].cost, -item[1].tokens))
    )


def format_cost(cost: float) -> str:
    """A cost in US dollars; small amounts keep the digits that matter."""
    if cost >= 1:
        return f"${cost:,.2f}"
    if cost == 0 or cost >= 0.0001:
        return f"${cost:.4f}"
    return "< $0.0001"


def markdown_cost(cost: float) -> str:
    """format_cost() for Markdown, where two dollar signs would start a formula."""
    return format_cost(cost).replace("$", chr(92) + "$")
