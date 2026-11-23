"""Figures for the analytics dashboard, computed from the local database.

Only counts, scores, and labels are used; no question or answer text.
"""

from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta

import pandas as pd

from document_assistant.calendar_store import CalendarEvent
from document_assistant.conversation_store import Conversation
from document_assistant.document_store import DocumentRecord

ANSWER_COLUMNS = [
    "conversation_id",
    "kind",
    "answered_at",
    "model",
    "language",
    "tools",
    "failed_tools",
    "best_similarity",
    "unverified_dates",
    "missing_citation",
    "removed_instructions",
    "withheld",
    "declined",
    "input_tokens",
    "output_tokens",
    "cost",
]


def _timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def answer_records(conversations: Sequence[Conversation]) -> pd.DataFrame:
    """One row per answer, with what was used and what the checks found."""
    rows = []
    for conversation in conversations:
        for message in conversation.messages:
            if message["role"] != "assistant":
                continue
            retrieval = message.get("retrieval")
            similarities = [passage.similarity for passage in retrieval.passages] if retrieval else []
            tool_calls = message.get("tool_calls", [])
            rows.append(
                {
                    "conversation_id": conversation.conversation_id,
                    "kind": conversation.kind,
                    # Answers saved before answered_at existed use the
                    # conversation's start.
                    "answered_at": _timestamp(
                        message.get("answered_at") or conversation.created_at
                    ),
                    "model": message.get("model") or "unknown",
                    "language": message.get("language") or "unknown",
                    "tools": [call.name for call in tool_calls],
                    "failed_tools": sum(call.failed for call in tool_calls),
                    "best_similarity": max(similarities) if similarities else None,
                    "unverified_dates": bool(message.get("unverified_dates")),
                    "missing_citation": bool(message.get("missing_citation")),
                    "removed_instructions": message.get("removed_instructions", 0),
                    "withheld": bool(message.get("withheld")),
                    "declined": bool(message.get("declined")),
                    # Answers saved before tokens were recorded count as 0.
                    "input_tokens": message.get("input_tokens") or 0,
                    "output_tokens": message.get("output_tokens") or 0,
                    "cost": message.get("cost"),
                }
            )
    return pd.DataFrame(rows, columns=ANSWER_COLUMNS)


def since(period_days: int | None, now: datetime | None = None) -> datetime | None:
    """The start of a period ending now; None for all time."""
    if period_days is None:
        return None
    return (now or datetime.now(UTC)) - timedelta(days=period_days)


def answers_since(answers: pd.DataFrame, start: datetime | None) -> pd.DataFrame:
    return answers if start is None else answers[answers["answered_at"] >= start]


def answers_per_day(answers: pd.DataFrame) -> pd.DataFrame:
    days = answers["answered_at"].dt.tz_convert(None).dt.normalize()
    counts = days.value_counts().sort_index()
    return pd.DataFrame({"Day": counts.index, "Answers": counts.to_numpy()})


def tool_usage(answers: pd.DataFrame) -> pd.DataFrame:
    """How often each tool was called, most used first."""
    calls = answers["tools"].explode().dropna()
    counts = calls.value_counts()
    return pd.DataFrame({"Tool": counts.index, "Calls": counts.to_numpy()})


def token_usage(answers: pd.DataFrame) -> pd.DataFrame:
    """Tokens and cost per model, most tokens first.

    Only answers with recorded tokens count. Cost is None for a model whose
    answers carry no cost.
    """
    recorded = answers[(answers["input_tokens"] + answers["output_tokens"]) > 0]
    rows = []
    for model, group in recorded.groupby("model"):
        costs = group["cost"].dropna()
        rows.append(
            {
                "Model": model,
                "Answers": len(group),
                "Input tokens": int(group["input_tokens"].sum()),
                "Output tokens": int(group["output_tokens"].sum()),
                "Cost": float(costs.sum()) if not costs.empty else None,
            }
        )
    usage = pd.DataFrame(
        rows, columns=["Model", "Answers", "Input tokens", "Output tokens", "Cost"]
    )
    return usage.sort_values("Input tokens", ascending=False, ignore_index=True)


def counts_of(values: pd.Series, label: str) -> pd.DataFrame:
    counts = values.value_counts()
    return pd.DataFrame({label: counts.index, "Count": counts.to_numpy()})


def check_rates(answers: pd.DataFrame) -> dict[str, float]:
    """Share of answers flagged by each local check."""
    if answers.empty:
        return {}
    return {
        "unverified_dates": answers["unverified_dates"].mean(),
        "missing_citation": answers["missing_citation"].mean(),
        "removed_instructions": (answers["removed_instructions"] > 0).mean(),
        "withheld": answers["withheld"].mean(),
        "declined": answers["declined"].mean(),
    }


def documents_by_category(
    documents: Sequence[DocumentRecord], start: datetime | None
) -> pd.DataFrame:
    categories = pd.Series(
        [
            document.category
            for document in documents
            if start is None or _timestamp(document.saved_at) >= start
        ],
        dtype="object",
    )
    return counts_of(categories, "Category")


def deadlines_by_month(events: Sequence[CalendarEvent]) -> pd.DataFrame:
    """Calendar deadlines per month, split into open and done."""
    rows = [
        {
            "Month": date(event.due_date.year, event.due_date.month, 1),
            "Status": "Done" if event.done else "Open",
        }
        for event in events
    ]
    if not rows:
        return pd.DataFrame(columns=["Month", "Status", "Deadlines"])
    return (
        pd.DataFrame(rows)
        .groupby(["Month", "Status"])
        .size()
        .reset_index(name="Deadlines")
    )
