"""Compare two periods of the cash flow for the business assistant: any two, not only whole years.

"Compare January-November 2025 against 2026", "Which expense category
increased most?", and "Why were my expenses higher in October?" are all
answered from compare_periods. It counts both periods with the services of
the year-over-year comparison (cash_flow_comparison.py), so the figures,
the N/A rule for a percentage, and the categories followed by their ID
are the same as on the Year over year tab.

The result says why the two periods may not compare like for like (a
different number of days, a period not over, a period before the
records), and gives for each expense category that grew the transactions
of both periods: an explanation of the change may rest on those and on
what the documents behind them state, and on nothing else.

Only reads, like everything the assistant's cash flow tools call.
"""

from datetime import date
from decimal import Decimal
from pathlib import Path

from document_assistant.cash_flow import EXPENSE
from document_assistant.cash_flow_assistant import (
    COMPARISON_NOTE,
    authorize,
    choose_currency,
    evidence,
    fingerprint,
    largest,
    money,
    month_notes,
    parse_period,
    percent,
    side,
)
from document_assistant.cash_flow_comparison import (
    CategoryComparison,
    Change,
    Period,
    build_period,
    compare_categories,
    cutoff_day,
)
from document_assistant.cash_flow_dashboard import records_start
from document_assistant.document_store import DATABASE_PATH

ZERO = Decimal(0)
# The expense categories with the largest change that are given with their transactions.
DRIVERS = 3
EVIDENCE_PER_PERIOD = 5
BOTH_OR_NEITHER = "Give both periods, or neither for this year up to today against the same days of last year."


def default_periods(today: date) -> tuple[tuple[date, date], tuple[date, date]]:
    """This year up to today, and the same days of last year (29.02. is 28.02. in a year without it)."""
    prior = (date(today.year - 1, 1, 1), cutoff_day(today.year - 1, today.month, today.day))
    return prior, (date(today.year, 1, 1), today)


def _change(prior: Decimal | None, current: Decimal | None) -> dict:
    change = Change(prior, current)
    return {
        "period_a": money(prior),
        "period_b": money(current),
        "difference": money(change.absolute),
        "percent": percent(change.percent),
    }


def _total(period: Period, measure: str) -> Decimal | None:
    """A total of a period; None if no month of it has figures (no records, not 0)."""
    return getattr(period, measure) if any(flow.has_figures for flow in period.months) else None


def _category(row: CategoryComparison, prior: Period, current: Period) -> dict:
    known = (
        row.prior.total if any(flow.has_figures for flow in prior.months) else None,
        row.current.total if any(flow.has_figures for flow in current.months) else None,
    )
    return {
        "category_id": row.category_id,
        "category": row.name,
        "kind": "income" if row.kind != EXPENSE else "expense",
        "former_names": list(row.former_names),
        "transactions_a": row.prior.count,
        "transactions_b": row.current.count,
        **_change(*known),
    }


def _driver(row: CategoryComparison, prior: Period, current: Period) -> dict:
    def of(period: Period) -> list[dict]:
        found = [entry for entry in period.transactions if entry.category == row.category_id]
        return [evidence(entry) for entry in largest(found, EVIDENCE_PER_PERIOD)]

    return {
        "category": row.name,
        **_change(row.prior.total, row.current.total),
        "largest_transactions_a": of(prior),
        "largest_transactions_b": of(current),
    }


def _warnings(prior: Period, current: Period, today: date, first_record: date | None) -> list[str]:
    warnings = []
    days = [(period.end - period.start).days + 1 for period in (prior, current)]
    if days[0] != days[1]:
        warnings.append(
            f"Period A has {days[0]} days and period B {days[1]}: totals of periods of different length "
            "do not compare like for like."
        )
    for name, period in (("A", prior), ("B", current)):
        if period.end > today:
            warnings.append(
                f"Period {name} ends after today ({today:%d.%m.%Y}): it is counted up to today, so its "
                "figures may still grow."
            )
        if first_record is not None and first_record > period.start:
            warnings.append(
                f"Period {name} starts before the records do ({first_record:%d.%m.%Y}): the time before "
                "is not counted as 0, it has no records."
            )
        if first_record is None:
            warnings.append("Nothing has been entered in the cash flow yet.")
            break
    return warnings


def compare_periods(
    today: date,
    period_a: str = "",
    period_b: str = "",
    currency: str = "",
    database_path: Path = DATABASE_PATH,
) -> dict:
    """Compare period B with period A: totals, months, categories, and the transactions behind the changes."""
    authorize(database_path)
    if bool((period_a or "").strip()) != bool((period_b or "").strip()):
        raise ValueError(BOTH_OR_NEITHER)
    if (period_a or "").strip():
        days_a, days_b = parse_period(period_a, today), parse_period(period_b, today)
    else:
        days_a, days_b = default_periods(today)
    chosen = choose_currency(currency, min(days_a[0], days_b[0]), max(days_a[1], days_b[1]), database_path)
    first_record = records_start(database_path)
    prior, prior_currencies = build_period(*days_a, chosen, today, first_record, database_path)
    current, current_currencies = build_period(*days_b, chosen, today, first_record, database_path)
    categories = compare_categories(prior, current, database_path)
    expenses = [row for row in categories if row.kind == EXPENSE]
    grown = sorted(
        (row for row in expenses if (row.change.absolute or ZERO) > 0),
        key=lambda row: (-(row.change.absolute or ZERO), row.name.casefold(), row.category_id),
    )
    shrunk = sorted(
        (row for row in expenses if (row.change.absolute or ZERO) < 0),
        key=lambda row: (row.change.absolute or ZERO, row.name.casefold(), row.category_id),
    )
    notes = [f"Period A: {note}" for note in month_notes(prior.months)]
    notes += [f"Period B: {note}" for note in month_notes(current.months)]
    for name, period in (("A", prior), ("B", current)):
        if period.changed or period.deleted:
            notes.append(
                f"Period {name}: {period.changed} entr(y/ies) were changed after they were entered and "
                f"{period.deleted} deleted; the figures count the values of today, the history keeps the earlier ones."
            )
    others = sorted(prior_currencies | current_currencies)
    if others:
        notes.append(f"Transactions in {', '.join(others)} are not in this comparison.")
    warnings = _warnings(prior, current, today, first_record)
    return {
        "source": {
            "ledger": "Cash flow of this business workspace: the transactions entered on the Cash flow page.",
            "records_start": first_record.isoformat() if first_record else None,
            "fingerprint": fingerprint((*prior.transactions, *current.transactions)),
        },
        "currency": chosen,
        "period_a": side(prior, today),
        "period_b": side(current, today),
        "chosen_by_default": not (period_a or "").strip(),
        "comparable_like_for_like": not warnings,
        "warnings": warnings,
        "operating_income": _change(_total(prior, "income"), _total(current, "income")),
        "operating_expenses": _change(_total(prior, "expense"), _total(current, "expense")),
        "operating_net_cash_flow": _change(_total(prior, "net"), _total(current, "net")),
        "categories": [_category(row, prior, current) for row in categories],
        "expense_category_with_largest_increase": grown[0].name if grown else None,
        "expense_increases": [_driver(row, prior, current) for row in grown[:DRIVERS]],
        "expense_decreases": [
            {"category": row.name, **_change(row.prior.total, row.current.total)} for row in shrunk[:DRIVERS]
        ],
        "incomplete_or_missing": notes,
        "note": COMPARISON_NOTE,
    }
