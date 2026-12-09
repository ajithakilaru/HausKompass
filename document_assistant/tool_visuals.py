"""Visual views of chat tool results, shown next to their raw data."""

import json
from collections.abc import Callable
from datetime import date
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from document_assistant.i18n import t

# Categorical slots 1 and 2, and a recessive gray for finished items.
BLUE = "#2a78d6"
ORANGE = "#eb6834"
GRAY = "#a3a29b"
MUTED_INK = "#52514e"
ROW_HEIGHT = 30


def _german_date(value: str) -> str:
    return date.fromisoformat(value).strftime("%d.%m.%Y")


def _days_text(days: int) -> str:
    if days == 0:
        return t("today")
    if days > 0:
        return t("in {count} days", count=days)
    return t("{count} days ago", count=-days)


def _calculated_date(args: dict, result: dict) -> None:
    start_column, period_column, result_column = st.columns(3)
    # A notice sent by post: the period counts from the day it counts as delivered.
    delivered = result.get("counts_as_delivered")
    start_column.metric(
        t("Start date"),
        _german_date(delivered or args["start_date"]),
        t("Date on the notice: {date}", date=_german_date(args["start_date"])) if delivered else None,
        delta_color="off",
        delta_arrow="off",
    )
    period_column.metric(t("Period"), f"{int(args['amount']):+d} {args['unit']}")
    result_column.metric(
        t("Result"),
        _german_date(result["result_date"]),
        f"{t(result['weekday'])}, {_days_text(result['days_from_today'])}",
        delta_color="off",
        delta_arrow="off",
    )
    if rule := result.get("delivery_rule"):
        st.caption(rule)


def _due_date_status(item: dict) -> str:
    if item.get("done"):
        return t("Done")
    return t("In calendar") if item.get("in_calendar") else t("Not in calendar")


def due_dates_chart(items: list[dict]) -> alt.LayerChart:
    """Due dates on a timeline, with a dashed line for today."""
    today = date.fromisoformat(items[0]["date"]).toordinal() - items[0]["days_from_today"]
    data = pd.DataFrame(
        {
            "Date": [item["date"] for item in items],
            "Due": [item["description"] for item in items],
            "Document": [item.get("document") or "" for item in items],
            "Page": [item.get("page") or "" for item in items],
            "Status": [_due_date_status(item) for item in items],
            "When": [_days_text(item["days_from_today"]) for item in items],
        }
    )
    # Each row gets its own line, even when two dates share a description.
    data["Row"] = [f"{number}. {due}" for number, due in enumerate(data["Due"], 1)]
    points = (
        alt.Chart(data)
        .mark_circle(size=140, opacity=1, stroke="white", strokeWidth=2)
        .encode(
            x=alt.X(
                "Date:T",
                title=None,
                axis=alt.Axis(format="%d.%m.%Y", labelAngle=0, tickCount=5),
            ),
            y=alt.Y("Row:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(
                    domain=[t("In calendar"), t("Not in calendar"), t("Done")],
                    range=[BLUE, ORANGE, GRAY],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("Due:N", title=t("What is due")),
                alt.Tooltip("Date:T", title=t("Date"), format="%d.%m.%Y"),
                alt.Tooltip("When:N", title=t("When")),
                alt.Tooltip("Document:N", title=t("Document")),
                alt.Tooltip("Page:N", title=t("Page")),
                alt.Tooltip("Status:N", title=t("Status")),
            ],
        )
    )
    today_data = pd.DataFrame(
        {"Date": [date.fromordinal(today).isoformat()], "Label": [t("Today")]}
    )
    today_rule = (
        alt.Chart(today_data)
        .mark_rule(color=MUTED_INK, strokeDash=[4, 4])
        .encode(x="Date:T")
    )
    today_label = (
        alt.Chart(today_data)
        .mark_text(color=MUTED_INK, align="left", dx=4, dy=-6, baseline="bottom")
        .encode(x="Date:T", y=alt.value(0), text="Label")
    )
    return (today_rule + today_label + points).properties(
        height=ROW_HEIGHT * len(items) + 30
    )


def _due_dates(args: dict, result: list[dict]) -> None:
    st.caption(
        t(
            "{count} due date(s) between {start} and {end}",
            count=len(result),
            start=_german_date(args["from_date"]),
            end=_german_date(args["to_date"]),
        )
    )
    st.altair_chart(due_dates_chart(result))


def search_results_chart(results: list[dict]) -> alt.Chart:
    """How closely each found document matches the search, as bars."""
    data = pd.DataFrame(
        {
            "Document": [result["document"] for result in results],
            "Relevance": [result["relevance"] for result in results],
            "Category": [result.get("category", "") for result in results],
            "Passages": [len(result.get("passages", [])) for result in results],
        }
    )
    return (
        alt.Chart(data)
        .mark_bar(color=BLUE, cornerRadiusEnd=4, height={"band": 0.7})
        .encode(
            x=alt.X(
                "Relevance:Q",
                title=t("Similarity to the search"),
                scale=alt.Scale(domainMin=0),
                axis=alt.Axis(format=".2f", tickCount=5),
            ),
            y=alt.Y("Document:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
            tooltip=[
                alt.Tooltip("Document:N", title=t("Document")),
                alt.Tooltip("Category:N", title=t("Category")),
                alt.Tooltip("Relevance:Q", title=t("Similarity"), format=".2f"),
                alt.Tooltip("Passages:Q", title=t("Passages")),
            ],
        )
        .properties(height=ROW_HEIGHT * len(results) + 40)
    )


def _search_results(args: dict, result: list[dict]) -> None:
    st.caption(t("Saved documents that best match “{query}”", query=args.get("query", "")))
    st.altair_chart(search_results_chart(result))


def _household_rules(args: dict, result: dict) -> None:
    st.caption(t("Reference notes found for “{query}”", query=args.get("query", "")))
    for note in result.get("notes", []):
        text = note.get("text", "")
        sources = next(
            (
                line.removeprefix("Sources:").strip()
                for line in text.splitlines()
                if line.startswith("Sources:")
            ),
            "",
        )
        st.markdown(f"- **{note.get('note', t('Note'))}**" + (f" – {sources}" if sources else ""))
    if notice := result.get("notice"):
        st.caption(notice)


def _bullet_list(title: str, lines: list[str]) -> None:
    st.markdown(f"**{title}**\n\n" + "\n".join(f"- {line}" for line in lines))


def _insurance_review(args: dict, result: dict) -> None:
    policies = result.get("policies", [])
    st.caption(t("Insurance found in your saved letters: {count}", count=len(policies)))
    if policies:
        st.dataframe(
            pd.DataFrame(
                {
                    t("Insurance type"): [policy["cover"] for policy in policies],
                    t("Premium"): [
                        " ".join(
                            part
                            for part in (policy.get("premium"), policy.get("billing_period"))
                            if part
                        )
                        for policy in policies
                    ],
                    t("Coverage amount"): [
                        policy.get("coverage_amount") or "" for policy in policies
                    ],
                    t("Deductible"): [policy.get("deductible") or "" for policy in policies],
                    t("Document"): [policy["document"] for policy in policies],
                }
            ),
            hide_index=True,
        )
    if missing := result.get("no_letter_found"):
        _bullet_list(
            t("No saved letter for this cover"),
            [f"{item['cover']} ({t(item['priority'])})" for item in missing],
        )
    if double := result.get("possible_double_cover"):
        _bullet_list(
            t("Possible double cover"),
            [f"{item['cover']}: {', '.join(item['documents'])}" for item in double],
        )
    if deadlines := result.get("cancellation_deadlines_soon"):
        _bullet_list(
            t("Cancellation deadlines soon"),
            [
                f"{_german_date(item['date'])} ({_days_text(item['days_from_today'])})"
                f" – {item['description']}, {item['document']}"
                for item in deadlines
            ],
        )
    if platforms := result.get("comparison_platforms"):
        _bullet_list(
            t("Where to compare offers"),
            [
                f"[{platform['name']}]({platform['url']}) – {platform['kind']}"
                for platform in platforms
            ],
        )
    if notice := result.get("notice"):
        st.caption(notice)


def _working_day(args: dict, result: dict) -> None:
    works = result["is_working_day"]
    day_column, answer_column, next_column = st.columns(3)
    day_column.metric(
        t("Date"),
        _german_date(result["date"]),
        t(result["weekday"]),
        delta_color="off",
        delta_arrow="off",
    )
    answer_column.metric(
        t("Working day"),
        t("Yes") if works is True else t("No") if works is False else t("Depends"),
    )
    if following := result.get("next_working_day"):
        next_column.metric(
            t("Next working day"),
            _german_date(following),
            t(result.get("next_working_day_weekday", "")),
            delta_color="off",
            delta_arrow="off",
        )
    notes = [
        result.get("public_holiday"),
        None if result.get("federal_state") == "not given" else result.get("federal_state"),
        works if isinstance(works, str) else None,
    ]
    if any(notes):
        st.caption(" · ".join(note for note in notes if note))
    if rule := result.get("rule"):
        st.caption(rule)


def _amount(value: float) -> str:
    return f"{value:,.2f}"


def _calculation(args: dict, result: dict) -> None:
    expression_column, result_column = st.columns([2, 1])
    expression_column.metric(t("Calculation"), result["expression"])
    result_column.metric(t("Result"), _amount(result["rounded_to_cents"]))


def _currency(args: dict, result: dict) -> None:
    amount_column, rate_column, result_column = st.columns(3)
    amount_column.metric(t("Amount"), f"{_amount(result['amount'])} {result['from']}")
    rate_column.metric(
        t("Exchange rate"),
        f"{result['rate']:g}",
        _german_date(result["rate_date"]),
        delta_color="off",
        delta_arrow="off",
    )
    result_column.metric(t("Result"), f"{_amount(result['result'])} {result['to']}")
    # A plugin brings its own texts; they are shown as written.
    st.caption(" ".join(text for text in (result.get("source"), result.get("note")) if text))


# What became of a suggestion to remember something.
MEMORY_STATUS = {
    "waiting for the user": "Waiting for your decision",
    "remembered": "Saved in the memory",
    "already remembered": "Saved in the memory",
    "not remembered": "Not saved",
}


def _memory(args: dict, result: dict) -> None:
    st.markdown(f":material/psychology: {result['memory']}")
    status = result.get("status", "")
    st.caption(t(MEMORY_STATUS[status]) if status in MEMORY_STATUS else status)


_VIEWS: dict[str, Callable[[dict, Any], None]] = {
    "calculate_date": _calculated_date,
    "check_working_day": _working_day,
    "calculate": _calculation,
    "convert_currency": _currency,
    "remember_about_user": _memory,
    "list_due_dates": _due_dates,
    "search_saved_documents": _search_results,
    "look_up_household_rules": _household_rules,
    "review_my_insurance": _insurance_review,
}


def tool_result_view(name: str, args: dict, result: str) -> Callable[[], None] | None:
    """A function that shows the result visually, or None if it cannot.

    Failed calls and plain-text results, such as "No due dates", have no
    visual view.
    """
    view = _VIEWS.get(name)
    if view is None:
        return None
    try:
        parsed = json.loads(result)
    except json.JSONDecodeError:
        return None
    if not parsed:
        return None

    def render() -> None:
        try:
            view(args, parsed)
        except (KeyError, TypeError, ValueError, IndexError, AttributeError):
            st.caption(t("This result cannot be shown visually; see the raw data."))

    return render
