"""The charts of the Analytics page."""

import altair as alt
import pandas as pd

from document_assistant.ai_events import (
    ANSWER_FAILED,
    ERROR_LABELS,
    GRADER_FALLBACK,
    TOOL_FAILED,
)
from document_assistant.i18n import t

# Categorical slots 1 and 2 of the chart palette, and a recessive gray.
BLUE = "#2a78d6"
ORANGE = "#eb6834"
GRAY = "#a3a29b"
# A failed answer is what the user notices, so it stands out.
ERROR_COLORS = {TOOL_FAILED: BLUE, GRADER_FALLBACK: GRAY, ANSWER_FAILED: ORANGE}
ROW_HEIGHT = 28


def bar_chart(data: pd.DataFrame, category: str, value: str, value_title: str, percent: bool = False) -> alt.Chart:
    """Horizontal bars for one series, largest first."""
    return (
        alt.Chart(data)
        .mark_bar(color=BLUE, cornerRadiusEnd=4, height={"band": 0.7})
        .encode(
            x=alt.X(
                f"{value}:Q",
                title=value_title,
                scale=alt.Scale(domain=[0, 1]) if percent else alt.Scale(domainMin=0),
                axis=alt.Axis(format=".0%" if percent else "d", tickCount=5),
            ),
            y=alt.Y(f"{category}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
            tooltip=[
                alt.Tooltip(f"{category}:N", title=t(category)),
                alt.Tooltip(f"{value}:Q", title=value_title, format=".0%" if percent else "d"),
            ],
        )
        .properties(height=ROW_HEIGHT * len(data) + 40)
    )


def answers_per_day_chart(data: pd.DataFrame) -> alt.Chart:
    return (
        alt.Chart(data)
        .mark_bar(color=BLUE, cornerRadiusEnd=4)
        .encode(
            x=alt.X("Day:T", title=None, axis=alt.Axis(format="%d.%m.", labelAngle=0)),
            y=alt.Y("Answers:Q", title=t("Answers"), axis=alt.Axis(tickMinStep=1)),
            tooltip=[
                alt.Tooltip("Day:T", title=t("Date"), format="%d.%m.%Y"),
                alt.Tooltip("Answers:Q", title=t("Answers")),
            ],
        )
        .properties(height=220)
    )


def similarity_histogram(similarities: pd.Series) -> alt.Chart:
    return (
        alt.Chart(pd.DataFrame({"Similarity": similarities}))
        .mark_bar(color=BLUE, cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                "Similarity:Q",
                bin=alt.Bin(extent=[0, 1], step=0.05),
                title=t("Best passage similarity"),
            ),
            y=alt.Y("count():Q", title=t("Answers"), axis=alt.Axis(tickMinStep=1)),
            tooltip=[
                alt.Tooltip("Similarity:Q", bin=alt.Bin(extent=[0, 1], step=0.05), title=t("Similarity")),
                alt.Tooltip("count():Q", title=t("Answers")),
            ],
        )
        .properties(height=220)
    )


def deadlines_chart(data: pd.DataFrame) -> alt.Chart:
    data = data.assign(Status=data["Status"].map(t))
    return (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4, stroke="white", strokeWidth=2)
        .encode(
            x=alt.X("Month:T", title=None, axis=alt.Axis(format="%m.%Y", labelAngle=0)),
            y=alt.Y("Deadlines:Q", title=t("Deadlines"), axis=alt.Axis(tickMinStep=1)),
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(domain=[t("Open"), t("Done")], range=[BLUE, GRAY]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("Month:T", title=t("Month"), format="%m.%Y"),
                alt.Tooltip("Status:N", title=t("Status")),
                alt.Tooltip("Deadlines:Q", title=t("Deadlines")),
            ],
        )
        .properties(height=220)
    )


def error_rates_chart(data: pd.DataFrame) -> alt.Chart:
    data = data.assign(Event=data["Event"].map(lambda event: t(ERROR_LABELS[event])))
    return (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4, stroke="white", strokeWidth=2)
        .encode(
            x=alt.X("Day:T", title=None, axis=alt.Axis(format="%d.%m.", labelAngle=0)),
            y=alt.Y(
                "Rate:Q",
                title=t("Share of AI requests"),
                axis=alt.Axis(format=".0%", tickCount=5),
            ),
            color=alt.Color(
                "Event:N",
                scale=alt.Scale(
                    domain=[t(ERROR_LABELS[event]) for event in ERROR_COLORS],
                    range=list(ERROR_COLORS.values()),
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("Day:T", title=t("Date"), format="%d.%m.%Y"),
                alt.Tooltip("Event:N", title=t("Error")),
                alt.Tooltip("Count:Q", title=t("Count")),
                alt.Tooltip("Rate:Q", title=t("Share of AI requests"), format=".0%"),
            ],
        )
        .properties(height=220)
    )
