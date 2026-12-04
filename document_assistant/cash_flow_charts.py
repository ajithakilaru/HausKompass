"""The charts of the cash flow dashboard.

A chart only draws figures that cash_flow_dashboard.py counted with decimal
numbers; the amounts become floats here for drawing only, and every amount a
tooltip shows is the text of the decimal number. Months without figures
(before the first entry, or ahead) get no mark: they are not drawn as 0.
"""

from decimal import Decimal

import altair as alt
import pandas as pd

from document_assistant.analytics_charts import GRAY
from document_assistant.cash_flow_categories import CategorySum
from document_assistant.cash_flow_dashboard import MONTH_STATUS_LABELS, CashFlowDashboard
from document_assistant.cash_flow_plan_ui import category_label
from document_assistant.i18n import t
from document_assistant.invoices import money

# Categorical slots 1 to 7 of the chart palette, in this order; a category past them is "Other", in gray.
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
INCOME_COLOR, EXPENSE_COLOR = SERIES[0], SERIES[1]
OTHER = "__other__"
HEIGHT = 240
PICK = "pick"


def _month(month: object) -> str:
    return f"{month:%m.%Y}"


def monthly_frame(dashboard: CashFlowDashboard) -> pd.DataFrame:
    """One row per month with figures and series: operating income and operating expenses."""
    currency = dashboard.wanted.currency
    rows = []
    for flow in dashboard.months:
        if not flow.has_figures:
            continue
        for series, amount in (
            (t("Operating income"), flow.operating_income),
            (t("Operating expenses"), flow.operating_expense),
        ):
            rows.append(
                {
                    "Month": _month(flow.month),
                    "Series": series,
                    "Amount": float(amount),
                    "Shown": money(amount, currency),
                    "Status": t(MONTH_STATUS_LABELS[flow.status]),
                }
            )
    return pd.DataFrame(rows, columns=["Month", "Series", "Amount", "Shown", "Status"])


def net_frame(dashboard: CashFlowDashboard) -> pd.DataFrame:
    """One row per month with figures: net cash flow and the running net since the first such month."""
    currency = dashboard.wanted.currency
    rows = [
        {
            "Month": _month(flow.month),
            "Net": float(flow.net),
            "Shown": money(flow.net, currency),
            "Cumulative": float(flow.cumulative or 0),
            "Cumulative shown": money(flow.cumulative, currency),
            "Status": t(MONTH_STATUS_LABELS[flow.status]),
        }
        for flow in dashboard.months
        if flow.has_figures and flow.cumulative is not None
    ]
    return pd.DataFrame(rows, columns=["Month", "Net", "Shown", "Cumulative", "Cumulative shown", "Status"])


def category_frame(rows: tuple[CategorySum, ...], currency: str) -> pd.DataFrame:
    """The categories, the largest first; past the seventh they are one row "Other" (summed as decimals)."""
    shown = list(rows[: len(SERIES)])
    rest = rows[len(SERIES) :]
    data = [
        {
            "Id": row.category_id,
            "Category": category_label(row.name),
            "Amount": float(row.total),
            "Shown": money(row.total, currency),
            "Share": f"{row.share} %".replace(".", ","),
            "Count": row.count,
        }
        for row in shown
    ]
    if rest:
        total = sum((row.total for row in rest), Decimal(0))
        whole = sum((row.total for row in rows), Decimal(0))
        share = (total * 100 / whole).quantize(Decimal("0.1")) if whole else Decimal("0.0")
        data.append(
            {
                "Id": OTHER,
                "Category": t("Other ({count} categories)", count=len(rest)),
                "Amount": float(total),
                "Shown": money(total, currency),
                "Share": f"{share} %".replace(".", ","),
                "Count": sum(row.count for row in rest),
            }
        )
    return pd.DataFrame(data, columns=["Id", "Category", "Amount", "Shown", "Share", "Count"])


def _month_axis(frame: pd.DataFrame) -> alt.X:
    return alt.X("Month:N", sort=list(dict.fromkeys(frame["Month"])), title=None, axis=alt.Axis(labelAngle=0))


def monthly_bars(frame: pd.DataFrame) -> alt.Chart:
    """1. Operating income and operating expenses side by side, month by month."""
    series = [t("Operating income"), t("Operating expenses")]
    return (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=4, stroke="white", strokeWidth=2)
        .encode(
            x=_month_axis(frame),
            xOffset=alt.XOffset("Series:N", sort=series),
            y=alt.Y("Amount:Q", title=None, axis=alt.Axis(format=",.0f", tickCount=5)),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(domain=series, range=[INCOME_COLOR, EXPENSE_COLOR]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("Month:N", title=t("Month")),
                alt.Tooltip("Series:N", title=t("Type")),
                alt.Tooltip("Shown:N", title=t("Amount")),
                alt.Tooltip("Status:N", title=t("Status")),
            ],
        )
        .properties(height=HEIGHT)
    )


def _zero_rule() -> alt.Chart:
    return alt.Chart(pd.DataFrame({"Zero": [0]})).mark_rule(color=GRAY, strokeWidth=1).encode(y="Zero:Q")


def net_line(frame: pd.DataFrame) -> alt.LayerChart | alt.FacetChart:
    """2. The net cash flow of each month, with the line at 0."""
    base = alt.Chart(frame).encode(
        x=_month_axis(frame),
        y=alt.Y("Net:Q", title=None, axis=alt.Axis(format=",.0f", tickCount=5)),
        tooltip=[
            alt.Tooltip("Month:N", title=t("Month")),
            alt.Tooltip("Shown:N", title=t("Net cash flow")),
            alt.Tooltip("Status:N", title=t("Status")),
        ],
    )
    line = base.mark_line(color=INCOME_COLOR, strokeWidth=2)
    points = base.mark_point(color=INCOME_COLOR, filled=True, size=70)
    return alt.layer(_zero_rule(), line, points).properties(height=HEIGHT)


def cumulative_area(frame: pd.DataFrame) -> alt.LayerChart | alt.FacetChart:
    """5. The net cash movement added up month by month from the start of the period."""
    base = alt.Chart(frame).encode(
        x=_month_axis(frame),
        y=alt.Y("Cumulative:Q", title=None, axis=alt.Axis(format=",.0f", tickCount=5)),
        tooltip=[
            alt.Tooltip("Month:N", title=t("Month")),
            alt.Tooltip("Cumulative shown:N", title=t("Cumulative net cash movement")),
            alt.Tooltip("Status:N", title=t("Status")),
        ],
    )
    area = base.mark_area(color=INCOME_COLOR, opacity=0.15)
    line = base.mark_line(color=INCOME_COLOR, strokeWidth=2)
    points = base.mark_point(color=INCOME_COLOR, filled=True, size=70)
    return alt.layer(_zero_rule(), area, line, points).properties(height=HEIGHT)


def _tooltip() -> list[alt.Tooltip]:
    return [
        alt.Tooltip("Category:N", title=t("Category")),
        alt.Tooltip("Shown:N", title=t("Amount")),
        alt.Tooltip("Share:N", title=t("Share")),
        alt.Tooltip("Count:Q", title=t("Transactions")),
    ]


def category_donut(frame: pd.DataFrame) -> alt.Chart:
    """3. The share of each expense category; a click on a part picks the category for the drill-down."""
    pick = alt.selection_point(name=PICK, fields=["Id"])
    named = int((frame["Id"] != OTHER).sum())
    # The parts keep the order of the palette, largest first; "Other" is always gray.
    colors = [*SERIES[:named], *([GRAY] if named < len(frame) else [])]
    return (
        alt.Chart(frame)
        .mark_arc(innerRadius=60, stroke="white", strokeWidth=2)
        .encode(
            theta=alt.Theta("Amount:Q", stack=True),
            order=alt.Order("Amount:Q", sort="descending"),
            color=alt.Color(
                "Category:N",
                sort=list(frame["Category"]),
                scale=alt.Scale(domain=list(frame["Category"]), range=colors),
                legend=alt.Legend(orient="right", title=None, labelLimit=200),
            ),
            opacity=alt.condition(pick, alt.value(1), alt.value(0.4)),
            tooltip=_tooltip(),
        )
        .add_params(pick)
        .properties(height=HEIGHT)
    )


def category_bars(frame: pd.DataFrame) -> alt.Chart:
    """4. The income categories as bars of one color, largest first; a click picks one for the drill-down."""
    pick = alt.selection_point(name=PICK, fields=["Id"])
    return (
        alt.Chart(frame)
        .mark_bar(color=INCOME_COLOR, cornerRadiusEnd=4, height={"band": 0.7})
        .encode(
            x=alt.X("Amount:Q", title=None, axis=alt.Axis(format=",.0f", tickCount=4)),
            y=alt.Y("Category:N", sort=list(frame["Category"]), title=None, axis=alt.Axis(labelLimit=200)),
            opacity=alt.condition(pick, alt.value(1), alt.value(0.4)),
            tooltip=_tooltip(),
        )
        .add_params(pick)
        .properties(height=max(28 * len(frame) + 40, 120))
    )
