"""The charts of the year-over-year comparison.

They draw only what cash_flow_comparison.py counted with decimal numbers: an
amount becomes a float for drawing, and every amount a tooltip shows is the
text of the decimal number. A month without figures gets no mark, so it is
never drawn as 0.
"""

from decimal import Decimal

import altair as alt
import pandas as pd

from document_assistant.analytics_charts import GRAY
from document_assistant.cash_flow import EXPENSE
from document_assistant.cash_flow_charts import SERIES
from document_assistant.cash_flow_comparison import Change, Comparison
from document_assistant.cash_flow_plan_ui import category_label
from document_assistant.i18n import t
from document_assistant.invoices import money

# The later year in slot 1, the earlier one in slot 2; a rise of expenses is the second hue, a fall the first.
CURRENT_COLOR, PRIOR_COLOR = SERIES[0], SERIES[1]
HEIGHT = 260


def percent_text(change: Change) -> str:
    """A percentage as it is shown: +12,5 %, or N/A when there is none."""
    percent = change.percent
    if percent is None:
        return t("N/A")
    return f"{'+' if percent > 0 else ''}{percent} %".replace(".", ",")


def difference_text(change: Change, currency: str) -> str:
    absolute = change.absolute
    if absolute is None:
        return t("N/A")
    return f"{'+' if absolute > 0 else ''}{money(absolute, currency)}"


def monthly_frame(comparison: Comparison, measure: str) -> pd.DataFrame:
    """One row for each month and year that has a figure of the measure."""
    rows = []
    for month in comparison.months:
        change = month.change(measure)
        for year, value in ((comparison.prior.year, change.prior), (comparison.current.year, change.current)):
            if value is None:
                continue
            rows.append(
                {
                    "Month": f"{month.month:02d}",
                    "Year": str(year),
                    "Amount": float(value),
                    "Shown": money(value, comparison.currency),
                    "Difference": difference_text(change, comparison.currency),
                    "Percent": percent_text(change),
                }
            )
    return pd.DataFrame(rows, columns=["Month", "Year", "Amount", "Shown", "Difference", "Percent"])


def _years(comparison: Comparison) -> list[str]:
    return [str(comparison.prior.year), str(comparison.current.year)]


def monthly_chart(frame: pd.DataFrame, comparison: Comparison, title: str) -> alt.LayerChart | alt.FacetChart:
    """The same month of both years side by side, with the line at 0 for a net that goes below it."""
    years = _years(comparison)
    bars = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=4, stroke="white", strokeWidth=2)
        .encode(
            x=alt.X(
                "Month:N",
                sort=[f"{number:02d}" for number in range(1, 13)],
                title=t("Month"),
                axis=alt.Axis(labelAngle=0),
            ),
            xOffset=alt.XOffset("Year:N", sort=years),
            y=alt.Y("Amount:Q", title=None, axis=alt.Axis(format=",.0f", tickCount=5)),
            color=alt.Color(
                "Year:N",
                scale=alt.Scale(domain=years, range=[PRIOR_COLOR, CURRENT_COLOR]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("Month:N", title=t("Month")),
                alt.Tooltip("Year:N", title=t("Year")),
                alt.Tooltip("Shown:N", title=title),
                alt.Tooltip("Difference:N", title=t("Difference")),
                alt.Tooltip("Percent:N", title=t("Change in %")),
            ],
        )
    )
    zero = alt.Chart(pd.DataFrame({"Zero": [0]})).mark_rule(color=GRAY, strokeWidth=1).encode(y="Zero:Q")
    return alt.layer(bars, zero).properties(height=HEIGHT)


def cumulative_frame(comparison: Comparison) -> pd.DataFrame:
    """The operating net cash flow added up month by month in each year, over the months with figures."""
    rows = []
    for period in (comparison.prior, comparison.current):
        running = Decimal(0)
        for flow in period.months:
            if not flow.has_figures:
                continue
            running += flow.operating_income - flow.operating_expense
            rows.append(
                {
                    "Month": f"{flow.month.month:02d}",
                    "Year": str(period.year),
                    "Amount": float(running),
                    "Shown": money(running, comparison.currency),
                }
            )
    return pd.DataFrame(rows, columns=["Month", "Year", "Amount", "Shown"])


def cumulative_chart(frame: pd.DataFrame, comparison: Comparison) -> alt.Chart:
    years = _years(comparison)
    return (
        alt.Chart(frame)
        .mark_line(point=alt.OverlayMarkDef(filled=True, size=60), strokeWidth=2)
        .encode(
            x=alt.X(
                "Month:N",
                sort=[f"{number:02d}" for number in range(1, 13)],
                title=t("Month"),
                axis=alt.Axis(labelAngle=0),
            ),
            y=alt.Y("Amount:Q", title=None, axis=alt.Axis(format=",.0f", tickCount=5)),
            color=alt.Color(
                "Year:N",
                scale=alt.Scale(domain=years, range=[PRIOR_COLOR, CURRENT_COLOR]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("Month:N", title=t("Month")),
                alt.Tooltip("Year:N", title=t("Year")),
                alt.Tooltip("Shown:N", title=t("Operating net cash flow so far")),
            ],
        )
        .properties(height=HEIGHT)
    )


def category_change_frame(comparison: Comparison) -> pd.DataFrame:
    """The change of each expense category, the largest rise first; a category in neither year is left out."""
    rows = []
    expenses = sorted(
        comparison.of_kind(EXPENSE),
        key=lambda row: (-(row.change.absolute or Decimal(0)), category_label(row.name).casefold(), row.category_id),
    )
    for row in expenses:
        change = row.change
        absolute = change.absolute or Decimal(0)
        rows.append(
            {
                "Category": category_label(row.name),
                "Change": float(absolute),
                "Direction": t("Higher") if absolute > 0 else t("Lower or equal"),
                "Prior": money(change.prior, comparison.currency),
                "Current": money(change.current, comparison.currency),
                "Difference": difference_text(change, comparison.currency),
                "Percent": percent_text(change),
            }
        )
    return pd.DataFrame(rows, columns=["Category", "Change", "Direction", "Prior", "Current", "Difference", "Percent"])


def category_change_chart(frame: pd.DataFrame, comparison: Comparison) -> alt.LayerChart | alt.FacetChart:
    """Bars to the right for an expense category that grew, to the left for one that fell."""
    prior, current = (str(comparison.prior.year), str(comparison.current.year))
    bars = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=4, height={"band": 0.7})
        .encode(
            x=alt.X("Change:Q", title=None, axis=alt.Axis(format=",.0f", tickCount=5)),
            y=alt.Y("Category:N", sort=list(frame["Category"]), title=None, axis=alt.Axis(labelLimit=200)),
            color=alt.Color(
                "Direction:N",
                scale=alt.Scale(domain=[t("Higher"), t("Lower or equal")], range=[PRIOR_COLOR, CURRENT_COLOR]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("Category:N", title=t("Category")),
                alt.Tooltip("Prior:N", title=prior),
                alt.Tooltip("Current:N", title=current),
                alt.Tooltip("Difference:N", title=t("Difference")),
                alt.Tooltip("Percent:N", title=t("Change in %")),
            ],
        )
    )
    zero = alt.Chart(pd.DataFrame({"Zero": [0]})).mark_rule(color=GRAY, strokeWidth=1).encode(x="Zero:Q")
    return alt.layer(bars, zero).properties(height=max(28 * len(frame) + 40, 120))
