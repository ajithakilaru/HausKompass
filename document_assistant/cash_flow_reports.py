"""Management cash-flow reports of the open business workspace, to download.

Every report is made from the transactions that count (cash_flow_queries.py)
by the same code as the dashboard (cash_flow_dashboard.py): nothing is
added up twice in two ways, and nothing comes from an AI model.

- monthly_csv: every month of a period with what came in, went out, and
  the running net; a month without figures has empty cells and its state.
- annual_csv: one year of income and expenses by category and month, and
  the other cash movements (contributions, withdrawals, loans, transfers).
- category_csv: the expenses of a period by category with their share and
  monthly average.
- The year-over-year comparison is cash_flow_comparison_report.py.
- manifest_json: every transaction of a period with the document, invoice,
  or imported file it rests on, and those that rest on nothing.
- report_pdf: the period as an A4 report with charts.
- report_bundle: all of them in one ZIP file.

Each report says on top what it is: a management cash-flow report, not a
certified accounting statement and not an official Anlage EÜR
(REPORT_LABEL). The CSV files have plain amounts with a decimal point and no
thousands separator; text that a spreadsheet would run as a formula starts
with an apostrophe. Only a business workspace has these reports: every
function checks it first.
"""

import csv
import hashlib
import html
import io
import json
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pymupdf

from document_assistant.business_insights import CUSTOM
from document_assistant.cash_flow import (
    DEFAULT_CURRENCY,
    DEPOSIT_REFUND,
    INTERNAL_TRANSFER,
    LOAN_RECEIPT,
    LOAN_REPAYMENT,
    OPERATING_EXPENSE,
    OPERATING_INCOME,
    OWNER_CONTRIBUTION,
    PRIVATE_WITHDRAWAL,
    SECURITY_DEPOSIT,
    SOURCE_LABELS,
    TYPE_LABELS,
    Transaction,
    business_workspace_id,
)
from document_assistant.cash_flow_comparison import FULL_YEAR, YEAR_TO_DATE, compare_years
from document_assistant.cash_flow_comparison_report import (
    REPORT_LABEL,
    REPORT_TITLE,
    comparison_csv,
    comparison_pdf,
    footer,
    label_html,
    report_name,
    story_pdf,
)
from document_assistant.cash_flow_dashboard import (
    MONTH_STATUS_LABELS,
    CashFlowDashboard,
    DashboardFilter,
    Gap,
    build_cash_flow_dashboard,
    period_range,
)
from document_assistant.cash_flow_import import import_sources
from document_assistant.document_store import DATABASE_PATH
from document_assistant.i18n import t
from document_assistant.invoices import money

ZERO = Decimal(0)
CENT = Decimal("0.01")
MONTHLY_COLUMNS = [
    "section",
    "month",
    "status",
    "received",
    "paid",
    "net",
    "operating_income",
    "operating_expense",
    "operating_result",
    "internal_transfers",
    "cumulative_net",
    "transactions",
    "note",
]
MONTHS = [f"{number:02d}" for number in range(1, 13)]
ANNUAL_COLUMNS = ["section", "kind", "item", "category_id", *MONTHS, "total", "note"]
CATEGORY_COLUMNS = [
    "section",
    "category",
    "category_id",
    "transactions",
    "total",
    "share_percent",
    "monthly_average",
    "note",
]
# The other cash movements of the annual report, in this order.
OTHER_MOVEMENTS = (
    OWNER_CONTRIBUTION,
    PRIVATE_WITHDRAWAL,
    LOAN_RECEIPT,
    LOAN_REPAYMENT,
    SECURITY_DEPOSIT,
    DEPOSIT_REFUND,
    INTERNAL_TRANSFER,
)

# What a transaction of the manifest rests on.
HAS_DOCUMENT = "document"
HAS_INVOICE = "invoice"
DOCUMENT_GONE = "document_no_longer_saved"
IMPORTED_ONLY = "imported_file_only"
NOTHING = "no_supporting_document"
EVIDENCE_LABELS = {
    HAS_DOCUMENT: "A document is linked",
    HAS_INVOICE: "An invoice is linked",
    DOCUMENT_GONE: "The linked document or invoice is no longer saved",
    IMPORTED_ONLY: "Only the line of an imported CSV file",
    NOTHING: "No supporting document",
}
# The totals of the PDF report: label, figure of the dashboard. In English; translated where shown.
TOTAL_LABELS = {
    "Cash received": "received",
    "Cash paid": "paid",
    "Net cash flow": "net",
    "Operating income": "operating_income",
    "Operating expenses": "operating_expense",
    "Internal transfers": "transfers",
}
# Text a spreadsheet would run as a formula.
_FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")


@dataclass(frozen=True)
class ReportPeriod:
    """What a report is of: one period and one currency, counted on one day."""

    date_from: date
    date_to: date
    today: date
    currency: str = DEFAULT_CURRENCY


def _safe(text: object) -> str:
    """A text cell that a spreadsheet shows as text, never runs."""
    value = str(text)
    return "'" + value if value.startswith(_FORMULA_STARTS) else value


def _amount(value: Decimal | None) -> str:
    return "" if value is None else str(value.quantize(CENT))


def fingerprint(transactions: Sequence[Transaction]) -> str:
    """A short hash of exactly the transactions that were counted: the same data gives the same fingerprint."""
    lines = sorted(
        f"{found.transaction_id},{found.transaction_date},{found.transaction_type},{found.amount},"
        f"{found.currency},{found.category},{found.updated_at}"
        for found in transactions
    )
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:16]


def build_report(period: ReportPeriod, database_path: Path = DATABASE_PATH) -> CashFlowDashboard:
    """The figures of a report. Raises CashFlowError outside a business workspace or for a bad period."""
    business_workspace_id(database_path)
    start, end = period_range(CUSTOM, period.today, period.date_from, period.date_to)
    return build_cash_flow_dashboard(DashboardFilter(start, end, period.currency), period.today, database_path)


def year_period(year: int, today: date, currency: str = DEFAULT_CURRENCY) -> ReportPeriod:
    return ReportPeriod(date(year, 1, 1), date(year, 12, 31), today, currency)


def gap_text(gap: Gap) -> str:
    return t(gap.message, **dict(gap.values))


def _writer(columns: list[str]) -> tuple[io.StringIO, csv.DictWriter]:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, columns, lineterminator="\n")
    writer.writeheader()
    writer.writerow({**dict.fromkeys(columns, ""), "section": "label", "note": t(REPORT_LABEL)})
    return buffer, writer


def _closing_rows(writer: csv.DictWriter, columns: list[str], dashboard: CashFlowDashboard, first: str) -> None:
    """The reasons the figures are incomplete, then the source of the figures: the last row."""
    for gap in dashboard.gaps:
        writer.writerow({**dict.fromkeys(columns, ""), "section": "gap", "note": _safe(gap_text(gap))})
    wanted = dashboard.wanted
    writer.writerow(
        {
            **dict.fromkeys(columns, ""),
            "section": "source",
            first: f"{wanted.date_from:%Y-%m-%d}..{wanted.date_to:%Y-%m-%d}",
            "note": f"{wanted.currency}; {len(dashboard.transactions)} transactions; counted on "
            f"{dashboard.today:%Y-%m-%d}; fingerprint {fingerprint(dashboard.transactions)}",
        }
    )


def _transfers(dashboard: CashFlowDashboard) -> dict[tuple[int, int], Decimal]:
    found: dict[tuple[int, int], Decimal] = {}
    for entry in dashboard.of_type(INTERNAL_TRANSFER):
        key = (entry.transaction_date.year, entry.transaction_date.month)
        found[key] = found.get(key, ZERO) + entry.amount
    return found


def monthly_csv(dashboard: CashFlowDashboard) -> str:
    """1. The monthly cash flow: one row a month, then the totals, the gaps, and the source."""
    buffer, writer = _writer(MONTHLY_COLUMNS)
    transfers = _transfers(dashboard)
    for month in dashboard.months:
        known = month.has_figures
        writer.writerow(
            {
                "section": "month",
                "month": f"{month.month:%Y-%m}",
                "status": month.status,
                "received": _amount(month.received if known else None),
                "paid": _amount(month.paid if known else None),
                "net": _amount(month.net if known else None),
                "operating_income": _amount(month.operating_income if known else None),
                "operating_expense": _amount(month.operating_expense if known else None),
                "operating_result": _amount(month.operating_income - month.operating_expense if known else None),
                "internal_transfers": _amount(
                    transfers.get((month.month.year, month.month.month), ZERO) if known else None
                ),
                "cumulative_net": _amount(month.cumulative),
                "transactions": str(month.count),
                "note": "" if known else t(MONTH_STATUS_LABELS[month.status]),
            }
        )
    writer.writerow(
        {
            **dict.fromkeys(MONTHLY_COLUMNS, ""),
            "section": "total",
            "month": f"{dashboard.wanted.date_from:%Y-%m}..{dashboard.wanted.date_to:%Y-%m}",
            "received": _amount(dashboard.received),
            "paid": _amount(dashboard.paid),
            "net": _amount(dashboard.net),
            "operating_income": _amount(dashboard.operating_income),
            "operating_expense": _amount(dashboard.operating_expense),
            "operating_result": _amount(dashboard.operating_income - dashboard.operating_expense),
            "internal_transfers": _amount(dashboard.transfers),
            "transactions": str(len(dashboard.transactions)),
        }
    )
    for name, value in (("average_received", dashboard.average_received), ("average_paid", dashboard.average_paid)):
        writer.writerow(
            {
                **dict.fromkeys(MONTHLY_COLUMNS, ""),
                "section": name,
                "received" if name == "average_received" else "paid": _amount(value),
                "note": f"per whole month that has ended ({len(dashboard.complete_months)})",
            }
        )
    _closing_rows(writer, MONTHLY_COLUMNS, dashboard, "month")
    return buffer.getvalue()


def _month_cells(entries: Sequence[Transaction]) -> dict[str, str]:
    sums = dict.fromkeys(MONTHS, ZERO)
    for entry in entries:
        sums[f"{entry.transaction_date.month:02d}"] += entry.amount
    return {month: _amount(value) for month, value in sums.items()} | {"total": _amount(sum(sums.values(), ZERO))}


def annual_csv(dashboard: CashFlowDashboard) -> str:
    """2. The annual income and expense report: categories by month, the operating result, the other movements."""
    year = dashboard.wanted.date_from.year
    if dashboard.wanted.date_from != date(year, 1, 1) or dashboard.wanted.date_to != date(year, 12, 31):
        raise ValueError("An annual report is of one calendar year.")
    buffer, writer = _writer(ANNUAL_COLUMNS)
    blank = dict.fromkeys(ANNUAL_COLUMNS, "")
    for kind, transaction_type, rows in (
        ("income", OPERATING_INCOME, dashboard.income_categories),
        ("expense", OPERATING_EXPENSE, dashboard.expense_categories),
    ):
        entries = dashboard.of_type(transaction_type)
        for row in sorted(rows, key=lambda found: (found.name.casefold(), found.category_id)):
            of_category = [entry for entry in entries if entry.category == row.category_id]
            writer.writerow(
                blank
                | {"section": "category", "kind": kind, "item": _safe(row.name), "category_id": row.category_id}
                | _month_cells(of_category)
            )
        writer.writerow(blank | {"section": "subtotal", "kind": kind, "item": f"total {kind}"} | _month_cells(entries))
    income = _month_cells(dashboard.of_type(OPERATING_INCOME))
    expense = _month_cells(dashboard.of_type(OPERATING_EXPENSE))
    result = {key: _amount(Decimal(income[key]) - Decimal(expense[key])) for key in [*MONTHS, "total"]}
    writer.writerow(
        blank
        | {"section": "result", "item": "operating result (income less expenses)"}
        | result
        | {"note": "cash basis: by the day money came in or went out"}
    )
    for transaction_type in OTHER_MOVEMENTS:
        writer.writerow(
            blank
            | {"section": "other", "kind": transaction_type, "item": TYPE_LABELS[transaction_type]}
            | _month_cells(dashboard.of_type(transaction_type))
            | {"note": "not in the operating result"}
        )
    for month in dashboard.months:
        if not month.has_figures:
            writer.writerow(
                blank
                | {"section": "month_state", "item": f"{month.month:%m}", "note": t(MONTH_STATUS_LABELS[month.status])}
            )
    _closing_rows(writer, ANNUAL_COLUMNS, dashboard, "item")
    return buffer.getvalue()


def _known_months(dashboard: CashFlowDashboard) -> int:
    return sum(1 for month in dashboard.months if month.has_figures)


def category_csv(dashboard: CashFlowDashboard) -> str:
    """3. The expenses of a period by category: the largest first, with share and monthly average."""
    buffer, writer = _writer(CATEGORY_COLUMNS)
    months = _known_months(dashboard)
    for row in dashboard.expense_categories:
        writer.writerow(
            {
                "section": "category",
                "category": _safe(row.name),
                "category_id": row.category_id,
                "transactions": str(row.count),
                "total": _amount(row.total),
                "share_percent": str(row.share),
                "monthly_average": _amount((row.total / months).quantize(CENT, ROUND_HALF_UP) if months else None),
                "note": "",
            }
        )
    writer.writerow(
        {
            **dict.fromkeys(CATEGORY_COLUMNS, ""),
            "section": "total",
            "category": "all expenses",
            "transactions": str(sum(row.count for row in dashboard.expense_categories)),
            "total": _amount(dashboard.operating_expense),
            "share_percent": "100.0" if dashboard.expense_categories else "",
            "monthly_average": _amount(
                (dashboard.operating_expense / months).quantize(CENT, ROUND_HALF_UP) if months else None
            ),
            "note": f"average over the {months} month(s) of the period with figures",
        }
    )
    _closing_rows(writer, CATEGORY_COLUMNS, dashboard, "category")
    return buffer.getvalue()


def evidence_state(entry: Transaction, imported: bool) -> str:
    if entry.document_id and entry.document_name:
        return HAS_DOCUMENT
    if entry.invoice_id and entry.invoice_name:
        return HAS_INVOICE
    if entry.document_id or entry.invoice_id:
        return DOCUMENT_GONE
    return IMPORTED_ONLY if imported else NOTHING


def manifest(dashboard: CashFlowDashboard, database_path: Path = DATABASE_PATH) -> dict:
    """5. Every counted transaction with what it rests on. Only references: no document text is in it."""
    sources = import_sources(database_path)
    entries = []
    for entry in sorted(dashboard.transactions, key=lambda found: (found.transaction_date, found.transaction_id)):
        batch = sources.get(entry.transaction_id)
        state = evidence_state(entry, batch is not None)
        entries.append(
            {
                "transaction_id": entry.transaction_id,
                "date": entry.transaction_date.isoformat(),
                "type": entry.transaction_type,
                "amount": _amount(entry.amount),
                "currency": entry.currency,
                "category": entry.category_label or None,
                "counterparty": entry.counterparty or None,
                "description": entry.description or None,
                "entered": SOURCE_LABELS.get(entry.source, entry.source),
                "document": {"id": entry.document_id, "file": entry.document_name or None}
                if entry.document_id
                else None,
                "invoice": {"id": entry.invoice_id, "file": entry.invoice_name or None} if entry.invoice_id else None,
                "import": {"batch_id": batch[0], "file": batch[1], "line": batch[2]} if batch else None,
                "evidence": state,
            }
        )
    counts = {state: sum(1 for entry in entries if entry["evidence"] == state) for state in EVIDENCE_LABELS}
    wanted = dashboard.wanted
    return {
        "report": REPORT_TITLE,
        "label": REPORT_LABEL,
        "period": {"from": wanted.date_from.isoformat(), "to": wanted.date_to.isoformat()},
        "currency": wanted.currency,
        "counted_on": dashboard.today.isoformat(),
        "fingerprint": fingerprint(dashboard.transactions),
        "evidence_counts": counts,
        "evidence_meanings": EVIDENCE_LABELS,
        "gaps": [gap_text(gap) for gap in dashboard.gaps],
        "transactions": entries,
    }


def manifest_json(dashboard: CashFlowDashboard, database_path: Path = DATABASE_PATH) -> str:
    return json.dumps(manifest(dashboard, database_path), ensure_ascii=False, indent=2) + "\n"


def file_name(dashboard: CashFlowDashboard, report: str, extension: str) -> str:
    wanted = dashboard.wanted
    return f"cash-flow-{report}-{wanted.date_from:%Y%m%d}-{wanted.date_to:%Y%m%d}.{extension}"


def _cell(text: str, number: bool = False) -> str:
    return f'<td class="number">{html.escape(text)}</td>' if number else f"<td>{html.escape(text)}</td>"


def _header(*names: str) -> str:
    return "<tr>" + "".join(f"<th>{html.escape(name)}</th>" for name in names) + "</tr>"


def _report_html(dashboard: CashFlowDashboard) -> str:
    wanted, currency = dashboard.wanted, dashboard.wanted.currency
    parts = [
        label_html(),
        f"<h1>{html.escape(t('Cash flow report'))}</h1>",
        '<p class="meta">'
        + html.escape(
            f"{wanted.date_from:%d.%m.%Y} – {wanted.date_to:%d.%m.%Y} · {currency} · "
            + t("Counted on {date}", date=f"{dashboard.today:%d.%m.%Y}")
            + f" · {t('Fingerprint')} {fingerprint(dashboard.transactions)}"
        )
        + "</p>",
        "<p>" + html.escape(t("Every figure is counted in code; none comes from an AI model.")) + "</p>",
    ]
    for gap in dashboard.gaps:
        parts.append(f'<p class="warning">{html.escape(gap_text(gap))}</p>')
    if not dashboard.has_data:
        parts.append(f"<p>{html.escape(t('There are no transactions in this period.'))}</p>")
    parts.append(f"<h2>{html.escape(t('Totals'))}</h2><table>")
    for label, name in TOTAL_LABELS.items():
        value = getattr(dashboard, name)
        parts.append("<tr>" + _cell(t(label)) + _cell(money(value, currency), True) + "</tr>")
    parts.append("</table>")
    parts.append(f"<h2>{html.escape(t('By month'))}</h2><table>")
    parts.append(_header(t("Month"), t("Cash received"), t("Cash paid"), t("Net cash flow"), t("State")))
    for month in dashboard.months:
        known = month.has_figures
        parts.append(
            "<tr>"
            + _cell(f"{month.month:%m.%Y}")
            + "".join(
                _cell(money(value, currency) if known else "–", True)
                for value in (month.received, month.paid, month.net)
            )
            + _cell(t(MONTH_STATUS_LABELS[month.status]))
            + "</tr>"
        )
    parts.append("</table>")
    months = _known_months(dashboard)
    if dashboard.expense_categories:
        parts.append(f"<h2>{html.escape(t('Expenses by category'))}</h2><table>")
        parts.append(_header(t("Category"), t("Total"), t("Share"), t("Monthly average")))
        for row in dashboard.expense_categories:
            average = (row.total / months).quantize(CENT, ROUND_HALF_UP) if months else None
            parts.append(
                "<tr>"
                + _cell(row.name)
                + _cell(money(row.total, currency), True)
                + _cell(f"{row.share} %", True)
                + _cell(money(average, currency) if average is not None else "–", True)
                + "</tr>"
            )
        parts.append("</table>")
    return "".join(parts)


_RECEIVED_COLOR = (0.145, 0.490, 0.878)
_PAID_COLOR = (0.957, 0.447, 0.188)


def _month_chart(page: pymupdf.Page, dashboard: CashFlowDashboard, top: float) -> None:
    """Cash received and paid of every month with figures as pairs of bars from one baseline."""
    page.insert_text((50, top), t("Cash received and paid by month"), fontsize=12)
    left, right, chart_top, bottom = 70.0, 545.0, top + 40, top + 260
    months = list(dashboard.months)
    values = [value for month in months if month.has_figures for value in (month.received, month.paid)]
    largest = max(values, default=ZERO) or Decimal(1)
    scale = (bottom - chart_top) / float(largest)
    page.draw_line((left, bottom), (right, bottom), color=(0.6, 0.6, 0.6), width=0.8)
    slot = (right - left) / max(len(months), 1)
    for index, month in enumerate(months):
        x = left + index * slot
        if month.has_figures:
            for side, (value, color) in enumerate(((month.received, _RECEIVED_COLOR), (month.paid, _PAID_COLOR))):
                height = float(value) * scale
                width = max((slot - 4) / 2, 1)
                rect = pymupdf.Rect(x + 2 + side * width, bottom - height, x + 2 + (side + 1) * width - 0.5, bottom)
                if height > 0:
                    page.draw_rect(rect, color=None, fill=color)
        if len(months) <= 24 or index % 3 == 0:
            page.insert_text((x + 1, bottom + 12), f"{month.month:%m.%y}", fontsize=6)
    for index, (label, color) in enumerate((("Cash received", _RECEIVED_COLOR), ("Cash paid", _PAID_COLOR))):
        page.draw_rect(
            pymupdf.Rect(left + index * 120, top + 14, left + index * 120 + 10, top + 24), color=None, fill=color
        )
        page.insert_text((left + index * 120 + 14, top + 23), t(label), fontsize=9)
    page.insert_text(
        (left, bottom + 28),
        t(
            "Largest bar: {amount}. A month without figures has no bar.",
            amount=money(largest, dashboard.wanted.currency),
        ),
        fontsize=8,
    )


def _category_chart(page: pymupdf.Page, dashboard: CashFlowDashboard, top: float) -> None:
    """The ten largest expense categories as horizontal bars, labelled with name and amount."""
    page.insert_text((50, top), t("Expenses by category"), fontsize=12)
    rows = list(dashboard.expense_categories)[:10]
    if not rows:
        page.insert_text((50, top + 24), t("There are no expenses in this period."), fontsize=9)
        return
    largest = max(row.total for row in rows) or Decimal(1)
    left, right = 210.0, 470.0
    for index, row in enumerate(rows):
        y = top + 22 + index * 22
        page.insert_text((50, y + 11), row.name[:32], fontsize=8)
        width = (right - left) * float(row.total / largest)
        page.draw_rect(pymupdf.Rect(left, y, left + max(width, 1), y + 14), color=None, fill=_PAID_COLOR)
        page.insert_text((left + width + 6, y + 11), money(row.total, dashboard.wanted.currency), fontsize=8)


def report_pdf(dashboard: CashFlowDashboard) -> bytes:
    """6. The period as an A4 PDF: the label, gaps, totals, months, categories, and a page of charts."""
    document = story_pdf(_report_html(dashboard))
    page = document.new_page(width=595, height=842)
    _month_chart(page, dashboard, 60)
    _category_chart(page, dashboard, 400)
    footer(document)
    document.set_metadata(
        {"title": file_name(dashboard, "report", "pdf"), "subject": REPORT_TITLE, "creationDate": "", "modDate": ""}
    )
    # no_new_id: no random file ID, so the same data give the same bytes.
    return document.tobytes(garbage=3, deflate=True, no_new_id=True)


_README = """{title}

{label}

Period: {start} to {end}, currency {currency}, counted on {today}.
Fingerprint of the counted transactions: {fingerprint}

Files:
- {monthly}: the monthly cash flow.
- {categories}: the expenses by category.
- {manifest}: every transaction with the document, invoice, or imported file it rests on.
- {pdf}: the same period as a report with charts.
{annual}
Amounts have a decimal point and no thousands separator. An empty cell is a
month without figures, not 0: its state is in the row.
"""


def report_bundle(period: ReportPeriod, with_pdf: bool = True, database_path: Path = DATABASE_PATH) -> bytes:
    """All reports of a period in one ZIP file; for a calendar year also the annual report and the comparison."""
    dashboard = build_report(period, database_path)
    files = {
        file_name(dashboard, "monthly", "csv"): monthly_csv(dashboard).encode("utf-8"),
        file_name(dashboard, "expense-categories", "csv"): category_csv(dashboard).encode("utf-8"),
        file_name(dashboard, "documents-manifest", "json"): manifest_json(dashboard, database_path).encode("utf-8"),
    }
    if with_pdf:
        files[file_name(dashboard, "report", "pdf")] = report_pdf(dashboard)
    whole_year = period.date_from == date(period.date_from.year, 1, 1) and period.date_to == date(
        period.date_from.year, 12, 31
    )
    annual = ""
    if whole_year:
        year = period.date_from.year
        files[f"cash-flow-annual-{year}.csv"] = annual_csv(dashboard).encode("utf-8")
        mode = YEAR_TO_DATE if year == period.today.year else FULL_YEAR
        comparison = compare_years(
            year - 1, year, period.today, mode, currency=period.currency, database_path=database_path
        )
        files[report_name(comparison, "csv")] = comparison_csv(comparison).encode("utf-8")
        if with_pdf:
            files[report_name(comparison, "pdf")] = comparison_pdf(comparison)
        annual = (
            f"- cash-flow-annual-{year}.csv: income and expenses by category and month.\n"
            f"- {report_name(comparison, 'csv')}: {year} compared with {year - 1}.\n"
        )
    readme = _README.format(
        title=REPORT_TITLE.upper(),
        label=REPORT_LABEL,
        start=f"{period.date_from:%d.%m.%Y}",
        end=f"{period.date_to:%d.%m.%Y}",
        currency=period.currency,
        today=f"{period.today:%d.%m.%Y}",
        fingerprint=fingerprint(dashboard.transactions),
        monthly=file_name(dashboard, "monthly", "csv"),
        categories=file_name(dashboard, "expense-categories", "csv"),
        manifest=file_name(dashboard, "documents-manifest", "json"),
        pdf=file_name(dashboard, "report", "pdf") if with_pdf else "(no PDF)",
        annual=annual,
    )
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(zipfile.ZipInfo("README.txt", (1980, 1, 1, 0, 0, 0)), readme, zipfile.ZIP_DEFLATED)
        for name, data in sorted(files.items()):
            archive.writestr(zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0)), data, zipfile.ZIP_DEFLATED)
    return output.getvalue()
