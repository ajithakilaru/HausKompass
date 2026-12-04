"""The year-over-year comparison as a CSV file and as a PDF report.

Both are made from one Comparison (cash_flow_comparison.py) and add nothing
up themselves except what the Comparison gives. The CSV is for a
spreadsheet: amounts with a decimal point and no thousands separator,
"N/A" where there is no figure or no percentage. The PDF is for reading:
the same figures as on the page, its warnings first, and a chart of the
operating net cash flow by month.
"""

import csv
import html
import io
from decimal import Decimal

import pymupdf

from document_assistant.cash_flow import EXPENSE, INCOME
from document_assistant.cash_flow_categories import KIND_LABELS
from document_assistant.cash_flow_comparison import (
    MEASURE_LABELS,
    MODE_LABELS,
    Change,
    Comparison,
    Note,
)
from document_assistant.cash_flow_comparison_charts import difference_text, percent_text
from document_assistant.cash_flow_dashboard import MONTH_STATUS_LABELS
from document_assistant.cash_flow_plan_ui import category_label
from document_assistant.i18n import t
from document_assistant.invoices import money

NA = "N/A"
# On every cash flow report, CSV and PDF: what the report is, and what it is not.
REPORT_TITLE = "Management cash-flow report"
REPORT_LABEL = (
    "Management cash-flow report: prepared from the transactions entered in HausKompass for internal "
    "management use. It is not a certified accounting statement, not bookkeeping, and not an official "
    "Anlage EÜR (Einnahmenüberschussrechnung), and it is not tax advice."
)
CSV_COLUMNS = [
    "section",
    "item",
    "measure",
    "prior_year",
    "current_year",
    "prior",
    "current",
    "difference",
    "percent",
    "prior_status",
    "current_status",
    "note",
]
MEASURES = tuple(MEASURE_LABELS)
_PDF_CSS = """
body { font-family: sans-serif; font-size: 9pt; line-height: 1.3; }
h1 { font-size: 15pt; margin-bottom: 2pt; }
h2 { font-size: 11pt; margin-top: 12pt; margin-bottom: 4pt; }
p { margin-top: 0; margin-bottom: 4pt; }
.meta { color: #555555; font-size: 8pt; }
.warning { color: #a33a00; font-weight: bold; }
table { border-collapse: collapse; width: 100%; }
th { text-align: left; border-bottom: 1px solid #999999; padding: 2pt; }
td { padding: 2pt; border-bottom: 1px solid #e3e3e3; }
td.number { text-align: right; }
.label { border: 1px solid #a33a00; padding: 4pt; color: #a33a00; font-size: 8pt; }
"""


def label_html() -> str:
    """The label at the top of every PDF report."""
    return f'<p class="label"><b>{html.escape(t(REPORT_TITLE).upper())}</b><br/>{html.escape(t(REPORT_LABEL))}</p>'


def story_pdf(body: str) -> pymupdf.Document:
    """An A4 document of the HTML body, laid out over as many pages as it needs."""
    story = pymupdf.Story(html=body, user_css=_PDF_CSS)
    output = io.BytesIO()
    writer = pymupdf.DocumentWriter(output)
    page = pymupdf.paper_rect("a4")
    content = page + (45, 45, -45, -45)
    more = True
    while more:
        device = writer.begin_page(page)
        more, _ = story.place(content)
        story.draw(device)
        writer.end_page()
    writer.close()
    return pymupdf.open("pdf", output.getvalue())


def footer(document: pymupdf.Document) -> None:
    """The short label and the page number at the foot of every page."""
    for index in range(document.page_count):
        page = document[index]
        number = index + 1
        page.insert_text(
            (45, page.rect.height - 22),
            f"{t(REPORT_TITLE)} · {t('Not a certified accounting statement or an official Anlage EÜR')} · {number}",
            fontsize=7,
            color=(0.4, 0.4, 0.4),
        )


def note_text(note: Note) -> str:
    return t(note.message, **dict(note.values))


def _plain(value: object) -> str:
    return NA if value is None else str(value)


def _row(section: str, item: str, measure: str, comparison: Comparison, change: Change, **more: str) -> dict[str, str]:
    return {
        "section": section,
        "item": item,
        "measure": measure,
        "prior_year": str(comparison.prior.year),
        "current_year": str(comparison.current.year),
        "prior": _plain(change.prior),
        "current": _plain(change.current),
        "difference": _plain(change.absolute),
        "percent": _plain(change.percent),
        "prior_status": "",
        "current_status": "",
        "note": "",
        **more,
    }


def comparison_csv(comparison: Comparison) -> str:
    """Every figure of the comparison as one table; the notes and the fingerprint as rows of their own."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerow({**dict.fromkeys(CSV_COLUMNS, ""), "section": "label", "note": t(REPORT_LABEL)})
    period = f"{comparison.prior.start:%d.%m.}–{comparison.prior.end:%d.%m.}"
    for measure in MEASURES:
        writer.writerow(_row("total", period, measure, comparison, comparison.total(measure)))
    for month in comparison.months:
        for measure in MEASURES:
            writer.writerow(
                _row(
                    "month",
                    f"{month.month:02d}",
                    measure,
                    comparison,
                    month.change(measure),
                    prior_status=month.prior.status if month.prior else "",
                    current_status=month.current.status if month.current else "",
                )
            )
    leaders = {row.category_id for row in comparison.growth_leaders()}
    for row in comparison.categories:
        writer.writerow(
            _row(
                "category",
                row.name,
                row.kind,
                comparison,
                row.change,
                note="; ".join(
                    [
                        *(["highest expense growth"] if row.category_id in leaders else []),
                        *(f"formerly {name}" for name in row.former_names),
                        f"id {row.category_id}",
                    ]
                ),
            )
        )
    for note in comparison.notes:
        writer.writerow(
            {
                **dict.fromkeys(CSV_COLUMNS, ""),
                "section": "warning" if note.warning else "note",
                "note": t(note.message, **dict(note.values)),
            }
        )
    writer.writerow(
        {
            **dict.fromkeys(CSV_COLUMNS, ""),
            "section": "source",
            "item": comparison.mode,
            "measure": comparison.currency,
            "note": f"fingerprint {comparison.fingerprint}; counted on {comparison.today:%Y-%m-%d}",
        }
    )
    return buffer.getvalue()


def report_name(comparison: Comparison, extension: str) -> str:
    kind = "ytd" if comparison.mode == "year_to_date" else "full-year"
    return f"cash-flow-{comparison.prior.year}-vs-{comparison.current.year}-{kind}.{extension}"


def _cell(text: str, number: bool = False) -> str:
    return f'<td class="number">{html.escape(text)}</td>' if number else f"<td>{html.escape(text)}</td>"


def _header(*names: str) -> str:
    return "<tr>" + "".join(f"<th>{html.escape(name)}</th>" for name in names) + "</tr>"


def _change_cells(change: Change, currency: str) -> str:
    return "".join(
        [
            _cell(money(change.prior, currency) if change.prior is not None else t("N/A"), True),
            _cell(money(change.current, currency) if change.current is not None else t("N/A"), True),
            _cell(difference_text(change, currency), True),
            _cell(percent_text(change), True),
        ]
    )


def _status(flow: object) -> str:
    status = getattr(flow, "status", "")
    return t(MONTH_STATUS_LABELS[status]) if status else "–"


def _report_html(comparison: Comparison) -> str:
    prior, current, currency = comparison.prior, comparison.current, comparison.currency
    years = (str(prior.year), str(current.year))
    parts = [
        label_html(),
        "<h1>"
        + html.escape(t("Cash flow: {current} compared with {prior}", current=current.year, prior=prior.year))
        + "</h1>",
        '<p class="meta">'
        + html.escape(
            t(MODE_LABELS[comparison.mode])
            + f" · {prior.start:%d.%m.%Y} – {prior.end:%d.%m.%Y} · {current.start:%d.%m.%Y} – {current.end:%d.%m.%Y}"
            + f" · {currency} · "
            + t("Counted on {date}", date=f"{comparison.today:%d.%m.%Y}")
            + f" · {t('Fingerprint')} {comparison.fingerprint}"
        )
        + "</p>",
        "<p>"
        + html.escape(
            t(
                "Operating cash flow only: internal transfers, owner contributions, private withdrawals, and "
                "loans are not in it. Every figure is counted in code; none comes from an AI model."
            )
        )
        + "</p>",
    ]
    for note in comparison.warnings:
        parts.append(f'<p class="warning">{html.escape(note_text(note))}</p>')
    parts.append(f"<h2>{html.escape(t('Totals'))}</h2><table>")
    parts.append(_header("", *years, t("Difference"), t("Change in %")))
    for measure in MEASURES:
        parts.append(
            "<tr>" + _cell(t(MEASURE_LABELS[measure])) + _change_cells(comparison.total(measure), currency) + "</tr>"
        )
    parts.append("</table>")
    for measure in MEASURES:
        parts.append(f"<h2>{html.escape(t(MEASURE_LABELS[measure]) + ' · ' + t('by month'))}</h2><table>")
        parts.append(_header(t("Month"), *years, t("Difference"), t("Change in %"), t("State")))
        for month in comparison.months:
            states = f"{_status(month.prior)} / {_status(month.current)}"
            parts.append(
                "<tr>"
                + _cell(f"{month.month:02d}")
                + _change_cells(month.change(measure), currency)
                + _cell(states)
                + "</tr>"
            )
        parts.append("</table>")
    leaders = comparison.growth_leaders()
    if leaders:
        parts.append(f"<h2>{html.escape(t('Highest expense growth'))}</h2>")
        for row in leaders:
            parts.append(
                "<p>"
                + html.escape(
                    f"{category_label(row.name)}: {difference_text(row.change, currency)} ({percent_text(row.change)})"
                )
                + "</p>"
            )
    for kind in (INCOME, EXPENSE):
        rows = comparison.of_kind(kind)
        if not rows:
            continue
        parts.append(f"<h2>{html.escape(t('Categories') + ' · ' + t(KIND_LABELS[kind]))}</h2><table>")
        parts.append(_header(t("Category"), *years, t("Difference"), t("Change in %")))
        for row in rows:
            name = category_label(row.name)
            if row.former_names:
                name += " (" + t("formerly {names}", names=", ".join(row.former_names)) + ")"
            parts.append("<tr>" + _cell(name) + _change_cells(row.change, currency) + "</tr>")
        parts.append("</table>")
    others = [note for note in comparison.notes if not note.warning]
    if others:
        parts.append(f"<h2>{html.escape(t('Missing or incomplete periods and changes'))}</h2>")
        parts.extend(f"<p>{html.escape(note_text(note))}</p>" for note in others)
    return "".join(parts)


def _chart_page(document: pymupdf.Document, comparison: Comparison) -> None:
    """A page with the operating net cash flow of both years by month as bars, drawn from the decimal figures."""
    page = document.new_page(width=595, height=842)
    page.insert_text((50, 60), t("Operating net cash flow by month"), fontsize=13)
    left, right, top, bottom = 70, 545, 110, 420
    values = [
        (month.month, change.prior, change.current) for month in comparison.months for change in [month.change("net")]
    ]
    known = [abs(value) for _, *pair in values for value in pair if value is not None]
    largest = max(known, default=Decimal(0)) or Decimal(1)
    middle = (top + bottom) / 2
    scale = (bottom - top) / 2 / float(largest)
    page.draw_line((left, middle), (right, middle), color=(0.6, 0.6, 0.6), width=0.8)
    slot = (right - left) / 12
    colors = ((0.957, 0.447, 0.188), (0.145, 0.490, 0.878))
    for number, prior, current in values:
        x = left + (number - 1) * slot
        for index, value in enumerate((prior, current)):
            if value is None:
                continue
            height = float(value) * scale
            bar = pymupdf.Rect(
                x + 4 + index * (slot - 8) / 2,
                middle - max(height, 0),
                x + 4 + (index + 1) * (slot - 8) / 2 - 1,
                middle - min(height, 0),
            )
            page.draw_rect(bar, color=None, fill=colors[index])
        page.insert_text((x + slot / 2 - 6, bottom + 16), f"{number:02d}", fontsize=8)
    for index, year in enumerate((comparison.prior.year, comparison.current.year)):
        page.draw_rect(pymupdf.Rect(left + index * 90, 80, left + index * 90 + 10, 90), color=None, fill=colors[index])
        page.insert_text((left + index * 90 + 14, 89), str(year), fontsize=9)
    page.insert_text(
        (left, bottom + 40),
        t("Largest bar: {amount}. A month without figures has no bar.", amount=money(largest, comparison.currency)),
        fontsize=8,
    )


def comparison_pdf(comparison: Comparison) -> bytes:
    """The comparison as an A4 PDF: warnings, totals, months, categories, notes, and a chart."""
    document = story_pdf(_report_html(comparison))
    _chart_page(document, comparison)
    footer(document)
    document.set_metadata({"title": report_name(comparison, "pdf"), "creationDate": "", "modDate": ""})
    # no_new_id: no random file ID, so the same data give the same bytes.
    return document.tobytes(garbage=3, deflate=True, no_new_id=True)
