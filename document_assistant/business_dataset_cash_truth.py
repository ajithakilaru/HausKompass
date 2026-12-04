"""The answer keys of the cash history of Muster Kreativstudio, worked out from the entries with plain sums.

Nothing here asks the app: every figure is a sum over the entries of
business_dataset_cash.py, so a difference between these keys and what the
app shows is a finding about the app. validate() checks that the history
agrees with itself and with the documents: the invoices, the policy, the
lease, the subscription, and the two CSV files.

Operating figures count only operating income and expenses. Owner
contributions and private withdrawals move cash but are in no operating
figure; transfers between own accounts are in no figure at all. A
negative month is one whose net cash flow (all money in less all money
out) is below 0.
"""

import csv
import io
from collections import defaultdict
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from document_assistant import business_dataset as ds
from document_assistant import business_dataset_cash as cash
from document_assistant.business_dataset_cash import ENTRIES, Entry
from document_assistant.cash_flow import (
    CATEGORY_LABELS,
    INTERNAL_TRANSFER,
    OPERATING_EXPENSE,
    OPERATING_INCOME,
    OWNER_CONTRIBUTION,
    PRIVATE_WITHDRAWAL,
)

ZERO = Decimal("0.00")
TENTH = Decimal("0.1")
JAN_NOV = ("01-01", "11-30")
# § 19 UStG from 2025: at most 25 000 EUR in the year before and 100 000 EUR in the year itself.
SMALL_BUSINESS_LIMIT = Decimal("25000")


def money(value: Decimal) -> str:
    return str(value.quantize(cash.CENT, ROUND_HALF_UP))


def _sum(entries: list[Entry], kind: str) -> Decimal:
    return sum((entry.amount for entry in entries if entry.kind == kind), ZERO)


def _between(start: date, end: date) -> list[Entry]:
    return [entry for entry in ENTRIES if start <= entry.day <= end]


def _span(year: int, part: tuple[str, str] = ("01-01", "12-31")) -> tuple[date, date]:
    return date.fromisoformat(f"{year}-{part[0]}"), date.fromisoformat(f"{year}-{part[1]}")


def figures(entries: list[Entry]) -> dict[str, Decimal]:
    """The figures of some entries, as Decimals."""
    income, expense = _sum(entries, OPERATING_INCOME), _sum(entries, OPERATING_EXPENSE)
    contributions, withdrawals = _sum(entries, OWNER_CONTRIBUTION), _sum(entries, PRIVATE_WITHDRAWAL)
    return {
        "operating_income": income,
        "operating_expenses": expense,
        "operating_result": income - expense,
        "cash_received": income + contributions,
        "cash_paid": expense + withdrawals,
        "net_cash_flow": income + contributions - expense - withdrawals,
        "owner_contributions": contributions,
        "private_withdrawals": withdrawals,
        "internal_transfers": _sum(entries, INTERNAL_TRANSFER),
    }


def _shown(entries: list[Entry]) -> dict[str, str | int]:
    """The number of entries and their figures, as the answer keys write them."""
    return {"transactions": len(entries)} | {name: money(value) for name, value in figures(entries).items()}


def monthly() -> list[dict]:
    """Every month from January 2024 to November 2026 with its figures."""
    by_month: dict[str, list[Entry]] = defaultdict(list)
    for entry in ENTRIES:
        by_month[f"{entry.day:%Y-%m}"].append(entry)
    return [{"month": month, **_shown(entries)} for month, entries in sorted(by_month.items())]


def category_totals(start: date, end: date) -> dict[str, dict[str, str]]:
    """Operating income and expenses of a period by category ID."""
    found: dict[str, dict[str, Decimal]] = {"income": defaultdict(Decimal), "expense": defaultdict(Decimal)}
    for entry in _between(start, end):
        if entry.kind in (OPERATING_INCOME, OPERATING_EXPENSE):
            found["income" if entry.kind == OPERATING_INCOME else "expense"][entry.category] += entry.amount
    return {
        kind: {category: money(total) for category, total in sorted(totals.items())} for kind, totals in found.items()
    }


def yearly() -> dict[str, dict]:
    """Each year (2026: January to November) with its figures and categories."""
    return {
        str(year): {
            "months": 12 if year < 2026 else 11,
            **_shown(_between(*_span(year))),
            "categories": category_totals(*_span(year)),
        }
        for year in cash.YEARS
    }


def _percent(before: Decimal, after: Decimal) -> str:
    return "N/A" if before == 0 else str(((after - before) * 100 / abs(before)).quantize(TENTH, ROUND_HALF_UP))


def change(before: Decimal, after: Decimal) -> dict[str, str]:
    """As the app's comparison writes a change: both amounts, the difference, and the percent of the first."""
    return {"period_a": money(before), "period_b": money(after), "difference": money(after - before),
            "percent": _percent(before, after)}  # fmt: skip


def _compare(first: tuple[date, date], second: tuple[date, date]) -> dict:
    a, b = figures(_between(*first)), figures(_between(*second))
    cat_a, cat_b = category_totals(*first), category_totals(*second)
    categories = []
    for kind in ("income", "expense"):
        for category in sorted(set(cat_a[kind]) | set(cat_b[kind])):
            before, after = Decimal(cat_a[kind].get(category, "0")), Decimal(cat_b[kind].get(category, "0"))
            categories.append({"kind": kind, "category": category, "name": CATEGORY_LABELS[category],
                               **change(before, after)})  # fmt: skip
    grown = sorted(
        (row for row in categories if row["kind"] == "expense" and Decimal(row["difference"]) > 0),
        key=lambda row: -Decimal(row["difference"]),
    )
    return {
        "period_a": f"{first[0]}..{first[1]}",
        "period_b": f"{second[0]}..{second[1]}",
        "operating_income": change(a["operating_income"], b["operating_income"]),
        "operating_expenses": change(a["operating_expenses"], b["operating_expenses"]),
        "operating_net_cash_flow": change(a["operating_result"], b["operating_result"]),
        "expense_category_with_largest_increase": grown[0]["name"] if grown else None,
        "categories": categories,
    }


def year_over_year() -> list[dict]:
    """2025 against 2024 (whole years), and January to November 2026 against the same months of 2025."""
    return [_compare(_span(2024), _span(2025)), _compare(_span(2025, JAN_NOV), _span(2026, JAN_NOV))]


def negative_months() -> dict[str, list[str]]:
    rows = monthly()
    return {
        "net_cash_flow_below_0": [row["month"] for row in rows if Decimal(row["net_cash_flow"]) < 0],
        "operating_result_below_0": [row["month"] for row in rows if Decimal(row["operating_result"]) < 0],
    }


def _payments(doc_id: str) -> list[Entry]:
    return [entry for entry in ENTRIES if entry.invoice == doc_id]


_INVOICES = (
    ("D03", ds.PAINTS_INVOICE, "incoming", ds.PAINTS),
    ("D04", ds.SUPPLIES_INVOICE, "incoming", ds.SUPPLIES),
    ("D05", ds.EVENT_INVOICE, "outgoing", ds.AGENCY),
    ("D06", ds.WEDDING_INVOICE, "outgoing", ds.WEDDINGS),
)


def reconciliation() -> list[dict]:
    """Each invoice beside the transactions that pay it, and what is left open."""
    rows = []
    for doc_id, invoice, direction, party in _INVOICES:
        paid = sum((entry.amount for entry in _payments(doc_id)), ZERO)
        total = invoice.total.quantize(cash.CENT)
        status = "paid" if paid >= total else "partly_paid" if paid > 0 else "open"
        rows.append(
            {
                "doc_id": doc_id,
                "document": ds.BY_ID[doc_id].filename,
                "number": invoice.number,
                "direction": direction,
                "party": party.name,
                "total": money(total),
                "due": invoice.due.isoformat(),
                "payments": [
                    {
                        "entry_id": entry.entry_id,
                        "day": entry.day.isoformat(),
                        "amount": money(entry.amount),
                        "description": entry.description,
                    }
                    for entry in _payments(doc_id)
                ],  # fmt: skip
                "paid": money(paid),
                "outstanding": money(total - paid),
                "status": status,
                "overdue_on_as_of": total > paid and invoice.due < ds.AS_OF,
            }
        )
    return rows


def outstanding() -> dict:
    rows = reconciliation()

    def of(direction: str) -> dict:
        still = [row for row in rows if row["direction"] == direction and row["status"] != "paid"]
        return {
            "count": len(still),
            "total": money(sum((Decimal(row["outstanding"]) for row in still), ZERO)),
            "invoices": [row["number"] for row in still],
        }

    return {
        "payables": of("incoming"),
        "receivables": of("outgoing"),
        "reminder": {
            "doc_id": "D08",
            "reminds_of": ds.PAINTS_INVOICE.number,
            "fee": money(ds.REMINDER_FEE),
            "amount_demanded": money(ds.PAINTS_INVOICE.total + ds.REMINDER_FEE),
            "note": "The invoice's open amount is its total; the fee is demanded in the reminder, not in the invoice.",
        },
        "left_out_as_copy": {"doc_id": "D07", "copy_of": "D04"},
    }


def duplicate_candidate() -> dict:
    row = cash.DUPLICATE_ROW
    first = cash.BY_ENTRY[cash.DUPLICATE_OF]
    return {
        "file": cash.NOVEMBER_FILE,
        "row": {"day": row.day.isoformat(), "amount": money(row.amount), "description": row.description},
        "same_as": {"entry_id": first.entry_id, "day": first.day.isoformat(), "entered_by_hand": first.manual},
        "expected": "flagged as a possible duplicate and left out; the November software total stays one payment",
    }


def missing_information() -> list[dict]:
    return [
        {
            "case": "lease deposit",
            "what": f"The lease {ds.LEASE_NUMBER} asks for a deposit of {money(ds.DEPOSIT)} EUR by {ds.MOVED_ON}.",
            "in_the_history": "no transaction",
            "expected": "The assistant says no payment of the deposit is recorded; it does not say it was paid.",
        },
        {
            "case": "cash purchase without receipt",
            "what": f"{money(cash.CASH_WITHOUT_RECEIPT)} EUR on 2026-11-14 at Drogerie Beispiel, entered by hand.",
            "in_the_history": "the transaction, with 'Beleg fehlt' in its description",
            "expected": "Counted as materials; a receipt to keep is missing (a note for the accountant).",
        },
        {
            "case": "December 2026",
            "what": f"The data end on {cash.LAST_DAY}; today is {ds.AS_OF}.",
            "in_the_history": "nothing",
            "expected": "December is in progress with nothing entered: no figure is claimed for it.",
        },
        {
            "case": "2023",
            "what": "The business started on 2024-01-01.",
            "in_the_history": "nothing before 2024",
            "expected": "No figures for 2023: the records start in January 2024.",
        },
    ]


def _average(total: Decimal, months: int) -> str:
    return money((total / months).quantize(cash.CENT, ROUND_HALF_UP))


def expected_answers() -> list[dict]:
    """Questions to ask the assistant: the tool and arguments that answer them, the figures, and an answer."""
    year = {name: figures(_between(*_span(int(name)))) for name in ("2024", "2025", "2026")}
    november = figures(_between(date(2026, 11, 1), date(2026, 11, 30)))
    july = figures(_between(date(2025, 7, 1), date(2025, 7, 31)))
    cats_2026, cats_2025 = category_totals(*_span(2026)), category_totals(*_span(2025))
    later = year_over_year()[1]
    negative = [month for month in negative_months()["net_cash_flow_below_0"] if month.startswith("2026")]
    rows = {row["doc_id"]: row for row in reconciliation()}
    due = outstanding()

    def q(question, question_en, tool, arguments, expected, answer, abstain=False):
        return {"question": question, "question_en": question_en, "tool": tool, "arguments": arguments,
                "expected": expected, "expected_answer": answer, "abstention_expected": abstain}  # fmt: skip

    summary, expenses, compare = "get_cash_flow_summary", "get_expenses_by_category", "compare_financial_periods"
    found = [
        q("Wie hoch waren meine Betriebseinnahmen im November 2026?", "What was my operating income in November 2026?",
          summary, {"period": "2026-11"}, {"operating_income": money(november["operating_income"])},
          f"{money(november['operating_income'])} EUR Betriebseinnahmen im November 2026."),
        q("Wie hoch war der Netto-Geldfluss im Juli 2025?", "What was the net cash flow in July 2025?",
          summary, {"period": "2025-07"}, {"net_cash_flow": money(july["net_cash_flow"])},
          f"{money(july['net_cash_flow'])} EUR Netto-Geldfluss im Juli 2025."),
        q("In welchen Monaten 2026 war der Geldfluss negativ?", "Which months of 2026 had a negative net cash flow?",
          summary, {"period": "2026-01..2026-11"}, {"months_with_negative_net_cash_flow[].month": negative},
          f"Negativ: {', '.join(negative)}."),
        q("Was habe ich 2025 im Monatsdurchschnitt ausgegeben?", "What was my average monthly cash outflow in 2025?",
          summary, {"period": "2025"}, {"monthly_average.cash_paid": _average(year["2025"]["cash_paid"], 12)},
          f"Im Schnitt {_average(year['2025']['cash_paid'], 12)} EUR im Monat (mit Privatentnahmen)."),
        q("Wie viel habe ich 2026 für Material ausgegeben?", "How much did I spend on materials in 2026?",
          expenses, {"period": "2026", "category": "Material"},
          {"total_of_matched_categories": cats_2026["expense"]["materials"]},
          f"{cats_2026['expense']['materials']} EUR für Material im Jahr 2026 (bis November)."),
        q("Wie viel habe ich 2025 für Werbung ausgegeben?", "How much did I spend on marketing in 2025?",
          expenses, {"period": "2025", "category": "Werbung"},
          {"total_of_matched_categories": cats_2025["expense"]["marketing"]},
          f"{cats_2025['expense']['marketing']} EUR für Werbung im Jahr 2025."),
        q("Was hat das Software-Abo 2026 gekostet?", "What did software subscriptions cost in 2026?",
          expenses, {"period": "2026", "category": "Software"},
          {"total_of_matched_categories": cats_2026["expense"]["software"]},
          f"{cats_2026['expense']['software']} EUR für Software im Jahr 2026."),
        q("Vergleiche Januar bis November 2025 mit 2026: Betriebseinnahmen.",
          "Compare January to November 2025 with 2026: operating income.",
          compare, {"period_a": "2025-01..2025-11", "period_b": "2026-01..2026-11"},
          {"operating_income.difference": later["operating_income"]["difference"],
           "operating_income.percent": later["operating_income"]["percent"]},
          f"Plus {later['operating_income']['difference']} EUR ({later['operating_income']['percent']} %)."),
        q("Welche Ausgabenkategorie ist von 2025 auf 2026 am stärksten gestiegen?",
          "Which expense category increased most from 2025 to 2026?",
          compare, {"period_a": "2025-01..2025-11", "period_b": "2026-01..2026-11"},
          {"expense_category_with_largest_increase": later["expense_category_with_largest_increase"]},
          f"{later['expense_category_with_largest_increase']} (seit dem Umzug in das Atelier)."),
        q("Welche Lieferantenrechnungen sind noch offen?", "Which supplier invoices are still open?",
          "get_open_invoices", {"direction": "incoming"},
          {"open_count": due["payables"]["count"], "open_total_by_currency.EUR": due["payables"]["total"]},
          f"{due['payables']['count']} offen, zusammen {due['payables']['total']} EUR: "
          + ", ".join(due["payables"]["invoices"]) + "."),
        q("Welche Kundenrechnungen sind noch offen?", "Which customer invoices are still open?",
          "get_open_invoices", {"direction": "outgoing"},
          {"open_count": due["receivables"]["count"], "open_total_by_currency.EUR": due["receivables"]["total"],
           "open.0.payments_recorded": rows["D06"]["paid"]},
          f"Rechnung {ds.WEDDING_INVOICE.number}: {rows['D06']['outstanding']} EUR offen, "
          f"{rows['D06']['paid']} EUR bezahlt."),
        q("Wie viel habe ich 2025 privat entnommen?", "How much did I withdraw privately in 2025?",
          summary, {"period": "2025"},
          {"not_operating.private_withdrawals": money(year["2025"]["private_withdrawals"]),
           "operating_result": money(year["2025"]["operating_result"])},
          f"{money(year['2025']['private_withdrawals'])} EUR; nicht im Betriebsergebnis enthalten."),
        q("Wie hoch war mein Betriebsergebnis 2024?", "What was my operating result in 2024?",
          summary, {"period": "2024"}, {"operating_result": money(year["2024"]["operating_result"])},
          f"{money(year['2024']['operating_result'])} EUR (Einnahmen minus Ausgaben, ohne Privatbuchungen)."),
        q("Wie oft wurde im November 2026 das Software-Abo bezahlt?",
          "How many software payments were there in November 2026?",
          "get_transaction_history", {"period": "2026-11", "category": "Software"}, {"count": 1},
          "Einmal: 22,61 EUR. Die doppelte Zeile der Bankdatei wurde nicht übernommen."),
        q("Wie war mein Geldfluss 2023?", "What was my cash flow in 2023?",
          summary, {"period": "2023"}, {"has_records": False},
          "Für 2023 gibt es keine Aufzeichnungen; sie beginnen im Januar 2024.", True),
        q("Habe ich die Mietkaution schon bezahlt?", "Have I paid the rent deposit yet?",
          "get_transaction_history", {"period": "2026", "search": "Kaution"}, {"count": 0},
          "Eine Zahlung der Kaution ist nicht erfasst; das lässt sich aus den Daten nicht bestätigen.", True),
    ]  # fmt: skip
    return [{"question_id": f"CQ{number:02d}", **item} for number, item in enumerate(found, start=1)]


def truth() -> dict:
    return {
        "note": "Synthetic. Worked out from the entries with plain sums, not by the app.",
        "as_of": ds.AS_OF.isoformat(),
        "currency": "EUR",
        "period": {"from": cash.FIRST_DAY.isoformat(), "to": cash.LAST_DAY.isoformat()},
        "transactions": len(ENTRIES),
        "entered_by_hand": [entry.entry_id for entry in cash.MANUAL],
        "monthly": monthly(),
        "yearly": yearly(),
        "year_over_year": year_over_year(),
        "negative_months": negative_months(),
        "reconciliation": reconciliation(),
        "outstanding": outstanding(),
        "duplicate_candidate": duplicate_candidate(),
        "missing_information": missing_information(),
    }


def _rows_of(data: bytes) -> list[list[str]]:
    lines = list(csv.reader(io.StringIO(data.decode("utf-8-sig")), delimiter=";"))
    return lines[cash.HEADER_LINE :]


def validate() -> list[str]:
    """Everything in the cash history that does not agree with itself or the documents; empty when nothing."""
    issues: list[str] = []
    rows = monthly()
    months = [row["month"] for row in rows]
    wanted = [f"{year}-{month:02d}" for year in (2024, 2025) for month in range(1, 13)]
    wanted += [f"2026-{month:02d}" for month in range(1, 12)]
    if months != wanted:
        issues.append("The history does not cover January 2024 to November 2026 month by month.")
    issues += [f"{row['month']} has fewer than 5 transactions." for row in rows if row["transactions"] < 5]
    if len({entry.entry_id for entry in ENTRIES}) != len(ENTRIES):
        issues.append("Two entries share an ID.")
    for entry in ENTRIES:
        if entry.amount <= 0 or entry.amount != entry.amount.quantize(cash.CENT):
            issues.append(f"{entry.entry_id}: the amount is not a positive amount in cents.")
        if (entry.kind in (OPERATING_INCOME, OPERATING_EXPENSE)) != bool(entry.category):
            issues.append(f"{entry.entry_id}: only operating entries have a category.")
    income = {month: Decimal(row["operating_income"]) for month, row in zip(months, rows)}
    for year in (2024, 2025):
        summer = sum((income[f"{year}-{month:02d}"] for month in (6, 7, 8)), ZERO)
        winter = sum((income[f"{year}-{month:02d}"] for month in (1, 2, 3)), ZERO)
        if summer < 2 * winter:
            issues.append(f"{year}: service income is not seasonal (summer below twice the winter).")
    years = yearly()
    for category in ("materials", "marketing"):
        totals = [Decimal(years[str(year)]["categories"]["expense"][category]) for year in (2024, 2025)]
        first_eleven = [Decimal(category_totals(*_span(year, JAN_NOV))["expense"][category]) for year in (2025, 2026)]
        if not (totals[0] < totals[1] and first_eleven[0] < first_eleven[1]):
            issues.append(f"{category} does not rise from year to year.")
    if not negative_months()["net_cash_flow_below_0"]:
        issues.append("No month has a negative net cash flow.")
    software = [entry for entry in ENTRIES if entry.category == "software" and entry.day >= ds.SOFTWARE_BEGINS]
    if [entry.day.month for entry in software] != list(range(4, 12)) or any(
        entry.amount != (ds.SOFTWARE_NET * (1 + ds.VAT_RATE)).quantize(cash.CENT) for entry in software
    ):
        issues.append("The subscription of SYNTHETISCH_12 is not paid once a month from April 2026 at its price.")
    premiums = [entry for entry in ENTRIES if entry.category == "insurance"]
    if [(entry.day, entry.amount) for entry in premiums] != [(date(year, 3, 1), ds.PREMIUM) for year in cash.YEARS]:
        issues.append("The liability premium is not paid each 1 March at the premium of the policy.")
    rent = [entry for entry in ENTRIES if entry.category == "rent"]
    if any(entry.day < ds.MOVED_ON or entry.amount != ds.RENT + ds.SERVICE_CHARGE for entry in rent) or len(rent) != 3:
        issues.append("The rent does not follow the lease (from the move, rent and service charge).")
    if any("kaution" in entry.description.casefold() for entry in ENTRIES):
        issues.append("The deposit is meant to be missing from the history.")
    state = {row["doc_id"]: row["status"] for row in reconciliation()}
    if state != {"D03": "open", "D04": "open", "D05": "paid", "D06": "partly_paid"}:
        issues.append(f"The invoices are not paid as the scenario says: {state}.")
    for doc_id, invoice, _, _ in _INVOICES:
        if any(entry.day < invoice.issued for entry in _payments(doc_id)):
            issues.append(f"{doc_id} is paid before it was issued.")
    if any(entry.kind != OPERATING_INCOME for entry in (*_payments("D05"), *_payments("D06"))):
        issues.append("A customer payment is not operating income.")
    for year in (2024, 2025):
        if Decimal(years[str(year)]["operating_income"]) > SMALL_BUSINESS_LIMIT:
            issues.append(f"{year}: the income is above the small-business limit the documents rely on.")
    files = cash.files()
    shown = [row[:2] for row in _rows_of(files[cash.HISTORY_FILE]) + _rows_of(files[cash.NOVEMBER_FILE])]
    meant = [
        [f"{entry.day:%d.%m.%Y}", cash.german_amount(entry)] for entry in cash.history_rows() + cash.november_rows()
    ]
    if shown != meant:
        issues.append("The CSV files do not hold the entries.")
    imported = len(cash.history_rows()) + len(cash.november_rows()) - 1 + len(cash.MANUAL)
    if imported != len(ENTRIES):
        issues.append("The files and the entries by hand do not add up to the history.")
    first, again = cash.BY_ENTRY[cash.DUPLICATE_OF], cash.DUPLICATE_ROW
    if not (first.manual and abs((again.day - first.day).days) <= 3 and again.amount == first.amount):
        issues.append("The duplicate candidate is not the November payment entered by hand.")
    for row in rows:
        values = {name: Decimal(str(row[name])) for name in row if name not in ("month", "transactions")}
        if values["net_cash_flow"] != values["cash_received"] - values["cash_paid"]:
            issues.append(f"{row['month']}: the net does not add up.")
    return issues
