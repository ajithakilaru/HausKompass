"""Load the cash history of the business test dataset into HausKompass Business and compare with the answer keys.

In a temporary folder, as a person would: the invoices are uploaded, the
history CSV is imported, three entries of November are entered by hand,
the November CSV is imported (its duplicate row is flagged and left out),
the two supplier invoices are marked open, and the two customer payments
are linked to their invoices. Then the dashboard, the charts' data, the
year comparison, the report export, and the six cash flow tools of the
assistant are compared with business_dataset_cash_truth.py.

No model is asked and nothing leaves the computer. The tools are called
as the model would call them, with the arguments of each expected answer;
the wording of a model's reply is not evaluated here (see the end-to-end
tests for a scripted reply that goes through the answer checks).
"""

import io
import json
import os
import tempfile
import zipfile
from datetime import date
from decimal import Decimal
from pathlib import Path
from unittest import mock

from document_assistant import business_dataset as ds
from document_assistant import business_dataset_cash as cash
from document_assistant import business_dataset_cash_truth as truth
from document_assistant import document_store
from document_assistant.app_log import LOG_VARIABLE
from document_assistant.business_intake import add_to_inbox
from document_assistant.business_profile import save_profile
from document_assistant.cash_flow import CashFlowError, add_transaction
from document_assistant.cash_flow_assistant_tools import build_cash_flow_tools
from document_assistant.cash_flow_charts import monthly_frame, net_frame
from document_assistant.cash_flow_csv import read_csv, suggest_mapping
from document_assistant.cash_flow_dashboard import DashboardFilter, build_cash_flow_dashboard
from document_assistant.cash_flow_import import DUPLICATE, READY, Choices, ImportOptions, commit_import, preview_import
from document_assistant.cash_flow_queries import Filter, find_transactions
from document_assistant.cash_flow_reports import ReportPeriod, report_bundle, year_period
from document_assistant.database import KEY_VARIABLE, generate_key
from document_assistant.document_store import WorkspaceAccessError
from document_assistant.invoice_payments import record_payment
from document_assistant.invoices import OPEN, PAID, PARTLY_PAID, list_invoices, set_payment_status
from document_assistant.pii_masking import PiiMasker
from document_assistant.workspaces import create_business_workspace

_USER = "business-dataset|cash-check"
_OTHER = "business-dataset|someone-else"
_INVOICE_DOCUMENTS = ("D03", "D04", "D05", "D06", "D07", "D08")
OPTIONS = ImportOptions(header_line=cash.HEADER_LINE)


def _row(area: str, check: str, expected: object, found: object) -> dict:
    return {"area": area, "check": check, "expected": expected, "found": found, "agrees": expected == found}


def value_at(result: object, path: str) -> object:
    """A value of a tool's result by a dotted path; 'name[].key' is the key of every item of a list."""
    head, _, rest = path.partition(".")
    if head.endswith("[]"):
        items = result.get(head[:-2], []) if isinstance(result, dict) else []
        return [value_at(item, rest) for item in items]
    if isinstance(result, list):
        found: object = result[int(head)] if head.isdigit() and int(head) < len(result) else None
    else:
        found = result.get(head) if isinstance(result, dict) else None
    return value_at(found, rest) if rest and found is not None else found


def import_file(name: str) -> tuple[list[str], object]:
    """Preview and import one file of the dataset as a person confirms it: (statuses of the rows, the batch)."""
    file = read_csv(cash.files()[name], name)
    mapping = suggest_mapping(file.headers(cash.HEADER_LINE))
    preview = preview_import(file, mapping, OPTIONS, Choices())
    statuses = [row.status for row in preview.rows]
    return statuses, commit_import(file, mapping, OPTIONS, Choices(), preview.token, True)


def load_scenario() -> dict:
    """Put the documents and the cash history into the open business workspace. What happened on the way."""
    profile = ds.profile()
    save_profile(profile)
    app_ids = {}
    for doc_id in _INVOICE_DOCUMENTS:
        document = ds.BY_ID[doc_id]
        app_ids[doc_id] = add_to_inbox(document.filename, ds.file_bytes(document), profile).document.document_id
    history_statuses, history = import_file(cash.HISTORY_FILE)
    manual = [add_transaction(cash.manual_entries(entry)).transaction_id for entry in cash.MANUAL]
    november_statuses, november = import_file(cash.NOVEMBER_FILE)
    for doc_id in ("D03", "D04"):
        set_payment_status(app_ids[doc_id], OPEN, True, note="Not paid yet (test dataset).")
    saved = find_transactions(Filter())
    linked = {}
    for doc_id in ("D05", "D06"):
        [payment] = [entry for entry in cash.ENTRIES if entry.invoice == doc_id]
        [transaction] = [found for found in saved if found.description == payment.description]
        record_payment(app_ids[doc_id], str(payment.amount), payment.day.isoformat(), True,
                       transaction_id=transaction.transaction_id)  # fmt: skip
        linked[doc_id] = transaction.transaction_id
    return {
        "app_ids": app_ids,
        "history": (history_statuses, history),
        "november": (november_statuses, november),
        "manual": manual,
        "linked": linked,
    }


def _month_rows(loaded: dict) -> list[dict]:
    rows = []
    history_statuses, history = loaded["history"]
    rows.append(_row("import", "history file: every row ready", [READY] * len(cash.history_rows()), history_statuses))
    rows.append(_row("import", "history file: rows imported", len(cash.history_rows()), history.imported))
    november_statuses, november = loaded["november"]
    flagged = [number for number, status in enumerate(november_statuses) if status == DUPLICATE]
    wanted = [cash.november_rows().index(cash.DUPLICATE_ROW)]
    rows.append(_row("duplicates", "November file: only the duplicate row is flagged", wanted, flagged))
    rows.append(
        _row(
            "duplicates",
            "November file: imported, left out",
            [len(cash.november_rows()) - 1, 1],
            [november.imported, november.left_out],
        )  # fmt: skip
    )
    rows.append(_row("manual entries", "entered by hand", len(cash.MANUAL), len(loaded["manual"])))
    rows.append(_row("history", "transactions in the workspace", len(cash.ENTRIES), len(find_transactions(Filter()))))

    dashboard = build_cash_flow_dashboard(DashboardFilter(cash.FIRST_DAY, cash.LAST_DAY), ds.AS_OF)
    found = {
        f"{flow.month:%Y-%m}": {
            "transactions": flow.count,
            "operating_income": str(flow.operating_income),
            "operating_expenses": str(flow.operating_expense),
            "cash_received": str(flow.received),
            "cash_paid": str(flow.paid),
            "net_cash_flow": str(flow.net),
        }
        for flow in dashboard.months
    }
    for month in truth.monthly():
        wanted_month = {name: month[name] for name in found.get(month["month"], month) if name in month}
        wanted_month.pop("month", None)
        rows.append(_row("monthly", f"{month['month']} figures", wanted_month, found.get(month["month"])))

    bars, net = monthly_frame(dashboard), net_frame(dashboard)
    expected_months = len(truth.monthly())
    rows.append(_row("charts", "bar chart: two series a month", 2 * expected_months, len(bars)))
    last = truth.monthly()
    running = sum((Decimal(month["net_cash_flow"]) for month in last), Decimal(0))
    rows.append(
        _row("charts", "net line: months and cumulative net at the end",
             [expected_months, float(running)], [len(net), float(net["Cumulative"].iloc[-1]) if len(net) else None])
    )  # fmt: skip
    return rows


def _year_rows() -> list[dict]:
    rows = []
    for year, values in truth.yearly().items():
        end = date(int(year), 12, 31) if int(year) < 2026 else cash.LAST_DAY
        dashboard = build_cash_flow_dashboard(DashboardFilter(date(int(year), 1, 1), end), ds.AS_OF)
        found = {
            "income": {row.category_id: str(row.total) for row in dashboard.income_categories if row.total},
            "expense": {row.category_id: str(row.total) for row in dashboard.expense_categories if row.total},
        }
        rows.append(_row("categories", f"{year} category totals", values["categories"], found))
        rows.append(
            _row(
                "yearly",
                f"{year} operating income, expenses",
                [values["operating_income"], values["operating_expenses"]],
                [str(dashboard.operating_income), str(dashboard.operating_expense)],
            )  # fmt: skip
        )
    return rows


def _manifest(bundle: bytes) -> dict:
    with zipfile.ZipFile(io.BytesIO(bundle)) as opened:
        return json.loads(opened.read(next(name for name in opened.namelist() if "documents-manifest" in name)))


def _report_rows() -> list[dict]:
    period = year_period(2025, ds.AS_OF)
    first, second = report_bundle(period), report_bundle(period)
    with zipfile.ZipFile(io.BytesIO(first)) as bundle:
        names = bundle.namelist()
    listed = _manifest(first)["transactions"]
    income = sum((Decimal(entry["amount"]) for entry in listed if entry["type"] == "operating_income"), Decimal(0))
    expected = truth.yearly()["2025"]
    before = ReportPeriod(date(2023, 1, 1), date(2023, 12, 31), ds.AS_OF)
    try:
        nothing = not _manifest(report_bundle(before, with_pdf=False))["transactions"]
    except CashFlowError:
        nothing = True
    return [
        _row("report export", "the same data give the same ZIP, byte for byte", True, first == second),
        _row("report export", "files in the 2025 ZIP: README, 4 CSV, manifest, 2 PDF", 8, len(names)),
        _row("report export", "2025 transactions in the manifest", expected["transactions"], len(listed)),
        _row("report export", "2025 operating income from the manifest", expected["operating_income"], str(income)),
        _row("report export", "2023 (before the records): no transactions exported", True, nothing),
    ]


def _invoice_rows(loaded: dict) -> list[dict]:
    invoices = {invoice.document_id: invoice for invoice in list_invoices()}
    status_of = {"open": OPEN, "paid": PAID, "partly_paid": PARTLY_PAID}
    rows = []
    for row in truth.reconciliation():
        invoice = invoices.get(loaded["app_ids"][row["doc_id"]])
        part = row["paid"] if row["status"] == "partly_paid" else ""
        rows.append(
            _row(
                "reconciliation",
                f"{row['doc_id']} {row['number']}: payment status and part paid",
                [status_of[row["status"]], part],
                [invoice.payment_status, invoice.paid_amount] if invoice else None,
            )  # fmt: skip
        )
    return rows


def _tool_rows() -> list[dict]:
    tools = {found.name: found for found in build_cash_flow_tools(PiiMasker(), ds.AS_OF)}
    rows = []
    for answer in truth.expected_answers():
        try:
            result = json.loads(tools[answer["tool"]].invoke(answer["arguments"]))
            found = {path: value_at(result, path) for path in answer["expected"]}
        except (ValueError, CashFlowError) as error:
            found = {"error": str(error)}
        rows.append(
            _row("assistant tools", f"{answer['question_id']} {answer['question_en']}", answer["expected"], found)
        )
    return rows


def _isolation_rows(workspace: list[str | None], user: list[str]) -> list[dict]:
    rows = []
    business = workspace[0]
    workspace[0] = None
    try:
        build_cash_flow_tools(PiiMasker(), ds.AS_OF)
        rows.append(_row("isolation", "personal workspace: cash flow tools refused", True, False))
    except CashFlowError:
        rows.append(_row("isolation", "personal workspace: cash flow tools refused", True, True))
    user[0], workspace[0] = _OTHER, business
    try:
        find_transactions(Filter())
        refused = False
    except WorkspaceAccessError:
        refused = True
    rows.append(_row("isolation", "another account: the business transactions refused", True, refused))
    user[0], workspace[0] = _USER, create_business_workspace(_USER, "Zweites Studio (Test)").workspace_id
    rows.append(_row("isolation", "a second business workspace starts empty", 0, len(find_transactions(Filter()))))
    workspace[0] = business
    return rows


def app_cash_check() -> list[dict]:
    """What HausKompass Business shows for the cash history, beside what the answer keys expect."""
    environment = {KEY_VARIABLE: os.environ.get(KEY_VARIABLE) or generate_key(), LOG_VARIABLE: "0"}
    workspace: list[str | None] = [None]
    user = [_USER]
    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder,
        mock.patch.dict(os.environ, environment),
        mock.patch.object(document_store, "USERS_DIRECTORY", Path(folder) / "users"),
        mock.patch.object(document_store, "_user_id_provider", lambda: user[0]),
        mock.patch.object(document_store, "_workspace_provider", lambda: workspace[0]),
    ):
        workspace[0] = create_business_workspace(_USER, ds.BUSINESS).workspace_id
        loaded = load_scenario()
        return [
            *_month_rows(loaded),
            *_year_rows(),
            *_invoice_rows(loaded),
            *_tool_rows(),
            *_report_rows(),
            *_isolation_rows(workspace, user),
        ]
