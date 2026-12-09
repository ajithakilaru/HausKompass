"""The Cash flow page of a business workspace: enter, change, and look at transactions.

Everything shown is counted in code from the transactions of the open
workspace (cash_flow.py, cash_flow_queries.py); nothing here asks the AI
model anything. A transfer between the business's own accounts is shown
and is in no sum of income or expenses.
"""

from datetime import date

import streamlit as st

from document_assistant import database
from document_assistant.cash_flow import (
    ACCOUNT_LABELS,
    CHANGE_LABELS,
    DEFAULT_CURRENCY,
    FIELD_LABELS,
    INTERNAL_TRANSFER,
    KIND_OF,
    LONGEST_DESCRIPTION,
    LONGEST_NAME,
    LONGEST_NOTE,
    OPERATING_EXPENSE,
    PAYMENT_METHOD_LABELS,
    RECONCILIATION_LABELS,
    SIGNS,
    TRANSFER_LABELS,
    TYPE_LABELS,
    UNRECONCILED,
    CashFlowError,
    Transaction,
    add_transaction,
    delete_transaction,
    restore_transaction,
    transaction_history,
    update_transaction,
)
from document_assistant.cash_flow_comparison_ui import render_year_comparison
from document_assistant.cash_flow_dashboard_ui import render_cash_flow_dashboard
from document_assistant.cash_flow_import_ui import render_import
from document_assistant.cash_flow_opening import opening_balance, set_opening_balance
from document_assistant.cash_flow_plan_ui import (
    MESSAGE_KEY,
    PROBLEMS_KEY,
    category_label,
    category_options,
    render_categories,
    render_planning,
)
from document_assistant.cash_flow_queries import (
    DEFAULT_SORT,
    SORT_LABELS,
    Filter,
    account_balances,
    balance_on,
    find_transactions,
    list_transactions,
    totals,
    transfers_without_direction,
)
from document_assistant.cash_flow_reports_ui import render_reports
from document_assistant.document_store import DocumentRecord, list_documents
from document_assistant.i18n import t
from document_assistant.invoices import Invoice, list_invoices, money

ALL = "all"
NEW = "new"
PAGE_SIZE = 10
EDITING_KEY = "cash_flow_editing"
# In English; translated where it is shown.
NOT_BOOKKEEPING = (
    "A record of the money that came in and went out, as you entered it. It is "
    "not bookkeeping, not an Einnahmenüberschussrechnung, and not tax advice."
)


def _key(target: object, name: str) -> str:
    return f"cash_{target}_{name}"


def shown_amount(transaction: Transaction) -> str:
    """The amount with what it does to the balance: + came in, − went out, ↔ moved inside the business."""
    mark = {1: "+", -1: "−", 0: "↔"}[SIGNS[transaction.transaction_type]]
    return f"{mark} {money(transaction.amount, transaction.currency)}"


def _plain(amount: object) -> str:
    """An amount as it is typed into a field: 1.234,56."""
    return money(amount).removesuffix(" EUR")  # type: ignore[arg-type]


def _fail(target: object, error: CashFlowError) -> None:
    st.session_state[PROBLEMS_KEY] = (str(target), error.problems)


def _save(target: object, category_key: str) -> None:
    """Save the entry form: a new transaction, or the changes of the one that is edited."""
    state = st.session_state
    entries: dict[str, object] = {name: state.get(_key(target, name), "") for name in FIELD_LABELS}
    entries["category"] = state.get(category_key, "")
    note = state.get(_key(target, "note"), "")
    try:
        if target == NEW:
            add_transaction(entries, note)
            state[MESSAGE_KEY] = t("The transaction was saved.")
        else:
            changed = update_transaction(int(str(target)), entries, note)
            state[MESSAGE_KEY] = t("The changes were saved.") if changed else t("Nothing was changed.")
    except (CashFlowError, database.Error) as error:
        if not isinstance(error, CashFlowError):
            state[PROBLEMS_KEY] = (str(target), {"": str(error)})
            return
        _fail(target, error)
        return
    state.pop(PROBLEMS_KEY, None)
    state[EDITING_KEY] = None
    # An empty form for the next entry.
    for key in [key for key in state if str(key).startswith(_key(target, ""))]:
        del state[key]


def _set_deleted(transaction_id: int, deleted: bool) -> None:
    try:
        if deleted:
            delete_transaction(transaction_id)
            message = t("The transaction was deleted. Tick “Show deleted transactions” to restore it.")
        else:
            restore_transaction(transaction_id)
            message = t("The transaction was restored.")
    except (CashFlowError, database.Error) as error:
        message = t(str(error)) if isinstance(error, CashFlowError) else str(error)
    st.session_state[MESSAGE_KEY] = message
    if st.session_state.get(EDITING_KEY) == transaction_id:
        st.session_state[EDITING_KEY] = None


def _edit(transaction_id: int | None) -> None:
    st.session_state[EDITING_KEY] = transaction_id
    st.session_state.pop(PROBLEMS_KEY, None)


def _opening_key(account: str, name: str) -> str:
    """A key of each account for the fields of the opening balance, so each shows its own."""
    return f"cash_opening_{name}_{account or ALL}"


def _save_opening() -> None:
    state = st.session_state
    account = state.get("cash_opening_account", "")
    try:
        set_opening_balance(
            state.get(_opening_key(account, "date")),
            state.get(_opening_key(account, "amount"), ""),
            state.get(_opening_key(account, "currency"), DEFAULT_CURRENCY),
            state.get(_opening_key(account, "note"), ""),
            account=account,
        )
    except CashFlowError as error:
        _fail("opening", error)
        return
    state.pop(PROBLEMS_KEY, None)
    state[MESSAGE_KEY] = t("The opening balance was saved.")


def _render_problems(target: object) -> None:
    about, problems = st.session_state.get(PROBLEMS_KEY, ("", {}))
    if about != str(target):
        return
    for name, problem in problems.items():
        label = FIELD_LABELS.get(name) or {"balance_date": "Date", "note": "Note (optional)"}.get(name, "")
        st.error(f"{t(label)}: {t(problem)}" if label else t(problem), icon=":material/error:")


def _choice(
    label: str, options: dict[str, str], key: str, current: str = "", empty: str = "", translate: bool = True
) -> None:
    """A selectbox of labelled options; with empty, a first option that chooses none.

    label and empty are shown as given; the labels of the options are translated unless they are names.
    """
    values = [*([""] if empty else []), *options]
    st.selectbox(
        label,
        values,
        index=values.index(current) if current in values else 0,
        format_func=lambda value: (t(options[value]) if translate else options[value]) if value else empty,
        key=key,
    )


def _invoice_name(invoice: Invoice) -> str:
    parts = [invoice.value("number"), invoice.value("supplier"), invoice.filename]
    return " · ".join(part for part in parts if part)


def _render_form(
    target: object, editing: Transaction | None, invoices: list[Invoice], documents: list[DocumentRecord], today: date
) -> None:
    """The fields of a transaction. The categories offered follow the type chosen."""
    first, second, third = st.columns(3)
    with first:
        st.date_input(
            t("Date"),
            value=editing.transaction_date if editing else today,
            format="DD.MM.YYYY",
            key=_key(target, "transaction_date"),
        )
    with second:
        _choice(
            t("Type"),
            TYPE_LABELS,
            _key(target, "transaction_type"),
            editing.transaction_type if editing else OPERATING_EXPENSE,
        )
    kind = st.session_state[_key(target, "transaction_type")]
    # A key of its own for each type, so a category of another type is never kept.
    category_key = _key(target, f"category_{kind}")
    with third:
        if kind in KIND_OF:
            current = editing.category if editing else ""
            _choice(t("Category"), category_options(KIND_OF[kind], current), category_key, current, translate=False)
        elif kind == INTERNAL_TRANSFER:
            _choice(
                t("Transfer direction"),
                TRANSFER_LABELS,
                _key(target, "transfer_direction"),
                editing.transfer_direction if editing else "",
                empty=t("Not stated"),
            )
            st.caption(t("Into or out of the account below. Of both accounts together, a transfer changes nothing."))
        else:
            st.caption(t("This type has no category and is neither income nor an expense."))
    first, second, third, fourth = st.columns(4)
    first.text_input(
        t("Amount"),
        value=_plain(editing.amount) if editing else "",
        key=_key(target, "amount"),
        placeholder="1.234,56",
        help=t("Always above 0. The type says whether the money came in or went out."),
    )
    second.text_input(
        t("Currency"),
        value=editing.currency if editing else DEFAULT_CURRENCY,
        key=_key(target, "currency"),
        max_chars=3,
    )
    with third:
        _choice(
            t("Payment method"),
            PAYMENT_METHOD_LABELS,
            _key(target, "payment_method"),
            editing.payment_method if editing else "",
            empty=t("Not stated"),
        )
    with fourth:
        _choice(
            t("Account"),
            ACCOUNT_LABELS,
            _key(target, "account"),
            editing.account if editing else "",
            empty=t("By the payment method"),
        )
    first, second = st.columns(2)
    first.text_input(
        t("Counterparty"),
        value=editing.counterparty if editing else "",
        key=_key(target, "counterparty"),
        max_chars=LONGEST_NAME,
    )
    second.text_input(
        t("Description"),
        value=editing.description if editing else "",
        key=_key(target, "description"),
        max_chars=LONGEST_DESCRIPTION,
    )
    first, second, third = st.columns(3)
    with first:
        _choice(
            t("Invoice"),
            {invoice.document_id: _invoice_name(invoice) for invoice in invoices},
            _key(target, "invoice_id"),
            editing.invoice_id if editing else "",
            empty=t("No invoice"),
            translate=False,
        )
    with second:
        _choice(
            t("Document"),
            {document.document_id: document.filename for document in documents},
            _key(target, "document_id"),
            editing.document_id if editing else "",
            empty=t("No document"),
            translate=False,
        )
    with third:
        _choice(
            t("Reconciliation"),
            RECONCILIATION_LABELS,
            _key(target, "reconciliation_status"),
            editing.reconciliation_status if editing else UNRECONCILED,
        )
    st.text_input(t("Note (optional)"), key=_key(target, "note"), max_chars=LONGEST_NOTE)
    _render_problems(target)
    save, cancel, _ = st.columns([1, 1, 4])
    save.button(
        t("Save changes") if editing else t("Save transaction"),
        key=_key(target, "save"),
        on_click=_save,
        args=(target, category_key),
        type="primary",
        icon=":material/save:",
    )
    if editing:
        cancel.button(t("Cancel"), key=_key(target, "cancel"), on_click=_edit, args=(None,))


def _render_history(transaction: Transaction) -> None:
    with st.expander(t("History of this transaction")):
        for change in transaction_history(transaction.transaction_id):
            what = CHANGE_LABELS.get(change.change) or FIELD_LABELS.get(change.change, change.change)
            parts = [f"{change.changed_at[:16].replace('T', ' ')} · **{t(what)}**"]
            if change.change in FIELD_LABELS:
                parts.append(f"{change.old_value or '–'} → {change.new_value or '–'}")
            if change.note:
                parts.append(change.note)
            st.markdown(" · ".join(parts))


def _render_summary(transactions: list[Transaction], today: date) -> None:
    found = totals(transactions)
    balance = balance_on(today)
    # These are all-time figures; the Overview tab below has a period of its own.
    first_day = min(transaction.transaction_date for transaction in transactions)
    st.caption(
        t(
            "All your transactions, {start} – {end}. The Overview below shows the period you choose there.",
            start=f"{first_day:%d.%m.%Y}",
            end=f"{max(today, first_day):%d.%m.%Y}",
        )
    )
    for currency, sums in found.items():
        first, second, third, fourth = st.columns(4)
        first.metric(t("Operating income"), money(sums.operating_income, currency))
        second.metric(t("Operating expenses"), money(sums.operating_expense, currency))
        third.metric(t("Operating result"), money(sums.operating_result, currency))
        if balance is not None and balance.opening.currency == currency:
            fourth.metric(
                t("Balance"),
                money(balance.amount, currency),
                help=t(
                    "The opening balance of {date} with every transaction since. Internal transfers change nothing.",
                    date=f"{balance.opening.balance_date:%d.%m.%Y}",
                ),
            )
        st.caption(
            t(
                "Not counted as income or expenses: owner contributions {contributions}, "
                "private withdrawals {withdrawals}, loan receipts {receipts}, loan repayments {repayments}, "
                "internal transfers {transfers}.",
                contributions=money(sums.owner_contributions, currency),
                withdrawals=money(sums.private_withdrawals, currency),
                receipts=money(sums.loan_receipts, currency),
                repayments=money(sums.loan_repayments, currency),
                transfers=money(sums.internal_transfers, currency),
            )
        )
        if sums.deposits_paid or sums.deposits_returned:
            st.caption(
                t(
                    "Deposits paid {paid} and returned {returned}: they change the balance, but are no expense "
                    "and no income.",
                    paid=money(sums.deposits_paid, currency),
                    returned=money(sums.deposits_returned, currency),
                )
            )
    if balance is None:
        st.caption(t("Set an opening balance below to see the balance."))
    _render_account_balances(transactions, today)


def _render_account_balances(transactions: list[Transaction], today: date) -> None:
    """The balance of the bank account and of the cash box, where each has an opening balance of its own."""
    balances = account_balances(today)
    if balances:
        for column, (account, balance) in zip(st.columns(len(ACCOUNT_LABELS)), balances.items(), strict=False):
            column.metric(
                t(ACCOUNT_LABELS[account]),
                money(balance.amount, balance.opening.currency),
                help=t(
                    "The opening balance of this account of {date} with its transactions since. A transaction "
                    "without an account counts on the cash box when it was paid in cash, else on the bank account.",
                    date=f"{balance.opening.balance_date:%d.%m.%Y}",
                ),
            )
    unknown = transfers_without_direction(transactions)
    if unknown:
        st.caption(
            t(
                "{count} internal transfer(s) do not say whether the money went into the account or out of it: "
                "they change no account balance. Edit them and choose the transfer direction.",
                count=unknown,
            )
        )


def _render_opening(today: date) -> None:
    with st.expander(t("Opening balance")):
        _choice(
            t("Account"),
            ACCOUNT_LABELS,
            "cash_opening_account",
            empty=t("All accounts together"),
        )
        account = st.session_state.get("cash_opening_account", "")
        opening = opening_balance(account=account)
        if opening:
            st.markdown(
                t(
                    "{amount} at the start of {date}.",
                    amount=money(opening.amount, opening.currency),
                    date=f"{opening.balance_date:%d.%m.%Y}",
                )
            )
        st.caption(
            t(
                "What the business had at the start of a day. Transactions from that day on are added "
                "to it; earlier ones are in it already. The amount may be below 0. Set one for the bank "
                "account and one for the cash box to see the balance of each."
            )
        )
        first, second, third = st.columns(3)
        first.date_input(
            t("Date"),
            value=opening.balance_date if opening else today,
            format="DD.MM.YYYY",
            key=_opening_key(account, "date"),
        )
        second.text_input(
            t("Amount"),
            value=_plain(opening.amount) if opening else "",
            key=_opening_key(account, "amount"),
            placeholder="1.234,56",
        )
        third.text_input(
            t("Currency"),
            value=opening.currency if opening else DEFAULT_CURRENCY,
            key=_opening_key(account, "currency"),
            max_chars=3,
        )
        st.text_input(t("Note (optional)"), key=_opening_key(account, "note"), max_chars=LONGEST_NOTE)
        _render_problems("opening")
        st.button(t("Save opening balance"), key="cash_opening_save", on_click=_save_opening, icon=":material/save:")


def _filter() -> tuple[Filter, str, bool]:
    first, second, third, fourth = st.columns(4)
    kind = first.selectbox(
        t("Type"),
        [ALL, *TYPE_LABELS],
        format_func=lambda value: t("All types") if value == ALL else t(TYPE_LABELS[value]),
        key="cash_filter_type",
    )
    start = second.date_input(t("From"), value=None, format="DD.MM.YYYY", key="cash_filter_from")
    end = third.date_input(t("To"), value=None, format="DD.MM.YYYY", key="cash_filter_to")
    text = fourth.text_input(t("Search"), key="cash_filter_text", placeholder=t("Counterparty or description"))
    first, second, third = st.columns([1, 1, 2], vertical_alignment="bottom")
    sort_by = first.selectbox(
        t("Sort by"), list(SORT_LABELS), format_func=lambda value: t(SORT_LABELS[value]), key="cash_sort"
    )
    descending = second.toggle(t("Largest or latest first"), value=True, key="cash_descending")
    deleted = third.toggle(t("Show deleted transactions"), key="cash_show_deleted")
    wanted = Filter(
        date_from=start if isinstance(start, date) else None,
        date_to=end if isinstance(end, date) else None,
        types=() if kind == ALL else (kind,),
        text=text,
        only_deleted=deleted,
    )
    return wanted, sort_by or DEFAULT_SORT, descending


def _render_row(transaction: Transaction) -> None:
    with st.container(border=True):
        text, edit, remove = st.columns([6, 1, 1], vertical_alignment="center")
        parts = [
            f"**{transaction.transaction_date:%d.%m.%Y}**",
            t(TYPE_LABELS[transaction.transaction_type]),
            f"**{shown_amount(transaction)}**",
        ]
        if transaction.category:
            parts.append(category_label(transaction.category_label))
        if transaction.counterparty:
            parts.append(transaction.counterparty)
        text.markdown(" · ".join(parts))
        details = [
            transaction.description,
            t(PAYMENT_METHOD_LABELS[transaction.payment_method]) if transaction.payment_method else "",
            t(ACCOUNT_LABELS[transaction.account]) if transaction.account else "",
            t(TRANSFER_LABELS[transaction.transfer_direction]) if transaction.transfer_direction else "",
            t(RECONCILIATION_LABELS[transaction.reconciliation_status]),
            transaction.invoice_name,
            transaction.document_name,
        ]
        text.caption(" · ".join(detail for detail in details if detail))
        identifier = transaction.transaction_id
        if transaction.deleted:
            remove.button(
                t("Restore"), key=f"cash_restore_{identifier}", on_click=_set_deleted, args=(identifier, False)
            )
            return
        edit.button(t("Edit"), key=f"cash_edit_{identifier}", on_click=_edit, args=(identifier,))
        remove.button(t("Delete"), key=f"cash_delete_{identifier}", on_click=_set_deleted, args=(identifier, True))


def _render_list() -> None:
    st.subheader(t("Transactions"), anchor=False)
    wanted, sort_by, descending = _filter()
    number = int(st.session_state.get("cash_page", 1))
    shown = list_transactions(wanted, sort_by, descending, number, PAGE_SIZE)
    # A filter can leave fewer pages than the one that was open.
    st.session_state["cash_page"] = shown.page
    st.caption(
        t(
            "{total} transaction(s) · page {page} of {pages}",
            total=shown.total,
            page=shown.page,
            pages=shown.pages,
        )
    )
    for transaction in shown.items:
        _render_row(transaction)
    if shown.pages > 1:
        st.number_input(t("Page"), min_value=1, max_value=shown.pages, step=1, key="cash_page")


def render_cash_flow_page(today: date | None = None) -> None:
    today = today or date.today()
    # Wide, so the tables and the figures side by side fit without being cut off.
    st.set_page_config(layout="wide")
    st.title(t("Cash flow"))
    st.caption(t(NOT_BOOKKEEPING))
    try:
        transactions = find_transactions()
        invoices = list_invoices()
        documents = list_documents()
    except database.Error as error:
        st.error(t("Could not read your data: {error}", error=error))
        return
    message = st.session_state.pop(MESSAGE_KEY, "")
    if message:
        st.success(message, icon=":material/check:")
    editing_id = st.session_state.get(EDITING_KEY)
    editing = next((found for found in transactions if found.transaction_id == editing_id), None)
    if editing is not None:
        st.subheader(t("Edit transaction"), anchor=False)
        _render_form(editing.transaction_id, editing, invoices, documents, today)
        _render_history(editing)
        return
    if transactions:
        _render_summary(transactions, today)
    else:
        st.info(t("No transactions yet. Enter the first one below."), icon=":material/account_balance_wallet:")
    overview, actual, planned, categories, years, imports, reports = st.tabs(
        [
            t("Overview"),
            t("Transactions"),
            t("Planned and recurring"),
            t("Categories"),
            t("Year over year"),
            t("Import"),
            t("Reports"),
        ]
    )
    with overview:
        render_cash_flow_dashboard(today)
    with actual:
        _render_opening(today)
        problems = st.session_state.get(PROBLEMS_KEY, ("",))[0]
        with st.expander(t("Add a transaction"), expanded=not transactions or problems == NEW):
            _render_form(NEW, None, invoices, documents, today)
        _render_list()
    with planned:
        render_planning(today)
    with categories:
        render_categories(transactions)
    with years:
        render_year_comparison(today)
    with imports:
        render_import()
    with reports:
        render_reports(today)
