"""The parts of the Cash flow page for recurring and planned entries and for categories.

Planned entries are shown apart from the transactions and are in none of
their sums. Nothing here books anything by itself: a planned entry
becomes a transaction only when the person clicks "Mark as completed".
Nothing here asks the AI model anything.
"""

from datetime import date, timedelta

import streamlit as st

from document_assistant import database
from document_assistant.cash_flow import (
    CATEGORY_LABELS,
    DEFAULT_CURRENCY,
    FIELD_LABELS,
    KIND_OF,
    LONGEST_DESCRIPTION,
    LONGEST_NAME,
    OPERATING_EXPENSE,
    PAYMENT_METHOD_LABELS,
    SIGNS,
    TYPE_LABELS,
    CashFlowError,
    Transaction,
)
from document_assistant.cash_flow_categories import (
    KIND_LABELS,
    LONGEST_CATEGORY_NAME,
    Category,
    add_category,
    archive_category,
    category_summary,
    delete_category,
    list_categories,
    rename_category,
    restore_category,
)
from document_assistant.cash_flow_recurring import (
    FREQUENCY_LABELS,
    MONTHLY,
    PLANNED,
    SKIPPED,
    PlannedEntry,
    Recurrence,
    add_recurrence,
    complete_planned,
    delete_recurrence,
    end_recurrence,
    generate_planned,
    list_planned,
    list_recurrences,
    planned_totals,
    reopen_planned,
    skip_planned,
)
from document_assistant.i18n import t
from document_assistant.invoices import money

PROBLEMS_KEY = "cash_flow_problems"
MESSAGE_KEY = "cash_flow_message"
# How far ahead planned entries are shown, in days.
HORIZONS = (30, 90, 365)
PLAN_LABELS = FIELD_LABELS | {
    "frequency": "How often",
    "start_date": "Start date",
    "end_date": "End date",
    "name": "Name",
    "kind": "Kind",
}


def category_label(name: str) -> str:
    """The name of a category as it is shown: a default name is translated, a name the workspace gave is not."""
    return t(name) if name in CATEGORY_LABELS.values() else name


def category_options(kind: str, current: str = "") -> dict[str, str]:
    """The categories offered for an entry, by ID: the ones in use, and the one the entry has if it is archived."""
    return {
        category.category_id: category_label(category.name)
        for category in list_categories(kind, include_archived=True)
        if not category.archived or category.category_id == current
    }


def fail(target: object, error: Exception) -> None:
    problems = error.problems if isinstance(error, CashFlowError) else {"": str(error)}
    st.session_state[PROBLEMS_KEY] = (str(target), problems)


def show_problems(target: object) -> None:
    about, problems = st.session_state.get(PROBLEMS_KEY, ("", {}))
    if about != str(target):
        return
    for name, problem in problems.items():
        label = PLAN_LABELS.get(name) or {"balance_date": "Date", "note": "Note (optional)"}.get(name, "")
        st.error(f"{t(label)}: {t(problem)}" if label else t(problem), icon=":material/error:")


def _done(message: str) -> None:
    st.session_state.pop(PROBLEMS_KEY, None)
    st.session_state[MESSAGE_KEY] = message


def _save_recurrence(category_key: str) -> None:
    state = st.session_state
    names = ("transaction_type", "amount", "currency", "description", "payment_method", "counterparty", "frequency")
    entries: dict[str, object] = {name: state.get(f"plan_new_{name}", "") for name in names}
    entries["category"] = state.get(category_key, "")
    entries["start_date"] = state.get("plan_new_start_date")
    entries["end_date"] = state.get("plan_new_end_date") if state.get("plan_new_has_end") else None
    try:
        add_recurrence(entries)
    except (CashFlowError, database.Error) as error:
        fail("plan", error)
        return
    _done(t("The recurring entry was saved. Nothing was booked."))
    for key in [key for key in state if str(key).startswith("plan_new_")]:
        del state[key]


def _act(target: str, message: str, action, *arguments: object) -> None:
    """Do one thing a button asks for, and say that it was done or why not."""
    try:
        action(*arguments)
    except (CashFlowError, database.Error) as error:
        fail(target, error)
        return
    _done(message)


def _rule_text(rule: Recurrence) -> str:
    parts = [
        f"**{t(FREQUENCY_LABELS[rule.frequency])}**",
        t(TYPE_LABELS[rule.transaction_type]),
        f"**{money(rule.amount, rule.currency)}**",
        category_label(rule.category_label) if rule.category else "",
        rule.counterparty,
        rule.description,
    ]
    days = t("from {date}", date=f"{rule.start_date:%d.%m.%Y}")
    if rule.end_date:
        days += " " + t("until {date}", date=f"{rule.end_date:%d.%m.%Y}")
    return " · ".join([part for part in parts if part] + [days])


def _render_new_recurrence(today: date) -> None:
    with st.expander(t("Add a recurring entry"), expanded=st.session_state.get(PROBLEMS_KEY, ("",))[0] == "plan"):
        first, second, third = st.columns(3)
        kind = first.selectbox(
            t("Type"),
            list(TYPE_LABELS),
            index=list(TYPE_LABELS).index(OPERATING_EXPENSE),
            format_func=lambda value: t(TYPE_LABELS[value]),
            key="plan_new_transaction_type",
        )
        category_key = f"plan_new_category_{kind}"
        if kind in KIND_OF:
            options = category_options(KIND_OF[kind])
            second.selectbox(t("Category"), list(options), format_func=lambda value: options[value], key=category_key)
        else:
            second.caption(t("This type has no category and is neither income nor an expense."))
        third.text_input(t("Amount"), key="plan_new_amount", placeholder="1.234,56")
        first, second, third = st.columns(3)
        first.selectbox(
            t("How often"),
            list(FREQUENCY_LABELS),
            index=list(FREQUENCY_LABELS).index(MONTHLY),
            format_func=lambda value: t(FREQUENCY_LABELS[value]),
            key="plan_new_frequency",
            help=t(
                "Monthly and yearly entries fall on the day of the start date. A month without that day "
                "takes its last day: an entry that starts on the 31st falls on 28 or 29 February."
            ),
        )
        second.date_input(t("Start date"), value=today, format="DD.MM.YYYY", key="plan_new_start_date")
        with third:
            if st.checkbox(t("Has an end date"), key="plan_new_has_end"):
                st.date_input(t("End date"), value=today, format="DD.MM.YYYY", key="plan_new_end_date")
        first, second, third = st.columns(3)
        first.text_input(t("Counterparty"), key="plan_new_counterparty", max_chars=LONGEST_NAME)
        second.text_input(t("Description"), key="plan_new_description", max_chars=LONGEST_DESCRIPTION)
        methods = ["", *PAYMENT_METHOD_LABELS]
        third.selectbox(
            t("Payment method"),
            methods,
            format_func=lambda value: t(PAYMENT_METHOD_LABELS[value]) if value else t("Not stated"),
            key="plan_new_payment_method",
        )
        st.text_input(t("Currency"), value=DEFAULT_CURRENCY, key="plan_new_currency", max_chars=3)
        show_problems("plan")
        st.button(
            t("Save recurring entry"),
            key="plan_new_save",
            on_click=_save_recurrence,
            args=(category_key,),
            type="primary",
            icon=":material/event_repeat:",
        )


def _render_planned_entry(entry: PlannedEntry, today: date) -> None:
    rule = entry.recurrence
    mark = {1: "+", -1: "−", 0: "↔"}[SIGNS[rule.transaction_type]]
    with st.container(border=True):
        text, first, second = st.columns([5, 2, 1], vertical_alignment="center")
        parts = [
            f"**{entry.planned_date:%d.%m.%Y}**",
            t(TYPE_LABELS[rule.transaction_type]),
            f"**{mark} {money(rule.amount, rule.currency)}**",
            category_label(rule.category_label) if rule.category else "",
            rule.counterparty,
        ]
        if entry.overdue(today):
            parts.append(f":red[{t('Overdue, not booked')}]")
        if entry.status == SKIPPED:
            parts.append(t("Skipped"))
        text.markdown(" · ".join(part for part in parts if part))
        identifier = entry.planned_id
        if entry.status == SKIPPED:
            first.button(
                t("Plan again"),
                key=f"plan_reopen_{identifier}",
                on_click=_act,
                args=("planned", t("The entry is planned again."), reopen_planned, identifier),
            )
            return
        first.button(
            t("Mark as completed"),
            key=f"plan_complete_{identifier}",
            on_click=_act,
            args=(
                "planned",
                t("The planned entry was completed and entered as a transaction."),
                complete_planned,
                identifier,
            ),
            icon=":material/check:",
        )
        second.button(
            t("Skip"),
            key=f"plan_skip_{identifier}",
            on_click=_act,
            args=("planned", t("The planned entry was skipped. Nothing was booked."), skip_planned, identifier),
        )


def render_planning(today: date) -> None:
    """Recurring entries and what they plan for the time ahead, apart from the transactions."""
    st.caption(
        t(
            "Planned entries are what you expect, not what happened. They are in no sum and no balance of the "
            "transactions, and nothing is booked by itself: an entry becomes a transaction only when you mark it "
            "as completed."
        )
    )
    _render_new_recurrence(today)
    rules = list_recurrences()
    st.subheader(t("Recurring entries"), anchor=False)
    if not rules:
        st.caption(t("No recurring entries yet."))
    for rule in rules:
        with st.container(border=True):
            text, first, second = st.columns([5, 2, 1], vertical_alignment="center")
            text.markdown(_rule_text(rule))
            if not rule.ended(today):
                first.button(
                    t("End today"),
                    key=f"plan_end_{rule.recurrence_id}",
                    on_click=_act,
                    args=("plan", t("The recurring entry ends today."), end_recurrence, rule.recurrence_id, today),
                )
            second.button(
                t("Delete"),
                key=f"plan_delete_{rule.recurrence_id}",
                on_click=_act,
                args=(
                    "plan",
                    t("The recurring entry and its planned entries were deleted. Transactions stay."),
                    delete_recurrence,
                    rule.recurrence_id,
                ),
            )
    st.subheader(t("Planned entries"), anchor=False)
    first, second = st.columns([1, 2], vertical_alignment="bottom")
    days = first.selectbox(
        t("Show the next"),
        HORIZONS,
        index=1,
        format_func=lambda value: t("{days} days", days=value),
        key="plan_horizon",
    )
    skipped = second.toggle(t("Show skipped entries"), key="plan_show_skipped")
    until = today + timedelta(days=days)
    if rules:
        try:
            generate_planned(until)
        except CashFlowError as error:
            st.error(t(str(error)), icon=":material/error:")
            return
    show_problems("planned")
    # Everything that is still planned up to the day shown, also what is overdue.
    entries = list_planned(date_to=until, statuses=(SKIPPED,) if skipped else (PLANNED,))
    for currency, sums in planned_totals(entries).items():
        first, second, third = st.columns(3)
        first.metric(t("Planned income"), money(sums.operating_income, currency))
        second.metric(t("Planned expenses"), money(sums.operating_expense, currency))
        third.metric(t("Planned change of the balance"), money(sums.net_change, currency))
    st.caption(t("{count} planned entries up to {date}", count=len(entries), date=f"{until:%d.%m.%Y}"))
    for entry in entries:
        _render_planned_entry(entry, today)


def _category_text(category: Category, bold: bool = True) -> str:
    name = category_label(category.name)
    parts = [f"**{name}**" if bold else name, t(KIND_LABELS[category.kind])]
    parts.append(t("Default") if category.is_default else t("Your own"))
    if category.archived:
        parts.append(t("Archived"))
    if category.in_use:
        parts.append(t("used {count} time(s)", count=category.in_use))
    return " · ".join(parts)


def _add_category() -> None:
    state = st.session_state
    try:
        add_category(state.get("cat_new_kind", ""), state.get("cat_new_name", ""))
    except (CashFlowError, database.Error) as error:
        fail("category", error)
        return
    _done(t("The category was added."))
    state["cat_new_name"] = ""


def _rename_category() -> None:
    state = st.session_state
    _act(
        "category",
        t("The category was renamed."),
        rename_category,
        state.get("cat_edit_id", ""),
        state.get("cat_edit_name", ""),
    )
    if PROBLEMS_KEY not in state:
        state["cat_edit_name"] = ""


def render_categories(transactions: list[Transaction]) -> None:
    """What the transactions add up to by category, and the categories of the workspace."""
    st.subheader(t("Sums by category"), anchor=False)
    first, second, _ = st.columns(3)
    start = first.date_input(t("From"), value=None, format="DD.MM.YYYY", key="cat_from")
    end = second.date_input(t("To"), value=None, format="DD.MM.YYYY", key="cat_to")
    counted = [
        transaction
        for transaction in transactions
        if (not isinstance(start, date) or transaction.transaction_date >= start)
        and (not isinstance(end, date) or transaction.transaction_date <= end)
    ]
    summary = category_summary(counted)
    if not summary:
        st.caption(t("No income or expenses in this time."))
    for currency, rows in summary.items():
        for row in rows:
            st.markdown(
                " · ".join(
                    [
                        f"**{category_label(row.name)}**",
                        t(KIND_LABELS[row.kind]),
                        t("{count} transaction(s)", count=row.count),
                        f"**{money(row.total, currency)}**",
                        f"{str(row.share).replace('.', ',')} %",
                    ]
                )
            )
    st.caption(t("Only operating income and operating expenses have a category. Planned entries are not counted."))

    st.subheader(t("Categories"), anchor=False)
    archived = st.toggle(t("Show archived categories"), key="cat_show_archived")
    categories = list_categories(include_archived=True)
    for category in categories:
        if archived or not category.archived:
            st.markdown(_category_text(category))
    show_problems("category")
    with st.expander(t("Add a category")):
        first, second = st.columns(2)
        first.selectbox(
            t("Kind"), list(KIND_LABELS), format_func=lambda value: t(KIND_LABELS[value]), key="cat_new_kind"
        )
        second.text_input(t("Name"), key="cat_new_name", max_chars=LONGEST_CATEGORY_NAME)
        st.button(t("Add category"), key="cat_new_save", on_click=_add_category, icon=":material/add:")
    with st.expander(t("Rename, archive, or delete a category")):
        names = {category.category_id: _category_text(category, bold=False) for category in categories}
        chosen = st.selectbox(t("Category"), list(names), format_func=lambda value: names[value], key="cat_edit_id")
        category = next(found for found in categories if found.category_id == chosen)
        st.text_input(t("New name"), key="cat_edit_name", max_chars=LONGEST_CATEGORY_NAME)
        first, second, third = st.columns(3)
        first.button(t("Rename"), key="cat_edit_rename", on_click=_rename_category)
        if category.archived:
            second.button(
                t("Restore"),
                key="cat_edit_restore",
                on_click=_act,
                args=("category", t("The category is offered again."), restore_category, chosen),
            )
        else:
            second.button(
                t("Archive"),
                key="cat_edit_archive",
                on_click=_act,
                args=(
                    "category",
                    t("The category was archived. Entries that have it keep it."),
                    archive_category,
                    chosen,
                ),
            )
        if not category.is_default:
            third.button(
                t("Delete"),
                key="cat_edit_delete",
                on_click=_act,
                args=("category", t("The category was deleted."), delete_category, chosen),
            )
        st.caption(
            t(
                "An archived category is no longer offered for new entries. A category that transactions or "
                "recurring entries use cannot be deleted, and a default category can only be archived."
            )
        )
