"""Categories of the cash flow and recurring and planned entries: rules, dates, isolation, and the page."""

import io
import json
import unittest
import zipfile
from contextlib import closing
from datetime import date
from decimal import Decimal

import database_key  # noqa: F401  (a key for the temporary test databases)
from speed import slow
from streamlit.testing.v1 import AppTest
from test_business_documents import ANNA, BEN
from test_cash_flow import NOVEMBER, TODAY, _CashFlowTestCase, _entry

from document_assistant import database
from document_assistant.account_data import export_account
from document_assistant.cash_flow import (
    BAD_AMOUNT,
    BAD_CATEGORY,
    BAD_DATE,
    CATEGORY_ARCHIVED,
    CATEGORY_NEEDED,
    EXPENSE,
    EXPENSE_CATEGORIES,
    INCOME,
    INCOME_CATEGORIES,
    LOAN_REPAYMENT,
    NOT_BUSINESS,
    OPERATING_EXPENSE,
    OPERATING_INCOME,
    RECURRING,
    TEXT_TOO_LONG,
    CashFlowError,
    add_transaction,
    delete_transaction,
    get_transaction,
    update_transaction,
)
from document_assistant.cash_flow_categories import (
    ADDED,
    ARCHIVED,
    BAD_KIND,
    CATEGORY_IN_USE,
    DEFAULT_NOT_DELETED,
    DUPLICATE_NAME,
    IS_ARCHIVED,
    NAME_NEEDED,
    NO_SUCH_CATEGORY,
    NOT_ARCHIVED,
    REMOVED,
    RENAMED,
    add_category,
    archive_category,
    category_history,
    category_summary,
    delete_category,
    get_category,
    list_categories,
    rename_category,
    restore_category,
)
from document_assistant.cash_flow_opening import set_opening_balance
from document_assistant.cash_flow_queries import balance_on, find_transactions, totals
from document_assistant.cash_flow_recurring import (
    BAD_FREQUENCY,
    COMPLETED,
    DAILY,
    DUPLICATE_RECURRENCE,
    END_BEFORE_START,
    MONTHLY,
    NO_SUCH_PLANNED,
    NO_SUCH_RECURRENCE,
    NOT_OPEN,
    NOT_SKIPPED,
    ONCE,
    PLANNED,
    SKIPPED,
    WEEKLY,
    YEARLY,
    add_recurrence,
    complete_planned,
    delete_recurrence,
    end_recurrence,
    generate_planned,
    list_planned,
    list_recurrences,
    occurrences,
    planned_totals,
    reopen_planned,
    skip_planned,
)
from document_assistant.document_store import (
    SCHEMA_VERSION,
    WorkspaceAccessError,
    _connect,
    user_database_path,
    workspace_database_path,
)
from document_assistant.schema_rollback import rollback_database, schema_version
from document_assistant.schema_steps import add_cash_flow_planning
from document_assistant.workspaces import create_business_workspace


def _rule(frequency: str = MONTHLY, start: object = "2026-01-31", amount: str = "850,00", **more) -> dict:
    return {
        "transaction_type": OPERATING_EXPENSE,
        "category": "rent",
        "amount": amount,
        "counterparty": "Immobilien Muster KG",
        "frequency": frequency,
        "start_date": start,
        **more,
    }


class _PlanningTestCase(_CashFlowTestCase):
    def _refused(self, action) -> dict[str, str]:
        with self.assertRaises(CashFlowError) as refused:
            action()
        return refused.exception.problems

    def _days(self, **wanted) -> list[str]:
        return [entry.planned_date.isoformat() for entry in list_planned(**wanted)]


class CategoryTests(_PlanningTestCase):
    def test_a_workspace_starts_with_the_default_categories_and_nothing_is_written_for_them(self) -> None:
        income = list_categories(INCOME)
        expenses = list_categories(EXPENSE)

        self.assertEqual(
            [category.name for category in income], ["Service revenue", "Product sales", "Other operating receipts"]
        )
        self.assertEqual(
            [category.name for category in expenses],
            [
                "Materials",
                "Business rent",
                "Utilities",
                "Marketing",
                "Software subscriptions",
                "Insurance",
                "Travel and transport",
                "Professional services",
                "Office supplies",
                "Other operating expenses",
            ],
        )
        self.assertEqual([category.category_id for category in income], list(INCOME_CATEGORIES))
        self.assertEqual([category.category_id for category in expenses], list(EXPENSE_CATEGORIES))
        self.assertTrue(all(category.is_default and not category.archived for category in income + expenses))
        self.assertEqual(category_history(), [])

    def test_a_transaction_takes_a_category_of_its_own_kind_only(self) -> None:
        own = add_category(EXPENSE, "Henna paste")

        rent = add_transaction(_entry("2026-11-20", OPERATING_EXPENSE, "850", "rent"))
        paste = add_transaction(_entry("2026-11-21", OPERATING_EXPENSE, "40", own.category_id))

        self.assertEqual((rent.category, rent.category_label), ("rent", "Business rent"))
        self.assertEqual((paste.category, paste.category_label), (own.category_id, "Henna paste"))
        for kind, category, problem in (
            (OPERATING_INCOME, "rent", BAD_CATEGORY),
            (OPERATING_INCOME, own.category_id, BAD_CATEGORY),
            (OPERATING_EXPENSE, "services", BAD_CATEGORY),
            (OPERATING_EXPENSE, "no-such-category", BAD_CATEGORY),
            (OPERATING_EXPENSE, "", CATEGORY_NEEDED),
        ):
            with self.subTest(kind=kind, category=category):
                self.assertEqual(self._problems(_entry("2026-11-22", kind, "1", category)), {"category": problem})
        self.assertEqual(update_transaction(rent.transaction_id, {"category": own.category_id}), ["category"])
        self.assertEqual(get_transaction(rent.transaction_id).category_label, "Henna paste")
        self.assertEqual({category.category_id: category.in_use for category in list_categories(EXPENSE)}["rent"], 0)
        self.assertEqual(get_category(own.category_id).in_use, 2)

    def test_a_category_of_ones_own_is_added_and_its_name_is_used_once(self) -> None:
        own = add_category(EXPENSE, "  Henna   paste ")

        self.assertEqual((own.name, own.kind, own.is_default, own.archived), ("Henna paste", EXPENSE, False, False))
        self.assertEqual(list_categories(EXPENSE)[-1].category_id, own.category_id)
        self.assertEqual(len(list_categories(EXPENSE)), 11)
        self.assertEqual(len(list_categories(INCOME)), 3)
        for kind, name, field, problem in (
            (EXPENSE, "henna PASTE", "name", DUPLICATE_NAME),
            (EXPENSE, "materials", "name", DUPLICATE_NAME),
            (EXPENSE, "   ", "name", NAME_NEEDED),
            (EXPENSE, "x" * 61, "name", TEXT_TOO_LONG),
            ("gift", "Presents", "kind", BAD_KIND),
        ):
            with self.subTest(name=name):
                self.assertEqual(self._refused(lambda kind=kind, name=name: add_category(kind, name)), {field: problem})
        # The same name can be used for income: the two kinds are apart.
        self.assertEqual(add_category(INCOME, "Henna paste").kind, INCOME)
        self.assertEqual(len(list_categories(include_archived=True)), 15)
        self.assertEqual([change.change for change in category_history()], [ADDED, ADDED])

    def test_a_renamed_category_shows_its_new_name_on_every_transaction(self) -> None:
        saved = add_transaction(_entry("2026-11-20", OPERATING_EXPENSE, "850", "rent"))

        renamed = rename_category("rent", "Studio rent")

        self.assertEqual(
            (renamed.name, renamed.is_default, renamed.renamed, renamed.in_use), ("Studio rent", True, True, 1)
        )
        self.assertEqual(get_transaction(saved.transaction_id).category_label, "Studio rent")
        self.assertEqual(get_transaction(saved.transaction_id).category, "rent")
        self.assertEqual(self._refused(lambda: rename_category("rent", "utilities")), {"name": DUPLICATE_NAME})
        self.assertEqual(self._refused(lambda: rename_category("nothing", "Name")), {"": NO_SUCH_CATEGORY})
        # Its own name in another case is a change of the name, not a duplicate.
        self.assertEqual(rename_category("rent", "STUDIO RENT").name, "STUDIO RENT")
        self.assertEqual(
            [(change.change, change.old_value, change.new_value) for change in category_history()],
            [(RENAMED, "Studio rent", "STUDIO RENT"), (RENAMED, "Business rent", "Studio rent")],
        )
        self.assertEqual(len(list_categories(EXPENSE)), 10)

    def test_an_archived_category_is_not_offered_and_what_has_it_keeps_it(self) -> None:
        saved = add_transaction(_entry("2026-11-20", OPERATING_EXPENSE, "850", "rent"))

        archived = archive_category("rent")

        self.assertTrue(archived.archived)
        self.assertNotIn("rent", [category.category_id for category in list_categories(EXPENSE)])
        self.assertIn("rent", [category.category_id for category in list_categories(EXPENSE, include_archived=True)])
        self.assertEqual(
            self._problems(_entry("2026-11-21", OPERATING_EXPENSE, "1", "rent")), {"category": CATEGORY_ARCHIVED}
        )
        # The transaction that has it keeps it, also when something else of it is changed.
        self.assertEqual(update_transaction(saved.transaction_id, {"amount": "860"}), ["amount"])
        self.assertEqual(get_transaction(saved.transaction_id).category_label, "Business rent")
        other = add_transaction(_entry("2026-11-21", OPERATING_EXPENSE, "1", "materials"))
        self.assertEqual(
            self._refused(lambda: update_transaction(other.transaction_id, {"category": "rent"})),
            {"category": CATEGORY_ARCHIVED},
        )
        self.assertEqual(self._refused(lambda: archive_category("rent")), {"": IS_ARCHIVED})
        # A new name does not bring an archived category back.
        self.assertTrue(rename_category("rent", "Studio rent").archived)

        self.assertFalse(restore_category("rent").archived)
        self.assertEqual(add_transaction(_entry("2026-11-22", OPERATING_EXPENSE, "1", "rent")).category, "rent")
        self.assertEqual(self._refused(lambda: restore_category("rent")), {"": NOT_ARCHIVED})
        self.assertEqual([change.change for change in category_history()][-1], ARCHIVED)

    def test_a_category_in_use_cannot_be_deleted(self) -> None:
        unused = add_category(EXPENSE, "Never used")
        booked = add_category(EXPENSE, "Henna paste")
        planned = add_category(INCOME, "Workshops")
        saved = add_transaction(_entry("2026-11-21", OPERATING_EXPENSE, "40", booked.category_id))
        add_recurrence(_rule(transaction_type=OPERATING_INCOME, category=planned.category_id))

        delete_category(unused.category_id)

        self.assertIsNone(get_category(unused.category_id))
        self.assertEqual(category_history()[0].change, REMOVED)
        for category in (booked, planned):
            self.assertEqual(
                self._refused(lambda category=category: delete_category(category.category_id)), {"": CATEGORY_IN_USE}
            )
        # A deleted transaction can be restored, so its category is still in use.
        delete_transaction(saved.transaction_id)
        self.assertEqual(self._refused(lambda: delete_category(booked.category_id)), {"": CATEGORY_IN_USE})
        self.assertEqual(self._refused(lambda: delete_category("rent")), {"": DEFAULT_NOT_DELETED})
        self.assertEqual(self._refused(lambda: delete_category(unused.category_id)), {"": NO_SUCH_CATEGORY})
        # What cannot be deleted can be archived.
        self.assertTrue(archive_category(booked.category_id).archived)
        self.assertEqual(len(list_categories(include_archived=True)), 15)

    def test_the_summary_adds_up_income_and_expenses_by_category(self) -> None:
        ids = self._november()
        rename_category("rent", "Studio rent")

        rows = category_summary(find_transactions())["EUR"]

        self.assertEqual(
            [(row.category_id, row.name, row.kind, row.count, str(row.total), str(row.share)) for row in rows],
            [
                ("services", "Service revenue", INCOME, 1, "642.60", "87.7"),
                ("goods_sold", "Product sales", INCOME, 1, "89.90", "12.3"),
                ("rent", "Studio rent", EXPENSE, 1, "850.00", "64.1"),
                ("materials", "Materials", EXPENSE, 1, "476.00", "35.9"),
            ],
        )
        # No contribution, withdrawal, loan, or transfer is in it: the sums are those of income and expenses.
        euro = totals(find_transactions())["EUR"]
        self.assertEqual(sum(row.total for row in rows if row.kind == INCOME), euro.operating_income)
        self.assertEqual(sum(row.total for row in rows if row.kind == EXPENSE), euro.operating_expense)
        add_transaction(_entry("2026-11-30", OPERATING_EXPENSE, "24,00", "rent"))
        add_transaction(_entry("2026-11-30", OPERATING_INCOME, "100", "services", currency="USD"))
        delete_transaction(ids[1])
        after = category_summary(find_transactions())
        self.assertEqual(list(after), ["EUR", "USD"])
        self.assertEqual(
            [(row.name, row.count, str(row.total), str(row.share)) for row in after["EUR"]][2:],
            [("Studio rent", 2, "874.00", "100.0")],
        )
        self.assertEqual(category_summary([]), {})


class ScheduleTests(unittest.TestCase):
    def _days(self, *arguments, **more) -> list[str]:
        return [day.isoformat() for day in occurrences(*arguments, **more)]

    def test_daily_and_weekly_entries_are_counted_in_days(self) -> None:
        self.assertEqual(
            self._days(date(2026, 1, 30), DAILY, until=date(2026, 2, 2)),
            ["2026-01-30", "2026-01-31", "2026-02-01", "2026-02-02"],
        )
        weekly = occurrences(date(2026, 12, 14), WEEKLY, until=date(2027, 1, 11))
        self.assertEqual(
            [day.isoformat() for day in weekly], ["2026-12-14", "2026-12-21", "2026-12-28", "2027-01-04", "2027-01-11"]
        )
        self.assertEqual({day.weekday() for day in weekly}, {0})

    def test_a_monthly_entry_takes_the_last_day_of_a_short_month_and_goes_back_to_its_day(self) -> None:
        self.assertEqual(
            self._days(date(2026, 1, 31), MONTHLY, until=date(2026, 7, 31)),
            ["2026-01-31", "2026-02-28", "2026-03-31", "2026-04-30", "2026-05-31", "2026-06-30", "2026-07-31"],
        )
        self.assertEqual(
            self._days(date(2026, 1, 30), MONTHLY, until=date(2026, 4, 30)),
            ["2026-01-30", "2026-02-28", "2026-03-30", "2026-04-30"],
        )
        # Over the end of a year.
        self.assertEqual(
            self._days(date(2026, 11, 30), MONTHLY, until=date(2027, 3, 1)),
            ["2026-11-30", "2026-12-30", "2027-01-30", "2027-02-28"],
        )
        self.assertEqual(self._days(date(2026, 1, 15), MONTHLY, until=date(2026, 3, 14)), ["2026-01-15", "2026-02-15"])

    def test_leap_years_are_counted(self) -> None:
        self.assertEqual(
            self._days(date(2028, 1, 31), MONTHLY, until=date(2028, 3, 31)), ["2028-01-31", "2028-02-29", "2028-03-31"]
        )
        self.assertEqual(
            self._days(date(2028, 2, 29), YEARLY, until=date(2032, 12, 31)),
            ["2028-02-29", "2029-02-28", "2030-02-28", "2031-02-28", "2032-02-29"],
        )
        # 2100 can be divided by 4 and is not a leap year.
        self.assertEqual(self._days(date(2100, 1, 31), MONTHLY, until=date(2100, 2, 28)), ["2100-01-31", "2100-02-28"])
        self.assertEqual(
            self._days(date(2096, 2, 29), YEARLY, end=date(2104, 12, 31), until=date(2200, 1, 1))[3:5],
            ["2099-02-28", "2100-02-28"],
        )
        self.assertEqual(self._days(date(2096, 2, 29), YEARLY, until=date(2104, 3, 1))[-1], "2104-02-29")
        self.assertEqual(self._days(date(2027, 2, 28), DAILY, until=date(2027, 3, 1)), ["2027-02-28", "2027-03-01"])
        self.assertEqual(len(occurrences(date(2028, 2, 1), DAILY, until=date(2028, 2, 29))), 29)

    def test_the_start_the_end_and_the_day_asked_for_bound_the_days(self) -> None:
        start = date(2026, 1, 31)
        self.assertEqual(
            self._days(start, MONTHLY, end=date(2026, 2, 28), until=date(2026, 12, 31)), ["2026-01-31", "2026-02-28"]
        )
        self.assertEqual(self._days(start, MONTHLY, end=date(2026, 2, 27), until=date(2026, 12, 31)), ["2026-01-31"])
        self.assertEqual(
            self._days(start, MONTHLY, end=date(2026, 12, 31), until=date(2026, 2, 28)), ["2026-01-31", "2026-02-28"]
        )
        self.assertEqual(self._days(start, MONTHLY, end=date(2026, 3, 31)), ["2026-01-31", "2026-02-28", "2026-03-31"])
        self.assertEqual(self._days(start, MONTHLY, until=date(2026, 1, 30)), [])
        self.assertEqual(self._days(start, ONCE), ["2026-01-31"])
        self.assertEqual(self._days(start, ONCE, end=date(2030, 1, 1), until=date(2030, 1, 1)), ["2026-01-31"])
        self.assertEqual(self._days(start, ONCE, until=date(2026, 1, 30)), [])
        self.assertEqual(len(occurrences(start, DAILY, until=date(2099, 1, 1), limit=10)), 10)
        with self.assertRaises(ValueError):
            occurrences(start, MONTHLY)
        with self.assertRaises(ValueError):
            occurrences(start, "hourly", until=date(2026, 12, 31))


class PlannedTests(_PlanningTestCase):
    def test_a_recurring_entry_is_saved_with_its_rule_and_books_nothing(self) -> None:
        rule = add_recurrence(_rule(end_date="31.12.2026", description="Studio", payment_method="direct_debit"))

        self.assertEqual(
            (rule.frequency, rule.start_date, rule.end_date), (MONTHLY, date(2026, 1, 31), date(2026, 12, 31))
        )
        self.assertEqual(
            (rule.transaction_type, rule.amount, rule.currency), (OPERATING_EXPENSE, Decimal("850.00"), "EUR")
        )
        self.assertEqual(
            (rule.category, rule.category_label, rule.workspace_id),
            ("rent", "Business rent", self.business.workspace_id),
        )
        self.assertEqual([found.recurrence_id for found in list_recurrences()], [rule.recurrence_id])
        self.assertEqual((list_planned(), find_transactions()), ([], []))
        self.assertIsNone(add_recurrence(_rule(WEEKLY, "2026-01-05", "10")).end_date)
        # An entry that happens once has no end of its own to keep.
        self.assertIsNone(add_recurrence(_rule(ONCE, "2026-06-01", "99", end_date="2026-12-31")).end_date)

    def test_everything_that_is_wrong_with_a_recurring_entry_is_said(self) -> None:
        for entries, problems in (
            (_rule("hourly"), {"frequency": BAD_FREQUENCY}),
            (_rule(end_date="30.01.2026"), {"end_date": END_BEFORE_START}),
            (_rule(end_date="bald"), {"end_date": BAD_DATE}),
            (_rule(start="irgendwann"), {"start_date": BAD_DATE}),
            (_rule(amount="-5", category=""), {"amount": BAD_AMOUNT, "category": CATEGORY_NEEDED}),
            (_rule(category="services"), {"category": BAD_CATEGORY}),
            (_rule(transaction_type=LOAN_REPAYMENT), {"category": "Only income and expenses have a category."}),
        ):
            with self.subTest(entries=entries):
                self.assertEqual(self._refused(lambda entries=entries: add_recurrence(entries)), problems)
        self.assertEqual(list_recurrences(include_deleted=True), [])
        self.assertEqual(add_recurrence(_rule(transaction_type=LOAN_REPAYMENT, category="")).category, "")
        self.assertEqual(add_recurrence(_rule(end_date="31.01.2026")).end_date, date(2026, 1, 31))

    def test_planned_entries_are_generated_apart_from_the_transactions(self) -> None:
        set_opening_balance("01.01.2026", "1.000,00")
        add_recurrence(_rule())

        self.assertEqual(generate_planned(date(2026, 4, 30)), 4)

        self.assertEqual(self._days(), ["2026-01-31", "2026-02-28", "2026-03-31", "2026-04-30"])
        entries = list_planned()
        self.assertEqual({(entry.status, entry.transaction_id) for entry in entries}, {(PLANNED, None)})
        self.assertEqual({str(entry.signed_amount) for entry in entries}, {"-850.00"})
        # Nothing was booked: no transaction, no sum, and the balance is the opening balance.
        self.assertEqual((find_transactions(), totals(find_transactions())), ([], {}))
        self.assertEqual(balance_on(date(2026, 12, 31)).amount, Decimal("1000.00"))
        # A day that has passed is overdue and still only planned.
        self.assertTrue(all(entry.overdue(TODAY) for entry in entries))
        self.assertFalse(entries[1].overdue(date(2026, 2, 28)))
        self.assertEqual(
            self._days(date_from=date(2026, 2, 1), date_to=date(2026, 3, 31)), ["2026-02-28", "2026-03-31"]
        )
        sums = planned_totals(entries)["EUR"]
        self.assertEqual(
            (sums.operating_expense, sums.operating_income, sums.net_change, sums.count),
            (Decimal("3400.00"), 0, Decimal("-3400.00"), 4),
        )

    def test_generating_again_adds_no_planned_entry_twice(self) -> None:
        add_recurrence(_rule())
        add_recurrence(_rule(WEEKLY, "2026-03-02", "20,00", transaction_type=OPERATING_INCOME, category="services"))

        self.assertEqual(generate_planned(date(2026, 3, 31)), 3 + 5)
        self.assertEqual(generate_planned(date(2026, 3, 31)), 0)
        self.assertEqual(generate_planned(date(2026, 3, 1)), 0)
        # A longer time adds only the days that are new.
        self.assertEqual(generate_planned(date(2026, 4, 30)), 1 + 4)
        days = self._days()
        self.assertEqual(len(days), 13)
        rent = [entry.planned_date.isoformat() for entry in list_planned() if entry.recurrence.category == "rent"]
        self.assertEqual(rent, ["2026-01-31", "2026-02-28", "2026-03-31", "2026-04-30"])
        # The database itself refuses a second planned entry of one rule for one day.
        path = workspace_database_path(ANNA, self.business.workspace_id)
        with closing(_connect(path)) as connection, self.assertRaises(database.Error):
            connection.execute(
                "INSERT INTO cash_flow_planned (recurrence_id, planned_date, status, updated_at) "
                "VALUES (1, '2026-01-31', 'planned', '')"
            )
        sums = planned_totals(list_planned())["EUR"]
        self.assertEqual((sums.operating_income, sums.operating_expense), (Decimal("180.00"), Decimal("3400.00")))

    def test_the_same_recurring_entry_is_not_saved_twice(self) -> None:
        first = add_recurrence(_rule())

        self.assertEqual(self._refused(lambda: add_recurrence(_rule())), {"": DUPLICATE_RECURRENCE})
        self.assertEqual(
            self._refused(lambda: add_recurrence(_rule(start=date(2026, 1, 31), amount="850"))),
            {"": DUPLICATE_RECURRENCE},
        )
        self.assertEqual(len(list_recurrences()), 1)
        # Another amount, day, or rhythm is another entry.
        for other in (_rule(amount="851"), _rule(start="2026-02-01"), _rule(WEEKLY), _rule(counterparty="Andere KG")):
            add_recurrence(other)
        self.assertEqual(len(list_recurrences()), 5)
        delete_recurrence(first.recurrence_id)
        self.assertEqual(add_recurrence(_rule()).start_date, date(2026, 1, 31))

    def test_only_marking_a_planned_entry_as_completed_enters_a_transaction(self) -> None:
        add_recurrence(_rule(description="Studio", payment_method="direct_debit"))
        generate_planned(date(2026, 3, 31))
        january, february, march = list_planned()

        made = complete_planned(january.planned_id, note="laut Kontoauszug")

        self.assertEqual(
            (made.transaction_date, made.amount, made.transaction_type),
            (date(2026, 1, 31), Decimal("850.00"), OPERATING_EXPENSE),
        )
        self.assertEqual(
            (made.category, made.counterparty, made.description), ("rent", "Immobilien Muster KG", "Studio")
        )
        self.assertEqual((made.source, made.payment_method), (RECURRING, "direct_debit"))
        self.assertEqual([found.transaction_id for found in find_transactions()], [made.transaction_id])
        self.assertEqual(self._days(), ["2026-02-28", "2026-03-31"])
        [done] = list_planned(statuses=(COMPLETED,))
        self.assertEqual((done.planned_id, done.transaction_id), (january.planned_id, made.transaction_id))
        self.assertEqual(self._refused(lambda: complete_planned(january.planned_id)), {"": NOT_OPEN})
        self.assertEqual(self._refused(lambda: skip_planned(january.planned_id)), {"": NOT_OPEN})
        self.assertEqual(self._refused(lambda: complete_planned(9999)), {"": NO_SUCH_PLANNED})
        # What it really was can differ from what was planned.
        late = complete_planned(february.planned_id, paid_on="03.03.2026", amount="870,00")
        self.assertEqual((late.transaction_date, late.amount), (date(2026, 3, 3), Decimal("870.00")))
        self.assertEqual(self._refused(lambda: complete_planned(march.planned_id, amount="-1")), {"amount": BAD_AMOUNT})
        # Generating again brings neither back and enters nothing.
        self.assertEqual(generate_planned(date(2026, 3, 31)), 0)
        self.assertEqual(len(find_transactions()), 2)
        self.assertEqual(totals(find_transactions())["EUR"].operating_expense, Decimal("1720.00"))
        self.assertEqual(
            planned_totals(list_planned(statuses=(PLANNED, COMPLETED)))["EUR"].operating_expense, Decimal("850.00")
        )

    def test_a_skipped_entry_stays_skipped_and_can_be_planned_again(self) -> None:
        add_recurrence(_rule())
        generate_planned(date(2026, 2, 28))
        january, february = list_planned()

        skip_planned(january.planned_id)

        self.assertEqual(self._days(), ["2026-02-28"])
        self.assertEqual(self._days(statuses=(SKIPPED,)), ["2026-01-31"])
        self.assertEqual(generate_planned(date(2026, 2, 28)), 0)
        self.assertEqual(find_transactions(), [])
        self.assertEqual(self._refused(lambda: reopen_planned(february.planned_id)), {"": NOT_SKIPPED})
        reopen_planned(january.planned_id)
        self.assertEqual(self._days(), ["2026-01-31", "2026-02-28"])

    def test_an_ended_or_deleted_recurring_entry_plans_nothing_more_and_keeps_what_happened(self) -> None:
        rule = add_recurrence(_rule())
        generate_planned(date(2026, 6, 30))
        january, february = list_planned()[:2]
        made = complete_planned(january.planned_id)
        skip_planned(february.planned_id)

        ended = end_recurrence(rule.recurrence_id, "15.04.2026")

        self.assertEqual(ended.end_date, date(2026, 4, 15))
        self.assertEqual(self._days(), ["2026-03-31"])
        self.assertEqual(generate_planned(date(2026, 12, 31)), 0)
        self.assertTrue(ended.ended(TODAY))
        self.assertFalse(ended.ended(date(2026, 4, 15)))
        self.assertEqual(
            self._refused(lambda: end_recurrence(rule.recurrence_id, "30.01.2026")), {"end_date": END_BEFORE_START}
        )

        delete_recurrence(rule.recurrence_id)

        self.assertEqual((list_recurrences(), self._days()), ([], []))
        self.assertEqual(len(list_recurrences(include_deleted=True)), 1)
        self.assertEqual(len(list_planned(statuses=(COMPLETED, SKIPPED))), 2)
        self.assertEqual(get_transaction(made.transaction_id).amount, Decimal("850.00"))
        self.assertEqual(generate_planned(date(2027, 12, 31)), 0)
        for action in (
            lambda: delete_recurrence(rule.recurrence_id),
            lambda: end_recurrence(rule.recurrence_id, TODAY),
        ):
            self.assertEqual(self._refused(action), {"": NO_SUCH_RECURRENCE})

    def test_a_single_expected_payment_and_an_archived_category(self) -> None:
        add_recurrence(_rule(ONCE, "2026-12-15", "1.200,00", transaction_type=OPERATING_INCOME, category="services"))
        self.assertEqual(generate_planned(date(2026, 12, 14)), 0)
        self.assertEqual(generate_planned(date(2027, 12, 31)), 1)
        self.assertEqual(generate_planned(date(2028, 12, 31)), 0)
        [entry] = list_planned()
        self.assertFalse(entry.overdue(TODAY))
        # The category was archived after the entry was planned: the entry keeps it.
        archive_category("services")
        made = complete_planned(entry.planned_id)
        self.assertEqual((made.category, str(made.amount), made.source), ("services", "1200.00", RECURRING))
        self.assertEqual(
            self._refused(lambda: add_recurrence(_rule(transaction_type=OPERATING_INCOME, category="services"))),
            {"category": CATEGORY_ARCHIVED},
        )


class IsolationTests(_PlanningTestCase):
    def test_categories_recurring_and_planned_entries_are_in_one_workspace_only(self) -> None:
        ids = [add_transaction(_entry(*row)).transaction_id for row in NOVEMBER]
        own = add_category(EXPENSE, "Henna paste")
        rename_category("rent", "Studio rent")
        archive_category("utilities")
        rule = add_recurrence(_rule())
        generate_planned(date(2026, 3, 31))
        first_planned = list_planned()[0]
        first = self.business.workspace_id

        self.workspace_id = create_business_workspace(ANNA, "Zweites Geschäft").workspace_id
        self.assertEqual(len(list_categories(include_archived=True)), 13)
        self.assertEqual(len(list_categories()), 13)
        self.assertEqual(
            {category.category_id: category.name for category in list_categories()}["rent"], "Business rent"
        )
        self.assertEqual(
            (category_history(), list_recurrences(), list_planned(), find_transactions()), ([], [], [], [])
        )
        self.assertEqual(generate_planned(date(2027, 12, 31)), 0)
        # A category of the other workspace is not one of this workspace.
        self.assertEqual(
            self._problems(_entry("2026-11-21", OPERATING_EXPENSE, "1", own.category_id)), {"category": BAD_CATEGORY}
        )
        self.assertEqual(self._refused(lambda: rename_category(own.category_id, "Mine now")), {"": NO_SUCH_CATEGORY})
        self.assertEqual(self._refused(lambda: complete_planned(first_planned.planned_id)), {"": NO_SUCH_PLANNED})
        self.assertEqual(self._refused(lambda: delete_recurrence(rule.recurrence_id)), {"": NO_SUCH_RECURRENCE})
        # The same name, the same rule, and the same numbers are other things here.
        add_category(EXPENSE, "Henna paste")
        other = add_recurrence(_rule())
        self.assertEqual(other.recurrence_id, rule.recurrence_id)
        self.assertEqual(generate_planned(date(2026, 1, 31)), 1)
        made = complete_planned(list_planned()[0].planned_id)
        self.assertEqual(made.workspace_id, self.workspace_id)
        delete_recurrence(other.recurrence_id)

        self.workspace_id = first
        self.assertEqual(len(find_transactions()), 9)
        self.assertEqual(sorted(found.transaction_id for found in find_transactions()), sorted(ids))
        self.assertEqual(len(list_recurrences()), 1)
        self.assertEqual(self._days(), ["2026-01-31", "2026-02-28", "2026-03-31"])
        self.assertEqual(len(list_categories(include_archived=True)), 14)
        self.assertEqual(get_category("rent").name, "Studio rent")
        self.assertTrue(get_category("utilities").archived)

    def test_another_account_is_refused_everywhere(self) -> None:
        own = add_category(EXPENSE, "Henna paste")
        rule = add_recurrence(_rule())
        generate_planned(date(2026, 3, 31))
        planned = list_planned()[0].planned_id
        self.user = BEN
        for action in (
            list_categories,
            category_history,
            list_recurrences,
            list_planned,
            lambda: get_category("rent"),
            lambda: add_category(EXPENSE, "Mine"),
            lambda: rename_category(own.category_id, "Mine"),
            lambda: archive_category("rent"),
            lambda: restore_category("rent"),
            lambda: delete_category(own.category_id),
            lambda: add_recurrence(_rule(amount="1")),
            lambda: end_recurrence(rule.recurrence_id, TODAY),
            lambda: delete_recurrence(rule.recurrence_id),
            lambda: generate_planned(date(2027, 1, 1)),
            lambda: complete_planned(planned),
            lambda: skip_planned(planned),
            lambda: reopen_planned(planned),
        ):
            with self.assertRaises(WorkspaceAccessError):
                action()
        self.user = ANNA
        self.assertEqual(
            (len(list_planned()), find_transactions(), get_category(own.category_id).name), (3, [], "Henna paste")
        )

    def test_the_personal_workspace_has_none_of_it(self) -> None:
        add_recurrence(_rule())
        generate_planned(date(2026, 3, 31))
        self.workspace_id = None

        self.assertEqual((list_recurrences(), list_planned(), category_history()), ([], [], []))
        for action in (
            lambda: add_category(EXPENSE, "Mine"),
            lambda: rename_category("rent", "Mine"),
            lambda: archive_category("rent"),
            lambda: delete_category("rent"),
            lambda: add_recurrence(_rule()),
            lambda: generate_planned(date(2027, 1, 1)),
            lambda: complete_planned(1),
            lambda: skip_planned(1),
            lambda: end_recurrence(1, TODAY),
        ):
            self.assertEqual(self._refused(action), {"": NOT_BUSINESS})
        self.assertEqual((list_recurrences(), list_planned(), category_history()), ([], [], []))


class StorageTests(_PlanningTestCase):
    def test_the_tables_come_with_version_9_and_going_back_refuses_a_database_that_holds_any(self) -> None:
        self.assertGreaterEqual(SCHEMA_VERSION, 9)
        business = workspace_database_path(ANNA, self.business.workspace_id)
        list_categories()
        # A workspace that changed nothing has nothing in the tables and can go back.
        self.assertEqual(rollback_database(business, 8), SCHEMA_VERSION)
        self.assertEqual(schema_version(business), 8)
        self.assertEqual(len(list_categories()), 13)
        self.assertEqual(schema_version(business), SCHEMA_VERSION)

        add_category(EXPENSE, "Henna paste")

        with self.assertRaises(database.Error):
            rollback_database(business, 8)
        self.assertEqual(schema_version(business), SCHEMA_VERSION)
        self.workspace_id = None
        self.assertEqual(list_recurrences(), [])
        self.assertEqual(rollback_database(user_database_path(ANNA), 8), SCHEMA_VERSION)

    def test_a_category_of_version_8_that_is_no_longer_a_default_one_is_kept(self) -> None:
        business = workspace_database_path(ANNA, self.business.workspace_id)
        saved = add_transaction(_entry("2026-11-20", OPERATING_EXPENSE, "12,50", "rent"))
        with closing(_connect(business)) as connection, connection:
            # As version 8 saved it.
            connection.execute("UPDATE cash_flow_transactions SET category = 'fees'")
            add_cash_flow_planning(connection)
            add_cash_flow_planning(connection)

        kept = get_category("fees")
        self.assertEqual(
            (kept.name, kept.kind, kept.is_default, kept.in_use), ("Fees and bank charges", EXPENSE, False, 1)
        )
        self.assertEqual(get_transaction(saved.transaction_id).category_label, "Fees and bank charges")
        self.assertEqual(update_transaction(saved.transaction_id, {"amount": "13"}), ["amount"])
        self.assertIsNone(get_category("taxes"))

    def test_the_download_holds_categories_recurring_and_planned_entries(self) -> None:
        add_category(EXPENSE, "Henna paste")
        add_recurrence(_rule())
        generate_planned(date(2026, 3, 31))

        archive = zipfile.ZipFile(io.BytesIO(export_account()))

        folder = "business-Beispiel Fahrradwerkstatt/database"
        self.assertEqual(json.loads(archive.read(f"{folder}/cash_flow_categories.json"))[0]["name"], "Henna paste")
        self.assertEqual(len(json.loads(archive.read(f"{folder}/cash_flow_recurrences.json"))), 1)
        self.assertEqual(len(json.loads(archive.read(f"{folder}/cash_flow_planned.json"))), 3)
        self.assertEqual(json.loads(archive.read("database/cash_flow_planned.json")), [])


def _cash_app() -> None:
    from datetime import date

    from document_assistant.cash_flow_ui import render_cash_flow_page

    render_cash_flow_page(date(2026, 12, 1))


@slow
class PageTests(_PlanningTestCase):
    def _run(self, target) -> AppTest:
        app = target.run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def _page(self) -> AppTest:
        return self._run(AppTest.from_function(_cash_app, default_timeout=60))

    def _shown(self, app: AppTest) -> str:
        return "\n".join(element.value for element in [*app.markdown, *app.caption])

    def test_a_recurring_entry_is_planned_on_the_page_and_booked_only_when_completed(self) -> None:
        app = self._page()
        self.assertIn("No recurring entries yet.", self._shown(app))

        app.selectbox(key="plan_new_category_operating_expense").set_value("rent")
        app.text_input(key="plan_new_amount").set_value("850,00")
        app.text_input(key="plan_new_counterparty").set_value("Immobilien Muster KG")
        app = self._run(app.button(key="plan_new_save").click())

        self.assertEqual(app.success[0].value, "The recurring entry was saved. Nothing was booked.")
        [rule] = list_recurrences()
        self.assertEqual((rule.frequency, rule.start_date, str(rule.amount)), (MONTHLY, date(2026, 12, 1), "850.00"))
        # The next 90 days: 01.12., 01.01., 01.02., 01.03.
        self.assertEqual(self._days(), ["2026-12-01", "2027-01-01", "2027-02-01", "2027-03-01"])
        self.assertEqual(find_transactions(), [])
        shown = self._shown(app)
        self.assertIn(
            "**Monthly** · Operating expense · **850,00 EUR** · Business rent · Immobilien Muster KG · from 01.12.2026",
            shown,
        )
        self.assertIn("4 planned entries up to 01.03.2027", shown)
        self.assertIn("No transactions yet", app.info[0].value)
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual((metrics["Planned expenses"], metrics["Planned income"]), ("3.400,00 EUR", "0,00 EUR"))
        self.assertNotIn("Operating expenses", metrics)

        first, second = list_planned()[:2]
        app = self._run(app.button(key=f"plan_complete_{first.planned_id}").click())

        [made] = find_transactions()
        self.assertEqual(
            (made.transaction_date, str(made.amount), made.source), (date(2026, 12, 1), "850.00", RECURRING)
        )
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual((metrics["Operating expenses"], metrics["Planned expenses"]), ("850,00 EUR", "2.550,00 EUR"))
        app = self._run(app.button(key=f"plan_skip_{second.planned_id}").click())
        self.assertEqual(len(find_transactions()), 1)
        self.assertEqual(self._days(), ["2027-02-01", "2027-03-01"])
        app = self._run(app.toggle(key="plan_show_skipped").set_value(True))
        app = self._run(app.button(key=f"plan_reopen_{second.planned_id}").click())
        self.assertEqual(len(self._days()), 3)
        # The same entry again is refused; ending and deleting it books nothing.
        app = self._run(app.toggle(key="plan_show_skipped").set_value(False))
        app.selectbox(key="plan_new_category_operating_expense").set_value("rent")
        app.text_input(key="plan_new_amount").set_value("850,00")
        app.text_input(key="plan_new_counterparty").set_value("Immobilien Muster KG")
        app = self._run(app.button(key="plan_new_save").click())
        self.assertEqual([error.value for error in app.error], [DUPLICATE_RECURRENCE])
        app = self._run(app.button(key=f"plan_delete_{rule.recurrence_id}").click())
        self.assertEqual((list_recurrences(), self._days(), len(find_transactions())), ([], [], 1))

    def test_a_wrong_recurring_entry_is_explained_and_not_saved(self) -> None:
        app = self._page()
        app.text_input(key="plan_new_amount").set_value("viel")
        app = self._run(app.button(key="plan_new_save").click())
        self.assertEqual([error.value for error in app.error], [f"Amount: {BAD_AMOUNT}"])
        self.assertEqual(list_recurrences(), [])

    def test_categories_are_managed_on_the_page_and_offered_for_a_transaction(self) -> None:
        saved = add_transaction(_entry("2026-11-20", OPERATING_EXPENSE, "850", "rent"))
        add_transaction(_entry("2026-11-21", OPERATING_INCOME, "642,60", "services"))
        app = self._page()
        shown = self._shown(app)
        self.assertIn("**Business rent** · Expense · 1 transaction(s) · **850,00 EUR** · 100,0 %", shown)
        self.assertIn("**Service revenue** · Income · 1 transaction(s) · **642,60 EUR** · 100,0 %", shown)
        self.assertIn("**Utilities** · Expense · Default", shown)

        app.selectbox(key="cat_new_kind").set_value(EXPENSE)
        app.text_input(key="cat_new_name").set_value("Henna paste")
        app = self._run(app.button(key="cat_new_save").click())

        self.assertEqual(app.success[0].value, "The category was added.")
        own = list_categories(EXPENSE)[-1]
        self.assertEqual((own.name, own.is_default), ("Henna paste", False))
        self.assertIn("Henna paste", app.selectbox(key="cash_new_category_operating_expense").options)
        self.assertIn("**Henna paste** · Expense · Your own", self._shown(app))
        # The same name again is refused.
        app.text_input(key="cat_new_name").set_value("henna paste")
        app = self._run(app.button(key="cat_new_save").click())
        self.assertEqual([error.value for error in app.error], [f"Name: {DUPLICATE_NAME}"])

        app = self._run(app.selectbox(key="cat_edit_id").set_value("rent"))
        self.assertNotIn("cat_edit_delete", [button.key for button in app.button])
        app.text_input(key="cat_edit_name").set_value("Studio rent")
        app = self._run(app.button(key="cat_edit_rename").click())
        self.assertEqual(get_transaction(saved.transaction_id).category_label, "Studio rent")
        self.assertIn("**Studio rent** · Expense · 1 transaction(s)", self._shown(app))
        app = self._run(app.button(key="cat_edit_archive").click())
        self.assertTrue(get_category("rent").archived)
        self.assertNotIn("Studio rent", app.selectbox(key="cash_new_category_operating_expense").options)
        self.assertNotIn("**Studio rent** · Expense · Default", self._shown(app))
        app = self._run(app.toggle(key="cat_show_archived").set_value(True))
        self.assertIn("**Studio rent** · Expense · Default · Archived · used 1 time(s)", self._shown(app))
        app = self._run(app.button(key="cat_edit_restore").click())
        self.assertFalse(get_category("rent").archived)

        # A category of one's own can be deleted while nothing uses it.
        add_transaction(_entry("2026-11-22", OPERATING_EXPENSE, "40", own.category_id))
        app = self._run(app.selectbox(key="cat_edit_id").set_value(own.category_id))
        app = self._run(app.button(key="cat_edit_delete").click())
        self.assertEqual([error.value for error in app.error], [CATEGORY_IN_USE])
        self.assertIsNotNone(get_category(own.category_id))

    def test_the_page_of_another_workspace_shows_none_of_it(self) -> None:
        add_category(EXPENSE, "Henna paste")
        add_recurrence(_rule(start="2026-12-01"))
        generate_planned(date(2027, 1, 31))
        self.workspace_id = create_business_workspace(ANNA, "Zweites Geschäft").workspace_id

        app = self._page()

        shown = self._shown(app)
        self.assertNotIn("Henna paste", shown)
        self.assertNotIn("Immobilien Muster KG", shown)
        self.assertIn("No recurring entries yet.", shown)
        self.assertIn("0 planned entries", shown)
        self.assertEqual([button.key for button in app.button if str(button.key).startswith("plan_complete")], [])
        self.assertNotIn("Henna paste", app.selectbox(key="cash_new_category_operating_expense").options)


if __name__ == "__main__":
    unittest.main()
