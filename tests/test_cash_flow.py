"""The cash flow of a business workspace: its transactions, sums, history, isolation, and page."""

import io
import json
import unittest
import zipfile
from datetime import date
from decimal import Decimal

import business_samples as samples
import database_key  # noqa: F401  (a key for the temporary test databases)
import invoice_samples as invoices_of
from speed import slow
from streamlit.testing.v1 import AppTest
from test_business_documents import ANNA, BEN, _InboxTestCase

from document_assistant import database
from document_assistant.account_data import export_account
from document_assistant.cash_flow import (
    AMOUNT_TOO_LARGE,
    BAD_AMOUNT,
    BAD_CATEGORY,
    BAD_CHOICE,
    BAD_CURRENCY,
    BAD_DATE,
    BAD_OPENING_AMOUNT,
    BAD_TYPE,
    CATEGORIES_OF,
    CATEGORY_NEEDED,
    CREATED,
    DELETED,
    DEPOSIT_REFUND,
    INTERNAL_TRANSFER,
    IS_DELETED,
    LOAN_RECEIPT,
    LOAN_REPAYMENT,
    MANUAL,
    NO_CATEGORY_FOR_TYPE,
    NO_SUCH_DOCUMENT,
    NO_SUCH_INVOICE,
    NOT_BUSINESS,
    NOT_DELETED,
    NOT_SAVED,
    OPERATING_EXPENSE,
    OPERATING_INCOME,
    OWNER_CONTRIBUTION,
    PRIVATE_WITHDRAWAL,
    RECONCILED,
    RESTORED,
    SECURITY_DEPOSIT,
    SIGNS,
    TEXT_TOO_LONG,
    TYPE_LABELS,
    UNRECONCILED,
    CashFlowError,
    add_transaction,
    clean_amount,
    clean_date,
    delete_transaction,
    get_transaction,
    restore_transaction,
    transaction_history,
    update_transaction,
)
from document_assistant.cash_flow_opening import opening_balance, opening_balance_history, set_opening_balance
from document_assistant.cash_flow_queries import (
    Filter,
    balance_on,
    find_transactions,
    list_transactions,
    sort_transactions,
    totals,
)
from document_assistant.document_store import (
    SCHEMA_VERSION,
    WorkspaceAccessError,
    list_documents,
    user_database_path,
    workspace_database_path,
)
from document_assistant.invoices import UNKNOWN_STATUS, get_invoice
from document_assistant.schema_rollback import rollback_database, schema_version
from document_assistant.workspaces import create_business_workspace

TODAY = date(2026, 12, 1)
# What the fictional workshop took in and paid out in November: (day, type, amount, category, who, how).
NOVEMBER = (
    ("2026-11-02", OWNER_CONTRIBUTION, "2000,00", "", "Jonas Beispiel", "bank_transfer"),
    ("2026-11-03", OPERATING_EXPENSE, "476,00", "materials", "Radteile Muster GmbH", "bank_transfer"),
    ("2026-11-05", OPERATING_INCOME, "642,60", "services", "Kurierdienst Flink GmbH", "bank_transfer"),
    ("2026-11-10", INTERNAL_TRANSFER, "300,00", "", "Kasse", "cash"),
    ("2026-11-12", OPERATING_INCOME, "89,90", "goods_sold", "Laufkundschaft", "cash"),
    ("2026-11-15", LOAN_RECEIPT, "5.000,00", "", "Musterbank eG", "bank_transfer"),
    ("2026-11-20", OPERATING_EXPENSE, "850,00", "rent", "Immobilien Muster KG", "direct_debit"),
    ("2026-11-25", LOAN_REPAYMENT, "150,00", "", "Musterbank eG", "direct_debit"),
    ("2026-11-28", PRIVATE_WITHDRAWAL, "400,00", "", "Jonas Beispiel", "bank_transfer"),
)


def _entry(day: str, kind: str, amount: str, category: str = "", who: str = "", how: str = "", **more) -> dict:
    return {
        "transaction_date": day,
        "transaction_type": kind,
        "amount": amount,
        "category": category,
        "counterparty": who,
        "payment_method": how,
        **more,
    }


class _CashFlowTestCase(_InboxTestCase):
    def _november(self) -> list[int]:
        return [add_transaction(_entry(*row)).transaction_id for row in NOVEMBER]

    def _problems(self, entries: dict) -> dict[str, str]:
        with self.assertRaises(CashFlowError) as refused:
            add_transaction(entries)
        return refused.exception.problems


class ModelTests(_CashFlowTestCase):
    def test_a_transaction_is_saved_with_every_field_and_the_workspace_it_is_in(self) -> None:
        saved = add_transaction(
            _entry(
                "03.11.2026",
                OPERATING_EXPENSE,
                "1.234,56",
                "materials",
                "  Radteile   Muster GmbH ",
                "bank_transfer",
                description="Ketten und Ritzel",
                currency="eur",
            )
        )

        self.assertEqual(saved.workspace_id, self.business.workspace_id)
        self.assertEqual((saved.transaction_date, saved.transaction_type), (date(2026, 11, 3), OPERATING_EXPENSE))
        self.assertEqual((saved.amount, saved.currency), (Decimal("1234.56"), "EUR"))
        self.assertIsInstance(saved.amount, Decimal)
        self.assertEqual((saved.category, saved.payment_method), ("materials", "bank_transfer"))
        self.assertEqual((saved.counterparty, saved.description), ("Radteile Muster GmbH", "Ketten und Ritzel"))
        self.assertEqual((saved.source, saved.reconciliation_status), (MANUAL, UNRECONCILED))
        self.assertEqual((saved.document_id, saved.invoice_id, saved.deleted), ("", "", False))
        self.assertTrue(saved.created_at and saved.created_at == saved.updated_at)
        self.assertEqual(get_transaction(saved.transaction_id), saved)

    def test_amounts_are_decimal_numbers_and_exact(self) -> None:
        for entry, stored in (("0,10", "0.10"), ("0.2", "0.20"), ("1.234,56", "1234.56"), (Decimal("7.5"), "7.50")):
            self.assertEqual(clean_amount(entry), stored)
        ids = [
            add_transaction(_entry("2026-11-01", OPERATING_INCOME, amount, "services")) for amount in ("0,10", "0,20")
        ]
        # With floats this sum would be 0.30000000000000004.
        self.assertEqual(sum(transaction.amount for transaction in ids), Decimal("0.30"))
        for wrong in ("", "abc", "0", "0,00", "-5", "1,234", "12,3,4", "1e3", "NaN", 12.5, True, Decimal("1.234")):
            with self.subTest(wrong=wrong), self.assertRaises(CashFlowError) as refused:
                clean_amount(wrong)
            self.assertEqual(refused.exception.problems, {"amount": BAD_AMOUNT})
        with self.assertRaises(CashFlowError) as refused:
            clean_amount("1000000000,00")
        self.assertEqual(refused.exception.problems, {"amount": AMOUNT_TOO_LARGE})

    def test_dates_are_real_days_or_refused(self) -> None:
        self.assertEqual(clean_date("3.11.2026"), "2026-11-03")
        self.assertEqual(clean_date(date(2026, 11, 3)), "2026-11-03")
        for wrong in ("", "31.02.2026", "November", "17.11.2026 oder so", "2026-13-01"):
            with self.subTest(wrong=wrong), self.assertRaises(CashFlowError):
                clean_date(wrong)

    def test_everything_that_is_wrong_with_an_entry_is_said_and_nothing_is_saved(self) -> None:
        problems = self._problems(
            _entry("gestern", "gift", "viel", how="barter", currency="Euro", description="x" * 201, who="y" * 121)
        )
        self.assertEqual(
            problems,
            {
                "transaction_date": BAD_DATE,
                "transaction_type": BAD_TYPE,
                "amount": BAD_AMOUNT,
                "currency": BAD_CURRENCY,
                "payment_method": BAD_CHOICE,
                "description": TEXT_TOO_LONG,
                "counterparty": TEXT_TOO_LONG,
            },
        )
        self.assertEqual(find_transactions(Filter(include_deleted=True)), [])

    def test_only_income_and_expenses_have_a_category_and_only_one_of_their_own(self) -> None:
        self.assertEqual(self._problems(_entry("2026-11-01", OPERATING_INCOME, "10"))["category"], CATEGORY_NEEDED)
        self.assertEqual(self._problems(_entry("2026-11-01", OPERATING_INCOME, "10", "rent"))["category"], BAD_CATEGORY)
        self.assertEqual(
            self._problems(_entry("2026-11-01", OPERATING_EXPENSE, "10", "services"))["category"], BAD_CATEGORY
        )
        for kind in set(TYPE_LABELS) - set(CATEGORIES_OF):
            with self.subTest(kind=kind):
                self.assertEqual(
                    self._problems(_entry("2026-11-01", kind, "10", "rent"))["category"], NO_CATEGORY_FOR_TYPE
                )
                self.assertEqual(add_transaction(_entry("2026-11-01", kind, "10")).category, "")

    def test_the_type_says_what_a_transaction_does_to_the_balance(self) -> None:
        self.assertEqual(set(SIGNS), set(TYPE_LABELS))
        came_in = {kind for kind, sign in SIGNS.items() if sign > 0}
        # A deposit that comes back is money in; paying one is money out, but no expense.
        self.assertEqual(came_in, {OPERATING_INCOME, OWNER_CONTRIBUTION, LOAN_RECEIPT, DEPOSIT_REFUND})
        self.assertEqual(SIGNS[SECURITY_DEPOSIT], -1)
        self.assertEqual([kind for kind, sign in SIGNS.items() if sign == 0], [INTERNAL_TRANSFER])
        spent = add_transaction(_entry("2026-11-01", PRIVATE_WITHDRAWAL, "400"))
        moved = add_transaction(_entry("2026-11-01", INTERNAL_TRANSFER, "300"))
        self.assertEqual((spent.signed_amount, moved.signed_amount), (Decimal("-400.00"), Decimal("0.00")))


class EditingTests(_CashFlowTestCase):
    def test_a_change_is_saved_and_kept_in_the_history_with_the_value_before(self) -> None:
        saved = add_transaction(_entry("2026-11-03", OPERATING_EXPENSE, "476,00", "materials"), note="vom Kontoauszug")

        changed = update_transaction(
            saved.transaction_id, {"amount": "467,00", "reconciliation_status": RECONCILED}, note="Zahlendreher"
        )

        self.assertEqual(changed, ["amount", "reconciliation_status"])
        after = get_transaction(saved.transaction_id)
        self.assertEqual((after.amount, after.reconciliation_status), (Decimal("467.00"), RECONCILED))
        self.assertGreaterEqual(after.updated_at, saved.updated_at)
        history = transaction_history(saved.transaction_id)
        self.assertEqual(
            [(change.change, change.old_value, change.new_value, change.note) for change in history],
            [
                ("reconciliation_status", UNRECONCILED, RECONCILED, "Zahlendreher"),
                ("amount", "476.00", "467.00", "Zahlendreher"),
                (CREATED, "", "2026-11-03 operating_expense 476.00 EUR", "vom Kontoauszug"),
            ],
        )
        # An entry equal to what is stored changes nothing and adds nothing to the history.
        self.assertEqual(update_transaction(saved.transaction_id, {"amount": "467,00", "currency": "EUR"}), [])
        self.assertEqual(len(transaction_history(saved.transaction_id)), 3)

    def test_a_change_is_checked_against_the_whole_transaction(self) -> None:
        saved = add_transaction(_entry("2026-11-03", OPERATING_EXPENSE, "476,00", "materials"))
        for entries, field, problem in (
            ({"transaction_type": OPERATING_INCOME}, "category", BAD_CATEGORY),
            ({"transaction_type": INTERNAL_TRANSFER}, "category", NO_CATEGORY_FOR_TYPE),
            ({"category": ""}, "category", CATEGORY_NEEDED),
            ({"amount": "-1"}, "amount", BAD_AMOUNT),
            ({"transaction_date": "32.01.2026"}, "transaction_date", BAD_DATE),
        ):
            with self.subTest(entries=entries), self.assertRaises(CashFlowError) as refused:
                update_transaction(saved.transaction_id, entries)
            self.assertEqual(refused.exception.problems, {field: problem})
        self.assertEqual(get_transaction(saved.transaction_id), saved)
        self.assertEqual(
            update_transaction(saved.transaction_id, {"transaction_type": INTERNAL_TRANSFER, "category": ""}),
            ["transaction_type", "category"],
        )
        with self.assertRaises(ValueError):
            update_transaction(saved.transaction_id, {"workspace_id": "0" * 16})
        with self.assertRaises(CashFlowError) as refused:
            update_transaction(9999, {"amount": "1"})
        self.assertEqual(refused.exception.problems, {"": NOT_SAVED})

    def test_a_deleted_transaction_keeps_its_row_leaves_every_sum_and_can_be_restored(self) -> None:
        ids = self._november()
        rent = ids[6]

        delete_transaction(rent, note="doppelt erfasst")

        self.assertEqual(len(find_transactions()), 8)
        self.assertTrue(get_transaction(rent).deleted)
        self.assertEqual([found.transaction_id for found in find_transactions(Filter(only_deleted=True))], [rent])
        self.assertEqual(len(find_transactions(Filter(include_deleted=True))), 9)
        self.assertEqual(
            totals(find_transactions(Filter(include_deleted=True)))["EUR"].operating_expense, Decimal("476.00")
        )
        for action in (lambda: update_transaction(rent, {"amount": "1"}), lambda: delete_transaction(rent)):
            with self.assertRaises(CashFlowError) as refused:
                action()
            self.assertEqual(refused.exception.problems, {"": IS_DELETED})

        restore_transaction(rent)

        self.assertFalse(get_transaction(rent).deleted)
        self.assertEqual(totals(find_transactions())["EUR"].operating_expense, Decimal("1326.00"))
        self.assertEqual(
            [(change.change, change.note) for change in transaction_history(rent)[:2]],
            [(RESTORED, ""), (DELETED, "doppelt erfasst")],
        )
        with self.assertRaises(CashFlowError) as refused:
            restore_transaction(rent)
        self.assertEqual(refused.exception.problems, {"": NOT_DELETED})


class QueryTests(_CashFlowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.ids = self._november()

    def test_filters_narrow_the_list_and_can_be_combined(self) -> None:
        def days(wanted: Filter) -> list[int]:
            return sorted(found.transaction_date.day for found in find_transactions(wanted))

        self.assertEqual(len(find_transactions()), 9)
        self.assertEqual(days(Filter(date_from=date(2026, 11, 10), date_to=date(2026, 11, 20))), [10, 12, 15, 20])
        self.assertEqual(days(Filter(types=(OPERATING_INCOME, OPERATING_EXPENSE))), [3, 5, 12, 20])
        self.assertEqual(days(Filter(categories=("rent", "services"))), [5, 20])
        self.assertEqual(days(Filter(payment_methods=("cash",))), [10, 12])
        self.assertEqual(days(Filter(amount_from=Decimal("476.00"), amount_to=Decimal("850"))), [3, 5, 20])
        self.assertEqual(days(Filter(text="musterBANK")), [15, 25])
        self.assertEqual(days(Filter(types=(OPERATING_EXPENSE,), payment_methods=("direct_debit",))), [20])
        self.assertEqual(days(Filter(currency="usd")), [])
        update_transaction(self.ids[1], {"reconciliation_status": RECONCILED})
        self.assertEqual(days(Filter(reconciliation_status=RECONCILED)), [3])

    def test_the_list_is_sorted_as_asked_and_equal_ones_stay_in_a_fixed_order(self) -> None:
        found = find_transactions()
        self.assertEqual([item.transaction_date.day for item in found], [28, 25, 20, 15, 12, 10, 5, 3, 2])
        by_amount = sort_transactions(found, "amount", descending=False)
        self.assertEqual([str(item.amount) for item in by_amount[:3]], ["89.90", "150.00", "300.00"])
        self.assertEqual(str(sort_transactions(found, "amount")[0].amount), "5000.00")
        by_name = sort_transactions(found, "counterparty", descending=False)
        self.assertEqual(by_name[0].counterparty, "Immobilien Muster KG")
        twice = [add_transaction(_entry("2026-11-28", OPERATING_INCOME, "1", "services")).transaction_id for _ in "ab"]
        latest = sort_transactions(find_transactions(), "transaction_date")[:3]
        self.assertEqual([item.transaction_id for item in latest], [twice[1], twice[0], self.ids[8]])
        with self.assertRaises(ValueError):
            sort_transactions(found, "workspace_id")

    def test_pages_hold_what_was_asked_for_and_say_how_many_there_are(self) -> None:
        first = list_transactions(page_size=4)
        self.assertEqual((first.total, first.pages, first.page, len(first.items)), (9, 3, 1, 4))
        last = list_transactions(page=3, page_size=4)
        self.assertEqual([item.transaction_date.day for item in last.items], [2])
        seen = [
            item.transaction_id for number in (1, 2, 3) for item in list_transactions(page=number, page_size=4).items
        ]
        self.assertEqual(sorted(seen), sorted(self.ids))
        self.assertEqual(len(set(seen)), 9)
        # A page that does not exist is the nearest one that does.
        self.assertEqual(list_transactions(page=99, page_size=4).page, 3)
        self.assertEqual(list_transactions(page=0, page_size=4).page, 1)
        income = list_transactions(Filter(types=(OPERATING_INCOME,)), "amount", False, 1, 1)
        self.assertEqual((income.total, income.pages, str(income.items[0].amount)), (2, 2, "89.90"))
        empty = list_transactions(Filter(text="gibt es nicht"))
        self.assertEqual((empty.items, empty.total, empty.pages, empty.page), ((), 0, 1, 1))
        for wrong in (0, 201, 2.5):
            with self.assertRaises(ValueError):
                list_transactions(page_size=wrong)

    def test_transfers_contributions_withdrawals_and_loans_are_neither_income_nor_expense(self) -> None:
        euro = totals(find_transactions())["EUR"]

        self.assertEqual((euro.operating_income, euro.operating_expense), (Decimal("732.50"), Decimal("1326.00")))
        self.assertEqual(euro.operating_result, Decimal("-593.50"))
        self.assertEqual((euro.owner_contributions, euro.private_withdrawals), (Decimal("2000.00"), Decimal("400.00")))
        self.assertEqual((euro.loan_receipts, euro.loan_repayments), (Decimal("5000.00"), Decimal("150.00")))
        self.assertEqual((euro.internal_transfers, euro.count), (Decimal("300.00"), 9))
        # 732.50 - 1326.00 + 2000 - 400 + 5000 - 150: the transfer of 300 is not in it.
        self.assertEqual(euro.net_change, Decimal("5856.50"))
        self.assertEqual(euro.by_category, {"materials": Decimal("476.00"), "services": Decimal("642.60"),
                                            "goods_sold": Decimal("89.90"), "rent": Decimal("850.00")})  # fmt: skip
        # A second transfer changes the transfers and nothing else.
        add_transaction(_entry("2026-11-29", INTERNAL_TRANSFER, "1.000,00"))
        after = totals(find_transactions())["EUR"]
        self.assertEqual(after.internal_transfers, Decimal("1300.00"))
        self.assertEqual(
            (after.operating_income, after.operating_expense, after.net_change),
            (euro.operating_income, euro.operating_expense, euro.net_change),
        )

    def test_currencies_are_added_up_apart(self) -> None:
        add_transaction(_entry("2026-11-30", OPERATING_INCOME, "100", "services", currency="USD"))
        found = totals(find_transactions())
        self.assertEqual(list(found), ["EUR", "USD"])
        self.assertEqual(
            (found["USD"].operating_income, found["EUR"].operating_income), (Decimal("100.00"), Decimal("732.50"))
        )

    def test_the_balance_is_the_opening_balance_with_the_transactions_since(self) -> None:
        self.assertIsNone(opening_balance())
        self.assertIsNone(balance_on(TODAY))

        set_opening_balance("01.11.2026", "1.000,00", note="Kontostand laut Auszug")

        balance = balance_on(TODAY)
        self.assertEqual(
            (balance.net_change, balance.amount, balance.before_opening), (Decimal("5856.50"), Decimal("6856.50"), 0)
        )
        # Up to the 10th: +2000 - 476 + 642.60, and the transfer of that day adds nothing.
        self.assertEqual(balance_on(date(2026, 11, 10)).amount, Decimal("3166.60"))
        # What was before the day of the opening balance is in it already.
        moved = set_opening_balance(date(2026, 11, 15), Decimal("-250.00"))
        self.assertEqual((moved.amount, moved.version), (Decimal("-250.00"), 2))
        later = balance_on(TODAY)
        self.assertEqual((later.before_opening, later.amount), (5, Decimal("3350.00")))
        self.assertEqual([found.version for found in opening_balance_history()], [2, 1])
        self.assertEqual(opening_balance_history()[1].note, "Kontostand laut Auszug")
        for day, amount, currency, field, problem in (
            ("bald", "1", "EUR", "balance_date", BAD_DATE),
            ("01.11.2026", "viel", "EUR", "amount", BAD_OPENING_AMOUNT),
            ("01.11.2026", 10.5, "EUR", "amount", BAD_OPENING_AMOUNT),
            ("01.11.2026", "1", "Euro", "currency", BAD_CURRENCY),
        ):
            with self.subTest(field=field), self.assertRaises(CashFlowError) as refused:
                set_opening_balance(day, amount, currency)
            self.assertEqual(refused.exception.problems, {field: problem})
        self.assertEqual(len(opening_balance_history()), 2)


class AssociationTests(_CashFlowTestCase):
    def test_a_document_and_an_invoice_of_the_workspace_can_be_named(self) -> None:
        invoice = self._add("lieferantenrechnung.pdf", samples.pdf(invoices_of.SUPPLIER_LINES)).document.document_id
        record = self._add("kontoauszug.pdf", samples.pdf(invoices_of.BANK_LINES)).document.document_id

        saved = add_transaction(
            _entry("2026-11-05", OPERATING_EXPENSE, "476,00", "materials", invoice_id=invoice, document_id=record)
        )

        self.assertEqual((saved.invoice_id, saved.invoice_name), (invoice, "lieferantenrechnung.pdf"))
        self.assertEqual((saved.document_id, saved.document_name), (record, "kontoauszug.pdf"))
        self.assertEqual(len(find_transactions(Filter(invoice_id=invoice))), 1)
        self.assertEqual(find_transactions(Filter(document_id=invoice)), [])
        # Naming an invoice says nothing about whether it is paid: that stays the person's decision.
        self.assertEqual(get_invoice(invoice).payment_status, UNKNOWN_STATUS)
        self.assertEqual(
            update_transaction(saved.transaction_id, {"invoice_id": "", "document_id": ""}),
            ["document_id", "invoice_id"],
        )

    def test_what_is_not_in_the_workspace_cannot_be_named(self) -> None:
        record = self._add("kontoauszug.pdf", samples.pdf(invoices_of.BANK_LINES)).document.document_id
        self.assertEqual(
            self._problems(_entry("2026-11-05", OPERATING_EXPENSE, "1", "materials", invoice_id=record)),
            {"invoice_id": NO_SUCH_INVOICE},
        )
        self.assertEqual(
            self._problems(_entry("2026-11-05", OPERATING_EXPENSE, "1", "materials", document_id="f" * 64)),
            {"document_id": NO_SUCH_DOCUMENT},
        )
        # A document of the same account's second workspace is not one of this workspace.
        saved = add_transaction(_entry("2026-11-05", OPERATING_EXPENSE, "1", "materials", document_id=record))
        self.workspace_id = create_business_workspace(ANNA, "Zweites Geschäft").workspace_id
        self.assertEqual(
            self._problems(_entry("2026-11-05", OPERATING_EXPENSE, "1", "materials", document_id=record)),
            {"document_id": NO_SUCH_DOCUMENT},
        )
        self.assertIsNone(get_transaction(saved.transaction_id))


class IsolationTests(_CashFlowTestCase):
    def test_a_transaction_is_in_the_workspace_it_was_entered_in_and_in_no_other(self) -> None:
        ids = self._november()
        set_opening_balance("01.11.2026", "1000")
        first = self.business.workspace_id

        self.workspace_id = create_business_workspace(ANNA, "Zweites Geschäft").workspace_id
        self.assertEqual((find_transactions(Filter(include_deleted=True)), opening_balance()), ([], None))
        self.assertIsNone(get_transaction(ids[0]))
        own = add_transaction(_entry("2026-11-03", OPERATING_INCOME, "50", "services"))
        self.assertEqual(own.workspace_id, self.workspace_id)
        # IDs are counted in each workspace: the same number is another transaction there.
        self.assertEqual(own.transaction_id, ids[0])
        update_transaction(own.transaction_id, {"amount": "55"})
        delete_transaction(own.transaction_id)

        self.workspace_id = first
        self.assertEqual(len(find_transactions()), 9)
        untouched = get_transaction(ids[0])
        self.assertEqual((untouched.transaction_type, str(untouched.amount)), (OWNER_CONTRIBUTION, "2000.00"))
        self.assertEqual(len(transaction_history(ids[0])), 1)
        self.assertEqual(balance_on(TODAY).amount, Decimal("6856.50"))
        self.assertEqual({found.workspace_id for found in find_transactions()}, {first})

    def test_another_account_is_refused_everywhere(self) -> None:
        ids = self._november()
        self.user = BEN
        for action in (
            find_transactions,
            list_transactions,
            opening_balance,
            opening_balance_history,
            lambda: balance_on(TODAY),
            lambda: get_transaction(ids[0]),
            lambda: transaction_history(ids[0]),
            lambda: add_transaction(_entry("2026-11-03", OPERATING_INCOME, "50", "services")),
            lambda: update_transaction(ids[0], {"amount": "1"}),
            lambda: delete_transaction(ids[0]),
            lambda: restore_transaction(ids[0]),
            lambda: set_opening_balance("01.11.2026", "1"),
        ):
            with self.assertRaises(WorkspaceAccessError):
                action()
        for wrong in ("..", f"../{self.business.workspace_id}", self.business.workspace_id.upper(), ""):
            self.user, self.workspace_id = ANNA, wrong
            with self.subTest(workspace=wrong), self.assertRaises(WorkspaceAccessError):
                find_transactions()
        self.workspace_id = self.business.workspace_id
        self.assertEqual(len(find_transactions()), 9)

    def test_the_personal_workspace_has_no_cash_flow_and_keeps_what_it_has(self) -> None:
        self._november()
        self.workspace_id = None
        before = list_documents()

        self.assertEqual(find_transactions(), [])
        self.assertIsNone(balance_on(TODAY))
        for action in (
            lambda: add_transaction(_entry("2026-11-03", OPERATING_INCOME, "50", "services")),
            lambda: update_transaction(1, {"amount": "1"}),
            lambda: delete_transaction(1),
            lambda: set_opening_balance("01.11.2026", "1"),
        ):
            with self.assertRaises(CashFlowError) as refused:
                action()
            self.assertEqual(refused.exception.problems, {"": NOT_BUSINESS})
        self.assertEqual(find_transactions(Filter(include_deleted=True)), [])
        self.assertEqual(list_documents(), before)


class StorageTests(_CashFlowTestCase):
    def test_the_download_holds_the_transactions_their_history_and_the_opening_balance(self) -> None:
        ids = self._november()
        delete_transaction(ids[0])
        set_opening_balance("01.11.2026", "1000")

        archive = zipfile.ZipFile(io.BytesIO(export_account()))

        folder = "business-Beispiel Fahrradwerkstatt/database"
        rows = json.loads(archive.read(f"{folder}/cash_flow_transactions.json"))
        self.assertEqual((len(rows), sum(row["deleted_at"] is not None for row in rows)), (9, 1))
        self.assertEqual(len(json.loads(archive.read(f"{folder}/cash_flow_changes.json"))), 10)
        [balance] = json.loads(archive.read(f"{folder}/cash_flow_opening_balances.json"))
        self.assertEqual(balance["amount"], "1000.00")
        self.assertEqual(json.loads(archive.read("database/cash_flow_transactions.json")), [])

    def test_the_tables_come_with_version_8_and_going_back_refuses_a_database_that_holds_any(self) -> None:
        self.assertGreaterEqual(SCHEMA_VERSION, 8)
        self._november()
        business = workspace_database_path(ANNA, self.business.workspace_id)

        with self.assertRaises(database.Error):
            rollback_database(business, 7)

        self.assertEqual(schema_version(business), SCHEMA_VERSION)
        self.assertEqual(len(find_transactions()), 9)
        # In Personal the tables are empty, so that database can go back.
        self.workspace_id = None
        self.assertEqual(find_transactions(), [])
        self.assertEqual(rollback_database(user_database_path(ANNA), 7), SCHEMA_VERSION)
        self.assertEqual(schema_version(user_database_path(ANNA)), 7)
        # The newer app brings it up to date again.
        self.assertEqual(find_transactions(), [])
        self.assertEqual(schema_version(user_database_path(ANNA)), SCHEMA_VERSION)

    def test_a_workspace_with_only_an_opening_balance_is_not_taken_back_either(self) -> None:
        set_opening_balance("01.11.2026", "0")
        with self.assertRaises(database.Error):
            rollback_database(workspace_database_path(ANNA, self.business.workspace_id), 7)


def _cash_app() -> None:
    from datetime import date

    from document_assistant.cash_flow_ui import render_cash_flow_page

    render_cash_flow_page(date(2026, 12, 1))


@slow
class PageTests(_CashFlowTestCase):
    def _run(self, target) -> AppTest:
        """Run the page again; target is the page or a widget of it that was just set or clicked."""
        app = target.run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def _page(self) -> AppTest:
        return self._run(AppTest.from_function(_cash_app, default_timeout=60))

    def _shown(self, app: AppTest) -> str:
        return "\n".join(element.value for element in [*app.markdown, *app.caption])

    def test_a_transaction_is_entered_on_the_page_and_listed_with_the_sums(self) -> None:
        app = self._page()
        self.assertIn("No transactions yet", app.info[0].value)

        app.date_input(key="cash_new_transaction_date").set_value(date(2026, 11, 20))
        app.selectbox(key="cash_new_category_operating_expense").set_value("rent")
        app.text_input(key="cash_new_amount").set_value("850,00")
        app.text_input(key="cash_new_counterparty").set_value("Immobilien Muster KG")
        app.selectbox(key="cash_new_payment_method").set_value("direct_debit")
        self._run(app.button(key="cash_new_save").click())

        [saved] = find_transactions()
        self.assertEqual(
            (saved.transaction_date, saved.transaction_type, saved.amount, saved.category),
            (date(2026, 11, 20), OPERATING_EXPENSE, Decimal("850.00"), "rent"),
        )
        self.assertEqual((saved.counterparty, saved.payment_method), ("Immobilien Muster KG", "direct_debit"))
        self.assertEqual(saved.workspace_id, self.business.workspace_id)
        self.assertEqual(app.success[0].value, "The transaction was saved.")
        self.assertIn("**20.11.2026** · Operating expense · **− 850,00 EUR** · Business rent", self._shown(app))
        self.assertEqual(app.text_input(key="cash_new_amount").value, "")

        # A transfer is entered without a category and is in no sum of income or expenses.
        self._run(app.selectbox(key="cash_new_transaction_type").set_value(INTERNAL_TRANSFER))
        app.text_input(key="cash_new_amount").set_value("300")
        self._run(app.button(key="cash_new_save").click())

        self.assertEqual(len(find_transactions()), 2)
        self.assertIn("↔ 300,00 EUR", self._shown(app))
        self.assertIn("internal transfers 300,00 EUR", self._shown(app))
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(
            (metrics["Operating income"], metrics["Operating expenses"], metrics["Operating result"]),
            ("0,00 EUR", "850,00 EUR", "-850,00 EUR"),
        )

    def test_a_wrong_entry_is_explained_and_not_saved(self) -> None:
        app = self._page()
        app.text_input(key="cash_new_amount").set_value("-5")
        app.text_input(key="cash_new_currency").set_value("E")
        self._run(app.button(key="cash_new_save").click())

        self.assertEqual(find_transactions(Filter(include_deleted=True)), [])
        self.assertEqual([error.value for error in app.error], [f"Amount: {BAD_AMOUNT}", f"Currency: {BAD_CURRENCY}"])
        # What was typed is still there to be corrected.
        self.assertEqual(app.text_input(key="cash_new_amount").value, "-5")

    def test_a_transaction_is_changed_on_the_page_and_its_history_is_shown(self) -> None:
        ids = self._november()
        materials = ids[1]
        app = self._page()

        self._run(app.button(key=f"cash_edit_{materials}").click())
        self.assertEqual(app.subheader[0].value, "Edit transaction")
        self.assertEqual(app.text_input(key=f"cash_{materials}_amount").value, "476,00")
        app.text_input(key=f"cash_{materials}_amount").set_value("467,00")
        app.text_input(key=f"cash_{materials}_note").set_value("Zahlendreher")
        self._run(app.button(key=f"cash_{materials}_save").click())

        self.assertEqual(app.success[0].value, "The changes were saved.")
        self.assertEqual(get_transaction(materials).amount, Decimal("467.00"))
        self.assertEqual(
            [(change.change, change.old_value, change.new_value) for change in transaction_history(materials)][:1],
            [("amount", "476.00", "467.00")],
        )
        self.assertIn("− 467,00 EUR", self._shown(app))
        # Every other transaction is as it was.
        self.assertEqual(totals(find_transactions())["EUR"].operating_expense, Decimal("1317.00"))
        self.assertEqual(sum(len(transaction_history(found)) for found in ids), 10)

        self._run(app.button(key=f"cash_edit_{materials}").click())
        self.assertIn("476.00 → 467.00 · Zahlendreher", self._shown(app))
        self._run(app.button(key=f"cash_{materials}_cancel").click())
        headers = [header.value for header in app.subheader]
        self.assertIn("Transactions", headers)
        self.assertNotIn("Edit transaction", headers)

    def test_the_list_is_filtered_paged_deleted_from_and_restored_to(self) -> None:
        ids = self._november()
        [add_transaction(_entry("2026-10-01", OPERATING_INCOME, "1", "services")) for _ in range(3)]
        app = self._page()
        self.assertIn("12 transaction(s) · page 1 of 2", self._shown(app))
        self._run(app.number_input(key="cash_page").set_value(2))
        self.assertIn("12 transaction(s) · page 2 of 2", self._shown(app))

        # A filter that leaves one page shows that page.
        self._run(app.selectbox(key="cash_filter_type").set_value(LOAN_REPAYMENT))
        self.assertIn("1 transaction(s) · page 1 of 1", self._shown(app))
        self.assertIn("Musterbank eG", self._shown(app))
        self._run(app.selectbox(key="cash_filter_type").set_value("all"))
        self._run(app.text_input(key="cash_filter_text").set_value("immobilien"))
        self.assertIn("1 transaction(s)", self._shown(app))

        rent = ids[6]
        self._run(app.button(key=f"cash_delete_{rent}").click())
        self.assertTrue(get_transaction(rent).deleted)
        self.assertIn("0 transaction(s)", self._shown(app))
        self._run(app.toggle(key="cash_show_deleted").set_value(True))
        self._run(app.button(key=f"cash_restore_{rent}").click())
        self.assertFalse(get_transaction(rent).deleted)
        self.assertEqual(app.success[0].value, "The transaction was restored.")

    def test_the_opening_balance_is_set_on_the_page_and_the_balance_follows(self) -> None:
        self._november()
        app = self._page()
        self.assertNotIn("Balance", [metric.label for metric in app.metric])

        app.date_input(key="cash_opening_date_all").set_value(date(2026, 11, 1))
        app.text_input(key="cash_opening_amount_all").set_value("1.000,00")
        self._run(app.button(key="cash_opening_save").click())

        self.assertEqual(str(opening_balance().amount), "1000.00")
        self.assertEqual({metric.label: metric.value for metric in app.metric}["Balance"], "6.856,50 EUR")
        app.text_input(key="cash_opening_amount_all").set_value("viel")
        self._run(app.button(key="cash_opening_save").click())
        self.assertEqual([error.value for error in app.error], [f"Amount: {BAD_OPENING_AMOUNT}"])
        self.assertEqual(len(opening_balance_history()), 1)

    def test_the_page_of_another_workspace_shows_and_changes_nothing_of_this_one(self) -> None:
        ids = self._november()
        first = self.business.workspace_id
        self.workspace_id = create_business_workspace(ANNA, "Zweites Geschäft").workspace_id

        app = self._page()
        self.assertIn("No transactions yet", app.info[0].value)
        self.assertNotIn("Musterbank", self._shown(app))
        self.assertEqual([button.key for button in app.button if str(button.key).startswith("cash_edit")], [])
        app.selectbox(key="cash_new_transaction_type").set_value(OWNER_CONTRIBUTION)
        self._run(app)
        app.text_input(key="cash_new_amount").set_value("75")
        self._run(app.button(key="cash_new_save").click())
        [own] = find_transactions()
        self._run(app.button(key=f"cash_edit_{own.transaction_id}").click())
        app.text_input(key=f"cash_{own.transaction_id}_amount").set_value("80")
        self._run(app.button(key=f"cash_{own.transaction_id}_save").click())
        self.assertEqual(str(get_transaction(own.transaction_id).amount), "80.00")

        self.workspace_id = first
        self.assertEqual(len(find_transactions()), 9)
        self.assertEqual(totals(find_transactions())["EUR"].net_change, Decimal("5856.50"))
        self.assertEqual(str(get_transaction(ids[0]).amount), "2000.00")
        self.assertEqual(sum(len(transaction_history(found)) for found in ids), 9)

    def test_in_the_personal_workspace_nothing_can_be_entered(self) -> None:
        self.workspace_id = None
        app = self._page()
        app.text_input(key="cash_new_amount").set_value("10")
        self._run(app.button(key="cash_new_save").click())
        self.assertEqual([error.value for error in app.error], [NOT_BUSINESS])
        self.assertEqual(find_transactions(), [])


if __name__ == "__main__":
    unittest.main()
