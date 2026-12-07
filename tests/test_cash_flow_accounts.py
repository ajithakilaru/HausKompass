"""The bank account and the cash box: each transaction is on one, and each has a balance of its own."""

import unittest
from datetime import date
from decimal import Decimal

import database_key  # noqa: F401  (a key for the temporary test databases)
from speed import slow
from streamlit.testing.v1 import AppTest
from test_cash_flow import _CashFlowTestCase, _entry
from test_cash_flow_documents import CASH_REPORT_LINES, STATEMENT_LINES
from test_cash_flow_import import _ImportTestCase

from document_assistant.cash_flow import (
    BAD_CHOICE,
    BANK_ACCOUNT,
    CASH_BOX,
    INTERNAL_TRANSFER,
    OPERATING_INCOME,
    TRANSFER_IN,
    TRANSFER_OUT,
    CashFlowError,
    add_transaction,
)
from document_assistant.cash_flow_csv import ACCOUNT, BAD_IMPORT_ACCOUNT, parse_account, suggest_mapping
from document_assistant.cash_flow_documents import read_bookings
from document_assistant.cash_flow_import import DUPLICATE, READY
from document_assistant.cash_flow_opening import opening_balance, set_opening_balance
from document_assistant.cash_flow_queries import (
    account_balances,
    balance_on,
    find_transactions,
    transfers_without_direction,
)

D = Decimal
END = date(2026, 11, 30)


class AccountTests(_CashFlowTestCase):
    def test_a_transaction_without_an_account_is_on_the_cash_box_when_paid_in_cash_else_on_the_bank(self) -> None:
        cash = add_transaction(_entry("12.11.2026", OPERATING_INCOME, "89,90", "goods_sold", how="cash"))
        bank = add_transaction(_entry("13.11.2026", OPERATING_INCOME, "100,00", "services"))
        stated = add_transaction(
            _entry("14.11.2026", OPERATING_INCOME, "50,00", "services", how="cash", account="bank")
        )

        self.assertEqual([cash.account_of, bank.account_of, stated.account_of], [CASH_BOX, BANK_ACCOUNT, BANK_ACCOUNT])
        self.assertEqual((cash.account, stated.account), ("", BANK_ACCOUNT))

    def test_an_unknown_account_or_direction_is_refused_and_only_a_transfer_keeps_a_direction(self) -> None:
        self.assertEqual(
            self._problems(_entry("12.11.2026", OPERATING_INCOME, "1", "services", account="safe"))["account"],
            BAD_CHOICE,
        )
        transfer = _entry("12.11.2026", INTERNAL_TRANSFER, "1", transfer_direction="sideways")
        self.assertEqual(self._problems(transfer)["transfer_direction"], BAD_CHOICE)

        income = add_transaction(
            _entry("12.11.2026", OPERATING_INCOME, "1", "services", transfer_direction=TRANSFER_IN)
        )
        self.assertEqual(income.transfer_direction, "")

    def test_each_account_has_its_balance_and_a_transfer_moves_money_between_them(self) -> None:
        self._november()
        # The transfer of NOVEMBER is in cash and says no direction: the cash box is not changed by it.
        self.assertEqual(transfers_without_direction(find_transactions()), 1)
        set_opening_balance("01.11.2026", "1.000,00", "EUR", account=BANK_ACCOUNT)
        set_opening_balance("01.11.2026", "200,00", "EUR", account=CASH_BOX)
        set_opening_balance("01.11.2026", "1.200,00", "EUR")

        before = account_balances(END)
        # Bank: +2000 +642,60 +5000 −476 −850 −150 −400; cash: +89,90.
        self.assertEqual((before[BANK_ACCOUNT].amount, before[CASH_BOX].amount), (D("6766.60"), D("289.90")))

        add_transaction(
            _entry("27.11.2026", INTERNAL_TRANSFER, "100,00", account="cash", transfer_direction=TRANSFER_OUT)
        )
        add_transaction(
            _entry("27.11.2026", INTERNAL_TRANSFER, "100,00", account="bank", transfer_direction=TRANSFER_IN)
        )

        after = account_balances(END)
        self.assertEqual((after[BANK_ACCOUNT].amount, after[CASH_BOX].amount), (D("6866.60"), D("189.90")))
        # Of all accounts together a transfer changes nothing, and the two add up to it.
        self.assertEqual(balance_on(END).amount, D("7056.50"))
        self.assertEqual(after[BANK_ACCOUNT].amount + after[CASH_BOX].amount, balance_on(END).amount)

    def test_an_opening_balance_is_kept_for_each_account_and_for_all_together(self) -> None:
        set_opening_balance("01.11.2026", "1.487,01", "EUR", account=BANK_ACCOUNT)
        self.assertIsNone(opening_balance())
        self.assertIsNone(opening_balance(account=CASH_BOX))
        self.assertEqual(opening_balance(account=BANK_ACCOUNT).amount, D("1487.01"))
        self.assertEqual(list(account_balances(END)), [BANK_ACCOUNT])
        with self.assertRaises(CashFlowError) as refused:
            set_opening_balance("01.11.2026", "1,00", "EUR", account="safe")
        self.assertEqual(refused.exception.problems["account"], BAD_CHOICE)


class ImportAccountTests(_ImportTestCase):
    def test_the_account_column_is_read_in_german_and_english_and_an_unknown_one_is_a_problem(self) -> None:
        self.assertEqual(
            [parse_account(word) for word in ("Bank", "Girokonto", "Kasse", "bar", "cash box")],
            [BANK_ACCOUNT, BANK_ACCOUNT, CASH_BOX, CASH_BOX, CASH_BOX],
        )
        self.assertIsNone(parse_account("Sparbuch"))
        # A column named for the account number is not taken for the account.
        self.assertNotIn(ACCOUNT, suggest_mapping(["Datum", "Betrag", "Account number"]))
        self.assertEqual(suggest_mapping(["Datum", "Betrag", "Konto", "Kontoart"])[ACCOUNT], "Kontoart")

        text = "Datum;Betrag;Konto\n03.11.2026;45,00;Kasse\n04.11.2026;-20,00;Bank\n05.11.2026;10,00;Sparbuch\n"
        preview = self._preview(text, {**_two_columns(), ACCOUNT: "Konto"})

        self.assertEqual([row.entries.get("account") for row in preview.rows[:2]], [CASH_BOX, BANK_ACCOUNT])
        self.assertEqual(preview.rows[2].problems, {ACCOUNT: BAD_IMPORT_ACCOUNT})

    def test_the_account_of_the_file_is_taken_by_rows_that_name_none(self) -> None:
        preview = self._preview("Datum;Betrag\n03.11.2026;45,00\n", _two_columns(), account=CASH_BOX)

        self.assertEqual(preview.rows[0].entries["account"], CASH_BOX)

    def test_a_transfer_takes_its_direction_from_the_sign_and_is_no_duplicate_of_its_other_half(self) -> None:
        text = (
            "Datum;Betrag;Art;Konto\n"
            "27.11.2026;-300,00;Umbuchung;Kasse\n"
            "27.11.2026;300,00;Umbuchung;Bank\n"
            "27.11.2026;300,00;Umbuchung;Bank\n"
        )
        preview = self._preview(text, {**_two_columns(), "transaction_type": "Art", ACCOUNT: "Konto"})

        self.assertEqual([row.status for row in preview.rows], [READY, READY, DUPLICATE])
        self.assertEqual([row.entries["transfer_direction"] for row in preview.rows[:2]], [TRANSFER_OUT, TRANSFER_IN])
        self.assertEqual(
            self._commit(text, {**_two_columns(), "transaction_type": "Art", ACCOUNT: "Konto"}).imported, 2
        )

    def test_a_file_without_signs_does_not_guess_the_direction_of_a_transfer(self) -> None:
        text = "Datum;Betrag;Art\n27.11.2026;300,00;Umbuchung\n28.11.2026;20,00;Ausgabe\n"

        preview = self._preview(text, {**_two_columns(), "transaction_type": "Art"})

        self.assertEqual(preview.rows[0].entries["transfer_direction"], "")

    def test_the_import_of_the_whole_file_is_unchanged_without_an_account(self) -> None:
        preview = self._preview()

        self.assertEqual({row.entries["account"] for row in preview.rows}, {""})
        self.assertEqual(preview.rows[3].entries["transfer_direction"], TRANSFER_IN)


def _two_columns() -> dict[str, str]:
    return {"transaction_date": "Datum", "amount": "Betrag"}


class StatementAccountTests(unittest.TestCase):
    def test_a_cash_report_is_the_cash_box_and_a_bank_statement_the_bank_account(self) -> None:
        self.assertEqual(read_bookings("\n".join(CASH_REPORT_LINES)).account, CASH_BOX)
        self.assertEqual(read_bookings("\n".join(STATEMENT_LINES)).account, BANK_ACCOUNT)


def _cash_app() -> None:
    from datetime import date

    from document_assistant.cash_flow_ui import render_cash_flow_page

    render_cash_flow_page(date(2026, 12, 1))


@slow
class AccountPageTests(_CashFlowTestCase):
    def _run(self, target) -> AppTest:
        app = target.run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def test_the_account_and_the_direction_of_a_transfer_are_entered_and_each_balance_is_shown(self) -> None:
        app = self._run(AppTest.from_function(_cash_app, default_timeout=60))
        app.selectbox(key="cash_opening_account").set_value(CASH_BOX)
        app = self._run(app)
        app.text_input(key="cash_opening_amount_cash").set_value("200,00")
        app.date_input(key="cash_opening_date_cash").set_value(date(2026, 11, 1))
        app = self._run(app.button(key="cash_opening_save").click())
        self.assertEqual(opening_balance(account=CASH_BOX).amount, D("200.00"))

        app.selectbox(key="cash_new_transaction_type").set_value(INTERNAL_TRANSFER)
        app = self._run(app)
        app.date_input(key="cash_new_transaction_date").set_value(date(2026, 11, 27))
        app.text_input(key="cash_new_amount").set_value("150,00")
        app.selectbox(key="cash_new_account").set_value(CASH_BOX)
        app.selectbox(key="cash_new_transfer_direction").set_value(TRANSFER_OUT)
        app = self._run(app.button(key="cash_new_save").click())

        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(metrics["Cash box"], "50,00 EUR")
        self.assertNotIn("Bank account", metrics)
        text = "\n".join(element.value for element in app.caption)
        self.assertIn("Cash box · Out of this account", text)
        self.assertNotIn("do not say whether the money went into the account", text)


if __name__ == "__main__":
    unittest.main()
