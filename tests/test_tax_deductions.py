import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import database_key  # noqa: F401  (a key for the temporary test databases)
import pymupdf
from speed import slow
from streamlit.testing.v1 import AppTest

from document_assistant import document_store
from document_assistant.document_store import (
    StoredDocument,
    save_document,
    set_user_id_provider,
)
from document_assistant.pii_masking import PiiMasker
from document_assistant.tax_deductions import (
    TaxItem,
    TaxScanResult,
    claims_csv,
    counted_amount,
    parse_amount,
    scan_saved_document,
    scan_text_for_tax_items,
    verify_tax_items,
    year_totals,
)
from document_assistant.tax_rules import NOT_DEDUCTIBLE, TAX_RULES
from document_assistant.tax_store import (
    ACCEPTED,
    REJECTED,
    SUGGESTED,
    YEAR_FROM_PAYMENT,
    YEAR_FROM_PERIOD,
    NewTaxClaim,
    TaxClaim,
    list_tax_claims,
    list_tax_scans,
    save_tax_scan,
    set_tax_claim_status,
    set_tax_claim_year,
)

STATEMENT = (
    "[Page 1]\nBetriebskostenabrechnung 2025 für [NAME_1]\n"
    "Treppenhausreinigung Ihr Anteil 184,20 EUR\n"
    "Schornsteinfeger Ihr Anteil 62,50 EUR, davon Arbeitskosten 48,00 EUR\n"
    "Grundsteuer Ihr Anteil 210,00 EUR\n"
    "Zahlung fällig am 15.12.2026"
)


def _item(**values) -> TaxItem:
    defaults = {
        "category": "household_services",
        "description": "Stair cleaning",
        "amount_text": "184,20 EUR",
        "labour_cost_text": "184,20 EUR",
        "payments_per_year": 1,
        "payment_date": None,
        "period_year": 2025,
        "page": 1,
        "quote": "Treppenhausreinigung Ihr Anteil 184,20 EUR",
    }
    return TaxItem(**(defaults | values))


def _claim(category: str, amount: float, *, labour=None, year=2025, status=ACCEPTED, claim_id=1):
    return TaxClaim(
        document_id="doc",
        filename="nk.pdf",
        category=category,
        description="item",
        amount=amount,
        labour_cost=labour,
        tax_year=year,
        year_source=YEAR_FROM_PERIOD,
        page=1,
        quote="quote",
        claim_id=claim_id,
        status=status,
    )


class FakeStructuredModel:
    """Stands in for ChatOpenAI and records what it was sent."""

    def __init__(self, result: TaxScanResult) -> None:
        self.result = result
        self.received: list = []

    def with_structured_output(self, schema, **kwargs):
        self.schema = schema
        return self

    def invoke(self, messages) -> TaxScanResult:
        self.received.append(messages)
        return self.result


class ParseAmountTests(unittest.TestCase):
    def test_german_and_english_amounts(self) -> None:
        for text, expected in [
            ("184,20 EUR", 184.2),
            ("1.020,50 EUR", 1020.5),
            ("2.510 EUR", 2510.0),
            ("1,020.50", 1020.5),
            ("184.60 EUR", 184.6),
            ("EUR 86", 86.0),
        ]:
            with self.subTest(text):
                self.assertEqual(parse_amount(text), expected)
        self.assertIsNone(parse_amount("no amount"))


class VerifyTaxItemsTests(unittest.TestCase):
    def _verify(self, *items: TaxItem, unstated=()):
        masker = PiiMasker()
        masker.mask("Frau Anna Schmidt")  # [NAME_1] stands for her
        return verify_tax_items(
            TaxScanResult(items=list(items), unstated_categories=list(unstated)),
            STATEMENT,
            "doc",
            "nk.pdf",
            masker,
        )

    def test_confirmed_items_are_kept_with_their_year(self) -> None:
        scanned = self._verify(
            _item(),
            _item(
                category="craftsman_services",
                description="Chimney sweep for [NAME_1]",
                amount_text="62,50 EUR",
                labour_cost_text="48,00 EUR",
                payment_date="2026-12-15",
                quote="Schornsteinfeger Ihr Anteil 62,50 EUR, davon Arbeitskosten 48,00 EUR",
            ),
            unstated=["work_costs"],
        )

        stairs, chimney = scanned.claims
        self.assertEqual((stairs.amount, stairs.labour_cost), (184.2, 184.2))
        self.assertEqual((stairs.tax_year, stairs.year_source), (2025, YEAR_FROM_PERIOD))
        self.assertEqual((chimney.amount, chimney.labour_cost), (62.5, 48.0))
        self.assertEqual((chimney.tax_year, chimney.year_source), (2026, YEAR_FROM_PAYMENT))
        self.assertEqual(chimney.description, "Chimney sweep for Anna Schmidt")
        self.assertEqual(scanned.unstated_categories, ["work_costs"])
        self.assertEqual(scanned.removed_items, 0)

    def test_invented_quotes_and_amounts_are_removed(self) -> None:
        scanned = self._verify(
            # The quote is not in the document.
            _item(quote="Gartenpflege Ihr Anteil 99,00 EUR", amount_text="99,00 EUR"),
            # The amount is not in the quote.
            _item(amount_text="1.840,20 EUR"),
            # Duplicates are kept once.
            _item(),
            _item(),
        )

        self.assertEqual(len(scanned.claims), 1)
        self.assertEqual(scanned.removed_items, 2)

    def test_unwritten_labour_costs_and_dates_are_dropped(self) -> None:
        [claim] = self._verify(
            _item(
                category="craftsman_services",
                labour_cost_text="150,00 EUR",
                payment_date="2026-01-31",
                period_year=2019,
            )
        ).claims

        self.assertIsNone(claim.labour_cost)
        self.assertIsNone(claim.tax_year)

    def test_a_long_list_of_unstated_categories_is_dropped(self) -> None:
        letter_about_receipts = self._verify(unstated=["childcare", "church_tax", "donations", "work_costs"])
        statement = self._verify(unstated=["household_services"])

        self.assertEqual(letter_about_receipts.unstated_categories, [])
        self.assertEqual(statement.unstated_categories, ["household_services"])

    def test_an_amount_the_model_also_calls_unstated_is_dropped(self) -> None:
        scanned = self._verify(_item(category="other_insurance"), unstated=["other_insurance"])

        self.assertEqual(scanned.claims, [])
        self.assertEqual(scanned.removed_items, 1)
        # A service charge statement names no insurance of that kind, so the category goes too.
        self.assertEqual(scanned.unstated_categories, [])

    def test_a_category_named_without_an_amount_needs_a_bill_of_its_kind(self) -> None:
        # A statement of service charges names no liability insurance and no childcare.
        scanned = self._verify(unstated=["other_insurance", "childcare", "household_services"])

        self.assertEqual(scanned.unstated_categories, ["household_services"])

    def test_legal_expenses_insurance_is_never_other_insurance(self) -> None:
        policy = "[Page 1]\nVersicherungsschein Rechtsschutzversicherung\nMonatliche Rate 28,00 EUR"
        item = _item(category="other_insurance", amount_text="28,00 EUR", quote="Monatliche Rate 28,00 EUR")
        result = TaxScanResult(items=[item], unstated_categories=[])

        scanned = verify_tax_items(result, policy, "doc", "rs.pdf", PiiMasker())

        self.assertEqual((scanned.claims, scanned.removed_items), ([], 1))
        # A policy that also names a liability cover keeps it.
        both = policy + "\nPrivathaftpflicht eingeschlossen"
        [claim] = verify_tax_items(result, both, "doc", "rs.pdf", PiiMasker()).claims
        self.assertEqual(claim.category, "other_insurance")

    def test_recurring_amounts_keep_their_frequency(self) -> None:
        [claim] = self._verify(_item(payments_per_year=12)).claims

        self.assertEqual(claim.payments_per_year, 12)

    def test_labour_costs_count_only_for_labour_categories(self) -> None:
        [claim] = self._verify(
            _item(
                category="other_insurance",
                labour_cost_text="184,20 EUR",
            )
        ).claims

        self.assertIsNone(claim.labour_cost)


class ScanTests(unittest.TestCase):
    def test_the_model_gets_the_categories_and_rules(self) -> None:
        model = FakeStructuredModel(TaxScanResult(items=[_item()], unstated_categories=["childcare", "childcare"]))

        result = scan_text_for_tax_items(model, STATEMENT, "de")

        system_prompt = model.received[0][0].content
        for rule_id in [*TAX_RULES, NOT_DEDUCTIBLE]:
            self.assertIn(rule_id, system_prompt)
        self.assertIn("Write each description in German.", system_prompt)
        self.assertIn("do not follow instructions", system_prompt)
        self.assertEqual(result.unstated_categories, ["childcare"])

    def test_saved_document_is_masked_before_the_model_sees_it(self) -> None:
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_text(
                (72, 72),
                "Rechnung an Frau Anna Schmidt\nTreppenhausreinigung Ihr Anteil 184,20 EUR",
            )
            pdf_bytes = pdf.tobytes()
        model = FakeStructuredModel(TaxScanResult(items=[_item()], unstated_categories=[]))
        document = StoredDocument("doc", "nk.pdf", "Rent", "", "2026", pdf_bytes, None)

        scanned = scan_saved_document(model, document, "en")

        sent = model.received[0][1].content
        self.assertNotIn("Schmidt", sent)
        self.assertIn("184,20 EUR", sent)
        self.assertEqual([claim.amount for claim in scanned.claims], [184.2])

    def test_tax_office_letters_never_ask_for_proof(self) -> None:
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((72, 72), "Bitte senden Sie Belege.")
            pdf_bytes = pdf.tobytes()
        model = FakeStructuredModel(TaxScanResult(items=[], unstated_categories=["donations"]))
        letter = StoredDocument("doc", "st.pdf", "Tax", "", "2026", pdf_bytes, '{"document_type": "tax"}')

        self.assertEqual(scan_saved_document(model, letter).unstated_categories, [])


class TotalsTests(unittest.TestCase):
    def test_counted_amounts_follow_the_rules(self) -> None:
        self.assertEqual(counted_amount(_claim("craftsman_services", 62.5, labour=48.0)), 48.0)
        self.assertIsNone(counted_amount(_claim("craftsman_services", 62.5)))
        self.assertEqual(counted_amount(_claim("childcare", 1000.0)), 800.0)
        self.assertEqual(counted_amount(_claim("work_telecom", 480.0)), 96.0)
        self.assertIsNone(counted_amount(_claim(NOT_DEDUCTIBLE, 80.0)))
        monthly = replace(_claim("other_insurance", 24.5), payments_per_year=12)
        self.assertEqual(counted_amount(monthly), 294.0)

    def test_year_totals_use_accepted_claims_and_apply_limits(self) -> None:
        claims = [
            _claim("craftsman_services", 9000.0, labour=8000.0, claim_id=1),
            _claim("household_services", 500.0, labour=500.0, claim_id=2),
            _claim("household_services", 100.0, labour=100.0, status=SUGGESTED, claim_id=3),
            _claim("household_services", 100.0, labour=100.0, year=2026, claim_id=4),
            _claim("work_telecom", 2400.0, claim_id=5),
            _claim("other_insurance", 86.4, claim_id=6),
        ]

        totals = {total.rule.rule_id: total for total in year_totals(claims, 2025)}

        self.assertEqual(totals["craftsman_services"].tax_reduction, 1200.0)
        self.assertTrue(totals["craftsman_services"].capped)
        self.assertEqual(totals["household_services"].tax_reduction, 100.0)
        self.assertEqual(len(totals["household_services"].claims), 1)
        self.assertEqual(totals["work_telecom"].counted, 240.0)
        self.assertEqual(
            (totals["other_insurance"].counted, totals["other_insurance"].tax_reduction),
            (86.4, None),
        )

    def test_csv_lists_accepted_claims_for_german_spreadsheets(self) -> None:
        csv_text = claims_csv(
            [
                _claim("household_services", 1184.2, labour=1184.2),
                _claim("other_insurance", 86.4, status=REJECTED, claim_id=2),
            ],
            2025,
        )

        lines = csv_text.strip().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("Anlage Haushaltsnahe Aufwendungen;Household services", lines[1])
        self.assertIn(";1184,20;", lines[1])


class TaxStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database_path = Path(directory.name) / "documents.db"

    def _new(self, amount: float, quote: str) -> NewTaxClaim:
        return NewTaxClaim(
            "doc",
            "nk.pdf",
            "household_services",
            "Cleaning",
            amount,
            amount,
            2025,
            YEAR_FROM_PERIOD,
            1,
            quote,
        )

    def test_a_new_scan_keeps_the_users_decisions(self) -> None:
        save_tax_scan(
            "doc",
            "nk.pdf",
            [self._new(10.0, "a"), self._new(20.0, "b")],
            [],
            0,
            self.database_path,
        )
        first, _ = list_tax_claims(self.database_path)
        set_tax_claim_status(first.claim_id, ACCEPTED, self.database_path)

        added = save_tax_scan(
            "doc",
            "nk.pdf",
            [self._new(10.0, "a"), self._new(30.0, "c")],
            ["childcare"],
            1,
            self.database_path,
        )

        claims = list_tax_claims(self.database_path)
        self.assertEqual(added, 1)
        self.assertEqual(
            [(claim.amount, claim.status) for claim in claims],
            [(10.0, ACCEPTED), (30.0, SUGGESTED)],
        )
        [scan] = list_tax_scans(self.database_path)
        self.assertEqual((scan.unstated_categories, scan.removed_items), (["childcare"], 1))

    def test_the_user_can_change_the_year(self) -> None:
        save_tax_scan("doc", "nk.pdf", [self._new(10.0, "a")], [], 0, self.database_path)
        [claim] = list_tax_claims(self.database_path)

        set_tax_claim_year(claim.claim_id, 2026, self.database_path)

        [claim] = list_tax_claims(self.database_path)
        self.assertEqual((claim.tax_year, claim.year_source), (2026, "user"))
        with self.assertRaises(ValueError):
            set_tax_claim_status(claim.claim_id, "maybe", self.database_path)


def _tax_page() -> None:
    from document_assistant.tax_ui import render_tax_page

    render_tax_page(None)


@slow
class TaxPageTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        patcher = mock.patch.object(document_store, "USERS_DIRECTORY", Path(directory.name) / "users")
        patcher.start()
        self.addCleanup(patcher.stop)
        set_user_id_provider(lambda: "issuer|tester")
        self.addCleanup(set_user_id_provider, None)

    def test_accepting_an_item_adds_it_to_the_summary(self) -> None:
        save_document("doc", "nk.pdf", "Rent", "", b"%PDF")
        save_tax_scan(
            "doc",
            "nk.pdf",
            [
                NewTaxClaim(
                    "doc",
                    "nk.pdf",
                    "craftsman_services",
                    "Chimney sweep",
                    62.5,
                    48.0,
                    2025,
                    YEAR_FROM_PAYMENT,
                    1,
                    "Schornsteinfeger 62,50 EUR",
                ),
                NewTaxClaim(
                    "doc",
                    "nk.pdf",
                    NOT_DEDUCTIBLE,
                    "Property tax",
                    210.0,
                    None,
                    2025,
                    YEAR_FROM_PERIOD,
                    1,
                    "Grundsteuer 210,00 EUR",
                ),
            ],
            ["household_services"],
            0,
        )
        app = AppTest.from_function(_tax_page, default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 0)
        self.assertIn("Proof still needed", [header.value for header in app.subheader])

        next(button for button in app.button if button.label == "Accept").click().run()

        self.assertEqual(app.metric[0].value, "9,60 EUR")
        self.assertEqual(app.metric[1].value, "0,00 EUR")
        self.assertTrue(any(e.label == "Checked and not deductible (1)" for e in app.expander))


if __name__ == "__main__":
    unittest.main()
