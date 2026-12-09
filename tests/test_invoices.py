"""Invoices: reading, checking, duplicates, links, payment status, corrections, staying apart."""

import io
import json
import unittest
import zipfile
from contextlib import closing
from dataclasses import replace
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
from document_assistant.business_documents import (
    CONFIRMED,
    CUSTOMER_INVOICE,
    INCOMING,
    OUTGOING,
    REMINDER_OR_CREDIT,
    SUPPLIER_INVOICE,
    delete_business_document,
    get_business_document,
    invoice_xml,
    list_business_documents,
)
from document_assistant.business_profile import YES, save_profile
from document_assistant.document_store import (
    SCHEMA_VERSION,
    WorkspaceAccessError,
    _connect,
    delete_document,
    get_document,
    user_database_path,
    workspace_database_path,
)
from document_assistant.einvoice import parse_einvoice
from document_assistant.invoice_checks import (
    DATE_IN_FUTURE,
    DUE_BEFORE_DATE,
    NO_SERVICE_DATE,
    OWN_ID_MISSING,
    PROFILE_NOT_SMALL,
    PROFILE_SMALL_BUT_TAX,
    PROFILE_SMALL_NO_NOTE,
    RATE_WRONG,
    REMINDER_AFTER_PAID,
    SMALL_WITH_TAX,
    SUM_WRONG,
    VAT_ID_TYPO,
    duplicates_of,
    einvoice_findings,
    field_findings,
    follow_ups,
    linked_contracts,
    open_amount,
    original_of,
    payment_evidence,
    possible_duplicates,
    totals,
    upcoming_due,
)
from document_assistant.invoice_reading import CALCULATED, sync_invoices
from document_assistant.invoices import (
    BAD_AMOUNT,
    BAD_DATE,
    BAD_PART,
    CREDIT_NOTE,
    DIRECTION,
    DISPUTED,
    INVOICE,
    KIND,
    NEEDS_CONFIRMATION,
    NO_STATUS_FOR_REMINDER,
    OPEN,
    PAID,
    PAID_AMOUNT,
    PARTLY_PAID,
    PAYMENT_STATUS,
    REMINDER,
    SMALL_BUSINESS,
    STANDARD_VAT,
    UNKNOWN_STATUS,
    Invoice,
    InvoiceError,
    clean_value,
    correct_invoice,
    get_invoice,
    invoice_history,
    list_invoices,
    money,
    parse_amount,
    set_payment_status,
)
from document_assistant.pdf_reader import extract_pdf_text
from document_assistant.schema_rollback import rollback_database, schema_version
from document_assistant.workspaces import create_business_workspace

TODAY = date(2026, 12, 1)


class _InvoiceTestCase(_InboxTestCase):
    """Anna's business workspace with invoices added as the inbox adds them."""

    def _five(self) -> dict[str, str]:
        return {name: self._add(name, data).document.document_id for name, data in invoices_of.FIVE}

    def _one(self, name: str, lines: list[str], **options) -> Invoice:
        added = self._add(name, samples.pdf(lines), **options)
        invoice = get_invoice(added.document.document_id)
        assert invoice is not None
        return invoice

    def _named(self, name: str) -> Invoice:
        return next(invoice for invoice in list_invoices() if invoice.filename == name)

    def _messages(self, invoice: Invoice, profile=samples.PROFILE) -> list[str]:
        return [finding.message for finding in field_findings(invoice, list_invoices(), profile, TODAY)]


class FiveInvoicesTests(_InvoiceTestCase):
    def test_five_invoices_are_read_with_their_kind_direction_and_values(self) -> None:
        self._five()

        invoices = {invoice.filename: invoice for invoice in list_invoices()}
        self.assertEqual(len(invoices), 5)
        self.assertEqual(
            {name: (invoice.kind, invoice.direction) for name, invoice in invoices.items()},
            {
                "lieferantenrechnung.pdf": (INVOICE, INCOMING),
                "lieferantenrechnung-kopie.pdf": (INVOICE, INCOMING),
                "gutschrift.pdf": (CREDIT_NOTE, INCOMING),
                "xrechnung-2026-032.xml": (INVOICE, OUTGOING),
                "kundenrechnung.pdf": (INVOICE, OUTGOING),
            },
        )
        self.assertEqual(
            invoices["lieferantenrechnung.pdf"].values,
            {
                "number": "RT-2026-0815",
                "supplier": "Radteile Muster GmbH",
                "customer": "Beispiel Fahrradwerkstatt",
                "invoice_date": "2026-11-03",
                "service_date": "2026-11-02",
                "due_date": "2026-11-17",
                "net": "400.00",
                "vat_rate": "19",
                "vat_amount": "76.00",
                "gross": "476.00",
                "currency": "EUR",
                "payment_reference": "RT-2026-0815 K-4471",
                "order_reference": "B-7781",
                "vat_id": "DE136695976",
            },
        )
        outgoing = invoices["kundenrechnung.pdf"]
        self.assertEqual(outgoing.value("service_date"), "2026-11-01/2026-11-10")
        self.assertEqual(outgoing.value("contract_reference"), "RV-2026-07")
        # "Zahlbar innerhalb von 14 Tagen": calculated from the invoice date, and marked so.
        self.assertEqual(outgoing.value("due_date"), "2026-11-26")
        self.assertEqual(outgoing.sources["due_date"].label, CALCULATED)
        self.assertIn("14 Tagen", outgoing.sources["due_date"].quote)
        credit = invoices["gutschrift.pdf"]
        self.assertEqual((credit.value("number"), credit.value("related_number")), ("GS-2026-0042", "RT-2026-0815"))
        self.assertEqual(credit.amount("gross"), Decimal("47.60"))
        self.assertTrue(all(invoice.vat_treatment == STANDARD_VAT for invoice in invoices.values()))
        self.assertTrue(all(invoice.payment_status == UNKNOWN_STATUS for invoice in invoices.values()))

    def test_an_xrechnung_gives_every_value_from_its_elements(self) -> None:
        self._five()

        invoice = self._named("xrechnung-2026-032.xml")
        self.assertEqual(
            invoice.values,
            {
                "number": "2026-032",
                "supplier": "Beispiel Fahrradwerkstatt",
                "customer": "Stadt Beispielstadt",
                "invoice_date": "2026-11-20",
                "service_date": "2026-11-18",
                "due_date": "2026-12-04",
                "net": "300.00",
                "vat_rate": "19",
                "vat_amount": "57.00",
                "gross": "357.00",
                "amount_due": "357.00",
                "currency": "EUR",
                "payment_reference": "2026-032",
                "order_reference": "BEST-2026-118",
                "contract_reference": "RV-2026-07",
                "buyer_reference": "04011000-12345-06",
                "vat_id": "DE123456788",
            },
        )
        self.assertEqual(invoice.invoice_format, "XRechnung (UBL)")
        self.assertEqual(einvoice_findings(parse_einvoice(invoices_of.XRECHNUNG)), [])
        self.assertEqual(self._messages(invoice), [])

    def test_every_value_points_to_a_line_of_the_saved_document(self) -> None:
        self._five()

        for invoice in list_invoices():
            saved = get_document(invoice.document_id)
            text = " ".join(extract_pdf_text(saved.pdf_bytes).split())
            self.assertEqual(set(invoice.sources), set(invoice.values), invoice.filename)
            for name, source in invoice.sources.items():
                with self.subTest(file=invoice.filename, field=name):
                    self.assertEqual(source.page, 1)
                    self.assertIn(" ".join(source.quote.split()), text)

    def test_the_original_files_are_kept_unchanged(self) -> None:
        ids = self._five()

        for name, data in invoices_of.FIVE:
            if name.endswith(".pdf"):
                self.assertEqual(get_document(ids[name]).pdf_bytes, data)
        self.assertEqual(invoice_xml(ids["xrechnung-2026-032.xml"]), invoices_of.XRECHNUNG)

    def test_a_second_file_of_the_same_invoice_is_a_possible_duplicate(self) -> None:
        self._five()
        invoices = list_invoices()

        groups = possible_duplicates(invoices)

        [group] = groups
        self.assertEqual(
            {invoice.filename for invoice in group}, {"lieferantenrechnung.pdf", "lieferantenrechnung-kopie.pdf"}
        )
        copy = self._named("lieferantenrechnung-kopie.pdf")
        self.assertEqual([other.filename for other in duplicates_of(copy, invoices)], ["lieferantenrechnung.pdf"])
        self.assertEqual(duplicates_of(self._named("kundenrechnung.pdf"), invoices), [])
        # Neither is hidden or removed: a person decides which to keep.
        self.assertEqual(totals(invoices, INCOMING).count, 3)

    def test_a_file_whose_supplier_was_not_read_goes_with_the_one_supplier_of_its_number(self) -> None:
        self._five()
        copy = self._named("lieferantenrechnung-kopie.pdf")
        # As a PDF view of an XRechnung, where the supplier is not found on the page.
        correct_invoice(copy.document_id, {"supplier": ""})

        [group] = possible_duplicates(list_invoices())

        self.assertEqual(
            {invoice.filename for invoice in group}, {"lieferantenrechnung.pdf", "lieferantenrechnung-kopie.pdf"}
        )
        # Another total: not the same invoice.
        correct_invoice(copy.document_id, {"gross": "480,00"})
        self.assertEqual(possible_duplicates(list_invoices()), [])
        correct_invoice(copy.document_id, {"gross": "476,00"})
        # A second supplier with the same number: which one it is from is not known.
        other = samples.letter("Andere Teile AG", "Hafenweg 1 · 20095 Hamburg", samples.US, invoices_of.SUPPLIER_BODY)
        self._add("andere.pdf", samples.pdf(other))
        self.assertEqual(possible_duplicates(list_invoices()), [])

    def test_a_credit_note_is_linked_to_its_invoice_and_counts_against_it(self) -> None:
        ids = self._five()
        invoices = list_invoices()
        credit = self._named("gutschrift.pdf")

        original = original_of(credit, invoices)

        self.assertEqual(original.value("number"), "RT-2026-0815")
        # Both files of that invoice are named by it.
        for name in ("lieferantenrechnung.pdf", "lieferantenrechnung-kopie.pdf"):
            named = follow_ups(self._named(name), invoices)
            self.assertEqual([other.filename for other in named], ["gutschrift.pdf"])
        self.assertEqual(follow_ups(self._named("kundenrechnung.pdf"), invoices), [])
        set_payment_status(ids["lieferantenrechnung.pdf"], OPEN)
        set_payment_status(ids["gutschrift.pdf"], OPEN)
        self.assertEqual(open_amount(self._named("gutschrift.pdf")), Decimal("-47.60"))
        self.assertEqual(totals(list_invoices(), INCOMING).open, {"EUR": Decimal("428.40")})

    def test_totals_are_exact_and_say_what_is_not_known(self) -> None:
        ids = self._five()

        before = totals(list_invoices(), OUTGOING)
        self.assertEqual((before.count, before.open, before.unknown_count), (2, {}, 2))
        self.assertEqual(before.unknown, {"EUR": Decimal("999.60")})

        set_payment_status(ids["kundenrechnung.pdf"], OPEN)
        set_payment_status(ids["xrechnung-2026-032.xml"], PARTLY_PAID, confirmed_by_user=True, paid_amount="100,10")
        after = totals(list_invoices(), OUTGOING)
        self.assertEqual(after.open, {"EUR": Decimal("899.50")})
        self.assertEqual(after.unknown_count, 0)
        set_payment_status(ids["kundenrechnung.pdf"], PAID, confirmed_by_user=True)
        self.assertEqual(totals(list_invoices(), OUTGOING).open, {"EUR": Decimal("256.90")})
        set_payment_status(ids["xrechnung-2026-032.xml"], DISPUTED)
        self.assertEqual(totals(list_invoices(), OUTGOING).open, {"EUR": Decimal("357.00")})

    def test_due_dates_come_most_urgent_first_and_leave_out_what_is_paid(self) -> None:
        ids = self._five()
        set_payment_status(ids["lieferantenrechnung-kopie.pdf"], PAID, confirmed_by_user=True)

        due = [(invoice.filename, days) for invoice, days in upcoming_due(list_invoices(), TODAY)]

        self.assertEqual(
            due,
            [("lieferantenrechnung.pdf", -14), ("kundenrechnung.pdf", -5), ("xrechnung-2026-032.xml", 3)],
        )

    def test_an_invoice_names_the_contract_it_belongs_to(self) -> None:
        self._five()
        self._add("rahmenvertrag.pdf", samples.pdf(samples.CONTRACT_LINES))

        contracts = linked_contracts(self._named("kundenrechnung.pdf"), list_business_documents())

        self.assertEqual([contract.filename for contract in contracts], ["rahmenvertrag.pdf"])
        self.assertEqual(linked_contracts(self._named("gutschrift.pdf"), list_business_documents()), [])


class ReadingAndCheckingTests(_InvoiceTestCase):
    def test_a_reminder_is_linked_to_the_invoice_it_names(self) -> None:
        self._five()
        reminder = self._one("mahnung.pdf", invoices_of.REMINDER_LINES)

        self.assertEqual(reminder.kind, REMINDER)
        self.assertEqual(reminder.value("related_number"), "RT-2026-0815")
        self.assertEqual((reminder.value("amount_due"), reminder.value("due_date")), ("476.00", "2026-11-30"))
        original = original_of(reminder, list_invoices())
        self.assertEqual(original.value("number"), "RT-2026-0815")
        self.assertIn("mahnung.pdf", [other.filename for other in follow_ups(original, list_invoices())])
        self.assertEqual(self._messages(reminder), [])
        # A reminder repeats an invoice: it is no duplicate and adds nothing to the totals.
        self.assertEqual(len(possible_duplicates(list_invoices())), 1)
        self.assertEqual(totals(list_invoices(), INCOMING).count, 3)
        self.assertIsNone(open_amount(reminder))

    def test_a_reminder_for_an_invoice_that_is_not_here_says_so(self) -> None:
        reminder = self._one("mahnung.pdf", samples.REMINDER_LINES)

        [finding] = field_findings(reminder, list_invoices(), samples.PROFILE, TODAY)

        self.assertEqual(finding.text(), "The invoice it names (RT-2026-0711) is not in this workspace.")

    def test_a_reminder_for_an_invoice_marked_paid_is_pointed_out(self) -> None:
        ids = self._five()
        self._one("mahnung.pdf", invoices_of.REMINDER_LINES)
        set_payment_status(ids["lieferantenrechnung.pdf"], PAID, confirmed_by_user=True)

        self.assertIn(REMINDER_AFTER_PAID, self._messages(self._named("lieferantenrechnung.pdf")))
        # The status stays what the person set.
        self.assertEqual(self._named("lieferantenrechnung.pdf").payment_status, PAID)

    def test_sums_rates_and_dates_that_do_not_fit_are_found(self) -> None:
        invoice = self._one("falsch.pdf", invoices_of.WRONG_SUMS_LINES)

        findings = field_findings(invoice, list_invoices(), samples.PROFILE, TODAY)

        self.assertEqual(
            [finding.message for finding in findings],
            [NO_SERVICE_DATE, SUM_WRONG, RATE_WRONG, DUE_BEFORE_DATE, VAT_ID_TYPO],
        )
        self.assertEqual(
            findings[1].text(),
            "Net amount and tax do not add up to the total: 100,00 EUR + 21,00 EUR is 121,00 EUR, "
            "but the total is 125,00 EUR.",
        )
        self.assertIn("19 % of 100,00 EUR is 19,00 EUR", findings[2].text())
        self.assertIn(DATE_IN_FUTURE, [f.message for f in field_findings(invoice, [], None, date(2026, 1, 1))])

    def test_a_small_business_invoice_is_not_checked_like_one_with_vat(self) -> None:
        small_profile = replace(samples.PROFILE, small_business=YES, vat_id="")
        invoice = self._one("klein.pdf", invoices_of.SMALL_BUSINESS_LINES, profile=small_profile)

        self.assertEqual(invoice.vat_treatment, SMALL_BUSINESS)
        self.assertEqual(invoice.value("gross"), "180.00")
        self.assertEqual((invoice.value("vat_amount"), invoice.value("net")), ("", ""))
        self.assertIn("§ 19 Abs. 1 UStG", extract_pdf_text(get_document(invoice.document_id).pdf_bytes))
        # No tax and no net amount is right for it: nothing is missing or suspicious.
        self.assertEqual(self._messages(invoice, small_profile), [])
        # The same invoice from a business whose profile says it charges VAT.
        self.assertEqual(self._messages(invoice, samples.PROFILE), [PROFILE_NOT_SMALL])

    def test_an_invoice_with_vat_from_a_small_business_is_pointed_out(self) -> None:
        small_profile = replace(samples.PROFILE, small_business=YES)
        invoice = self._one("kundenrechnung.pdf", invoices_of.CUSTOMER_LINES)

        self.assertEqual(self._messages(invoice), [])
        [finding] = field_findings(invoice, list_invoices(), small_profile, TODAY)
        self.assertEqual(finding.message, PROFILE_SMALL_BUT_TAX)
        self.assertIn("102,60 EUR", finding.text())

    def test_a_small_business_reference_with_tax_or_a_missing_one_is_pointed_out(self) -> None:
        small_profile = replace(samples.PROFILE, small_business=YES)
        with_tax = [*invoices_of.SMALL_BUSINESS_LINES, "Umsatzsteuer 19 %: 34,20 EUR"]
        both = self._one("beides.pdf", with_tax, profile=small_profile)
        self.assertIn(SMALL_WITH_TAX, self._messages(both, small_profile))

        without_note = [line for line in invoices_of.SMALL_BUSINESS_LINES if "§ 19" not in line]
        silent = self._one("ohne-hinweis.pdf", without_note, profile=small_profile)
        self.assertEqual(self._messages(silent, small_profile), [PROFILE_SMALL_NO_NOTE])

    def test_an_outgoing_invoice_without_the_business_tax_number_is_pointed_out(self) -> None:
        lines = [line for line in invoices_of.CUSTOMER_LINES if not line.startswith("Steuernummer")]

        invoice = self._one("ohne-steuernummer.pdf", lines)

        self.assertEqual(self._messages(invoice), [OWN_ID_MISSING])

    def test_a_structured_invoice_is_checked_against_rules_of_the_standard(self) -> None:
        broken = einvoice_findings(parse_einvoice(invoices_of.XRECHNUNG_BROKEN))

        self.assertEqual(
            [finding.params["rule"] for finding in broken],
            ["BR-16", "BR-DE-1", "BR-DE-15", "BR-CO-17", "BR-CO-25"],
        )
        self.assertEqual(broken[0].text(), "BR-16: Invoice line (BG-25) is missing.")
        self.assertIn("the tax on 300,00 EUR is 57,00 EUR, but the invoice says 60,00 EUR", broken[3].text())
        # Totals that do not add up, and a breakdown that is not the total.
        wrong_total = invoices_of.XRECHNUNG.replace(
            b'<cbc:TaxInclusiveAmount currencyID="EUR">357.00', b'<cbc:TaxInclusiveAmount currencyID="EUR">358.00'
        )
        self.assertEqual([f.params["rule"] for f in einvoice_findings(parse_einvoice(wrong_total))], ["BR-CO-15"])
        wrong_breakdown = invoices_of.XRECHNUNG.replace(
            b'<cac:TaxTotal><cbc:TaxAmount currencyID="EUR">57.00',
            b'<cac:TaxTotal><cbc:TaxAmount currencyID="EUR">58.00',
        )
        rules = [f.params["rule"] for f in einvoice_findings(parse_einvoice(wrong_breakdown))]
        self.assertEqual(rules, ["BR-CO-15", "BR-CO-14"])

    def test_a_small_business_xrechnung_is_told_apart_by_its_tax_category(self) -> None:
        small_profile = replace(samples.PROFILE, small_business=YES)
        added = self._add("klein.xml", invoices_of.XRECHNUNG_SMALL_BUSINESS, profile=small_profile)

        invoice = get_invoice(added.document.document_id)

        self.assertEqual(invoice.vat_treatment, SMALL_BUSINESS)
        self.assertEqual((invoice.value("vat_amount"), invoice.value("gross")), ("0.00", "300.00"))
        self.assertEqual(einvoice_findings(parse_einvoice(invoices_of.XRECHNUNG_SMALL_BUSINESS)), [])
        self.assertEqual(self._messages(invoice, small_profile), [])

    def test_a_zugferd_pdf_is_read_from_the_xml_inside_it(self) -> None:
        added = self._add("zugferd.pdf", samples.zugferd_pdf())

        invoice = get_invoice(added.document.document_id)

        self.assertEqual((invoice.kind, invoice.direction), (INVOICE, INCOMING))
        self.assertEqual((invoice.value("number"), invoice.value("gross")), ("RT-2026-0902", "238.00"))
        self.assertEqual(invoice.invoice_format, "ZUGFeRD / Factur-X (CII)")
        self.assertTrue(invoice.has_invoice_xml)

    def test_other_business_documents_are_no_invoices(self) -> None:
        self._add("kontoauszug.pdf", samples.pdf(invoices_of.BANK_LINES))
        self._add("rahmenvertrag.pdf", samples.pdf(samples.CONTRACT_LINES))

        self.assertEqual(list_invoices(), [])
        self.assertEqual(sync_invoices(), 0)

    def test_amounts_and_dates_are_parsed_exactly_or_not_at_all(self) -> None:
        self.assertEqual(parse_amount("1.234,56 EUR"), Decimal("1234.56"))
        self.assertEqual(parse_amount("-476,00"), Decimal("-476.00"))
        self.assertEqual(parse_amount("12.5"), Decimal("12.50"))
        for text in ("1.234", "zwölf", "", "12,345"):
            self.assertIsNone(parse_amount(text), text)
        self.assertEqual(money(Decimal("1234567.5")), "1.234.567,50 EUR")
        self.assertEqual(money(Decimal("-47.6"), "CHF"), "-47,60 CHF")
        self.assertEqual(clean_value("due_date", "17.11.2026"), "2026-11-17")
        self.assertEqual(clean_value("service_date", "10.11.2026 - 01.11.2026"), "2026-11-01/2026-11-10")
        self.assertEqual(clean_value("vat_rate", "7,0 %"), "7")
        self.assertEqual(clean_value("currency", "chf"), "CHF")
        for name, text in (("due_date", "31.02.2026"), ("gross", "viel"), ("vat_rate", "120"), ("currency", "Euro")):
            with self.assertRaises(InvoiceError, msg=text):
                clean_value(name, text)


class PaymentStatusTests(_InvoiceTestCase):
    def test_an_invoice_is_never_marked_paid_without_the_persons_confirmation(self) -> None:
        ids = self._five()
        identifier = ids["lieferantenrechnung.pdf"]

        for status in (PAID, PARTLY_PAID):
            with self.assertRaises(InvoiceError) as refused:
                set_payment_status(identifier, status, paid_amount="100,00")
            self.assertEqual(refused.exception.problems, {PAYMENT_STATUS: NEEDS_CONFIRMATION})
        self.assertEqual(get_invoice(identifier).payment_status, UNKNOWN_STATUS)
        self.assertEqual(invoice_history(identifier), [])

        set_payment_status(identifier, PAID, confirmed_by_user=True, note="Kontoauszug 11/2026")

        self.assertEqual(get_invoice(identifier).payment_status, PAID)
        [change] = invoice_history(identifier)
        self.assertEqual(
            (change.field, change.old_value, change.new_value, change.note),
            (PAYMENT_STATUS, UNKNOWN_STATUS, PAID, "Kontoauszug 11/2026"),
        )
        self.assertEqual(open_amount(get_invoice(identifier)), Decimal(0))

    def test_a_bank_record_is_shown_as_possible_evidence_and_changes_nothing(self) -> None:
        ids = self._five()
        bank = self._add("kontoauszug.pdf", samples.pdf(invoices_of.BANK_LINES)).document
        text = extract_pdf_text(get_document(bank.document_id).pdf_bytes)
        invoice = get_invoice(ids["lieferantenrechnung.pdf"])

        [evidence] = payment_evidence(invoice, [(bank.document_id, bank.filename, text)])

        # The line with the party and the amount, not the larger amount that ends the same.
        self.assertIn("Radteile Muster GmbH -476,00", evidence.quote)
        self.assertEqual((evidence.filename, evidence.page), ("kontoauszug.pdf", 1))
        self.assertEqual(payment_evidence(get_invoice(ids["kundenrechnung.pdf"]), [("x", "y", text)]), [])
        self.assertTrue(all(invoice.payment_status == UNKNOWN_STATUS for invoice in list_invoices()))

    def test_a_part_paid_must_be_an_amount_below_the_total(self) -> None:
        identifier = self._five()["kundenrechnung.pdf"]

        for part, problem in (("", BAD_AMOUNT), ("0", BAD_PART), ("642,60", BAD_PART), ("700", BAD_PART)):
            with self.assertRaises(InvoiceError) as refused:
                set_payment_status(identifier, PARTLY_PAID, confirmed_by_user=True, paid_amount=part)
            self.assertEqual(refused.exception.problems, {PAID_AMOUNT: problem})

        set_payment_status(identifier, PARTLY_PAID, confirmed_by_user=True, paid_amount="200,00")

        invoice = get_invoice(identifier)
        self.assertEqual((invoice.payment_status, invoice.paid_amount), (PARTLY_PAID, "200.00"))
        self.assertEqual(open_amount(invoice), Decimal("442.60"))
        self.assertEqual([change.field for change in invoice_history(identifier)], [PAID_AMOUNT, PAYMENT_STATUS])
        # Open again: the part paid is taken back, and that is in the history too.
        set_payment_status(identifier, OPEN)
        self.assertEqual(get_invoice(identifier).paid_amount, "")
        self.assertEqual(len(invoice_history(identifier)), 4)

    def test_a_reminder_has_no_payment_status_of_its_own(self) -> None:
        reminder = self._one("mahnung.pdf", samples.REMINDER_LINES)

        with self.assertRaises(InvoiceError) as refused:
            set_payment_status(reminder.document_id, OPEN)

        self.assertEqual(refused.exception.problems, {PAYMENT_STATUS: NO_STATUS_FOR_REMINDER})


class CorrectionTests(_InvoiceTestCase):
    def test_a_correction_replaces_the_value_and_is_kept_in_the_history(self) -> None:
        identifier = self._five()["lieferantenrechnung.pdf"]

        changed = correct_invoice(
            identifier, {"gross": "480,00", "due_date": "20.11.2026", "number": "RT-2026-0815"}, "Skonto vereinbart"
        )

        self.assertEqual(changed, ["gross", "due_date"])
        invoice = get_invoice(identifier)
        self.assertEqual((invoice.value("gross"), invoice.value("due_date")), ("480.00", "2026-11-20"))
        self.assertEqual(invoice.corrected, ("gross", "due_date"))
        # A corrected value is the person's, not the document's: it has no source line.
        self.assertNotIn("gross", invoice.sources)
        self.assertIn("number", invoice.sources)
        history = {change.field: change for change in invoice_history(identifier)}
        self.assertEqual((history["gross"].old_value, history["gross"].new_value), ("476.00", "480.00"))
        self.assertEqual(history["due_date"].old_value, "2026-11-17")
        self.assertEqual(history["gross"].note, "Skonto vereinbart")
        # The checks run on the corrected values.
        self.assertEqual(self._messages(invoice), [SUM_WRONG])
        # The document itself is as it was uploaded.
        self.assertEqual(get_document(identifier).pdf_bytes, dict(invoices_of.FIVE)["lieferantenrechnung.pdf"])

    def test_entries_that_are_not_well_formed_are_refused_and_nothing_is_saved(self) -> None:
        identifier = self._five()["lieferantenrechnung.pdf"]

        with self.assertRaises(InvoiceError) as refused:
            correct_invoice(identifier, {"gross": "480,00", "due_date": "bald", "net": "x"})

        self.assertEqual(refused.exception.problems, {"due_date": BAD_DATE, "net": BAD_AMOUNT})
        self.assertEqual(get_invoice(identifier).value("gross"), "476.00")
        self.assertEqual(invoice_history(identifier), [])
        self.assertEqual(correct_invoice(identifier, {"gross": "476,00"}), [])

    def test_a_missing_value_can_be_entered_and_a_wrong_one_removed(self) -> None:
        reminder = self._one("mahnung.pdf", samples.REMINDER_LINES)

        correct_invoice(reminder.document_id, {"related_number": "", "payment_reference": "K-4471"})

        invoice = get_invoice(reminder.document_id)
        self.assertEqual((invoice.value("related_number"), invoice.value("payment_reference")), ("", "K-4471"))
        history = invoice_history(invoice.document_id)
        changes = {change.field: (change.old_value, change.new_value) for change in history}
        self.assertEqual(changes, {"related_number": ("RT-2026-0711", ""), "payment_reference": ("", "K-4471")})

    def test_correcting_kind_or_direction_also_corrects_the_business_document(self) -> None:
        identifier = self._five()["lieferantenrechnung.pdf"]

        correct_invoice(identifier, {DIRECTION: OUTGOING})
        document = get_business_document(identifier)
        self.assertEqual((document.category, document.direction), (CUSTOMER_INVOICE, OUTGOING))
        self.assertEqual(document.review_status, CONFIRMED)
        self.assertEqual(get_invoice(identifier).direction, OUTGOING)

        correct_invoice(identifier, {KIND: CREDIT_NOTE, DIRECTION: INCOMING})
        self.assertEqual(get_business_document(identifier).category, REMINDER_OR_CREDIT)
        self.assertEqual(get_invoice(identifier).kind, CREDIT_NOTE)
        correct_invoice(identifier, {KIND: INVOICE})
        self.assertEqual(get_business_document(identifier).category, SUPPLIER_INVOICE)
        self.assertEqual(len(invoice_history(identifier)), 4)
        with self.assertRaises(InvoiceError):
            correct_invoice(identifier, {KIND: "something"})


class StorageTests(_InvoiceTestCase):
    def test_invoices_stay_in_the_workspace_they_were_added_to(self) -> None:
        self._five()
        business_file = workspace_database_path(ANNA, self.business.workspace_id)
        self.assertEqual(len(list_invoices(business_file)), 5)

        self.workspace_id = None
        self.assertEqual(list_invoices(), [])
        self.assertEqual(sync_invoices(), 0)
        self.workspace_id = create_business_workspace(ANNA, "Zweites Geschäft").workspace_id
        self.assertEqual(list_invoices(), [])
        self.user, self.workspace_id = BEN, None
        self.assertEqual(list_invoices(), [])
        self.workspace_id = self.business.workspace_id
        with self.assertRaises(WorkspaceAccessError):
            list_invoices()

    def test_an_invoice_goes_with_its_document_and_takes_its_history_along(self) -> None:
        ids = self._five()
        set_payment_status(ids["gutschrift.pdf"], OPEN)
        set_payment_status(ids["kundenrechnung.pdf"], OPEN)

        delete_business_document(ids["gutschrift.pdf"])
        # Deleted on the Documents page instead: found gone when the invoices are next listed.
        delete_document(ids["kundenrechnung.pdf"])

        self.assertEqual(len(list_invoices()), 3)
        for name in ("gutschrift.pdf", "kundenrechnung.pdf"):
            self.assertIsNone(get_invoice(ids[name]))
            self.assertEqual(invoice_history(ids[name]), [])

    def test_documents_that_became_invoices_later_are_read_from_what_is_saved(self) -> None:
        ids = self._five()
        business_file = workspace_database_path(ANNA, self.business.workspace_id)
        # As if these were added before invoices existed.
        with closing(_connect(business_file)) as connection, connection:
            connection.execute("DELETE FROM invoices")
        self.assertEqual(list_invoices(), [])

        self.assertEqual(sync_invoices(), 5)

        self.assertEqual(get_invoice(ids["lieferantenrechnung.pdf"]).value("gross"), "476.00")
        self.assertEqual(get_invoice(ids["xrechnung-2026-032.xml"]).value("order_reference"), "BEST-2026-118")
        self.assertEqual(sync_invoices(), 0)

    def test_the_download_holds_the_invoices_and_their_history(self) -> None:
        ids = self._five()
        set_payment_status(ids["kundenrechnung.pdf"], PAID, confirmed_by_user=True)

        archive = zipfile.ZipFile(io.BytesIO(export_account()))

        folder = "business-Beispiel Fahrradwerkstatt/database"
        rows = json.loads(archive.read(f"{folder}/invoices.json"))
        self.assertEqual(len(rows), 5)
        self.assertEqual({row["payment_status"] for row in rows}, {UNKNOWN_STATUS, PAID})
        [change] = json.loads(archive.read(f"{folder}/invoice_changes.json"))
        self.assertEqual((change["field"], change["new_value"]), (PAYMENT_STATUS, PAID))
        self.assertEqual(json.loads(archive.read("database/invoices.json")), [])

    def test_going_back_refuses_a_database_with_invoices(self) -> None:
        self._five()
        business = workspace_database_path(ANNA, self.business.workspace_id)

        with self.assertRaises(database.Error):
            rollback_database(business, 4)

        self.assertEqual(schema_version(business), SCHEMA_VERSION)
        self.assertEqual(len(list_invoices()), 5)
        self.workspace_id = None
        self.assertEqual(list_invoices(), [])
        self.assertEqual(rollback_database(user_database_path(ANNA), 4), SCHEMA_VERSION)
        self.assertEqual(schema_version(user_database_path(ANNA)), 4)
        # The newer app brings it up to date again.
        self.assertEqual(list_invoices(), [])
        self.assertEqual(schema_version(user_database_path(ANNA)), SCHEMA_VERSION)


def _invoices_app() -> None:
    from datetime import date

    from document_assistant.invoices_ui import render_invoices_page

    render_invoices_page(date(2026, 12, 1))


def _dashboard_app(user_id: str, workspace_id: str) -> None:
    from document_assistant.business_dashboard_ui import render_business_dashboard
    from document_assistant.workspaces import BUSINESS, Workspace

    render_business_dashboard(Workspace(workspace_id, BUSINESS, "Beispiel Fahrradwerkstatt"), user_id)


@slow
class InvoicePageTests(_InvoiceTestCase):
    def setUp(self) -> None:
        super().setUp()
        save_profile(samples.PROFILE)
        self.ids = self._five()
        self._add("kontoauszug.pdf", samples.pdf(invoices_of.BANK_LINES))
        self._add("mahnung.pdf", samples.pdf(invoices_of.REMINDER_LINES))

    def _page(self) -> AppTest:
        app = AppTest.from_function(_invoices_app, default_timeout=60).run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def _run(self, app: AppTest) -> AppTest:
        app.run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def _opened(self, name: str) -> AppTest:
        app = self._page()
        app.button(key=f"invoice_open_list_{self.ids[name]}").click()
        return self._run(app)

    def _text(self, app: AppTest) -> str:
        return " | ".join(element.value for element in app.markdown)

    def test_the_page_shows_counts_open_amounts_due_dates_and_duplicates(self) -> None:
        set_payment_status(self.ids["lieferantenrechnung.pdf"], OPEN)
        set_payment_status(self.ids["kundenrechnung.pdf"], OPEN)

        app = self._page()

        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(
            metrics,
            {
                # The supplier invoice saved twice is counted once, as in the cash table.
                "Incoming invoices": "2",
                "Open, to pay": "476,00 EUR",
                "Outgoing invoices": "2",
                "Open, to receive": "642,60 EUR",
                # "Cash in and out" counts every invoice as not settled, whatever its status:
                # the supplier invoice once, though it is saved twice, and the supplier's credit note as cash in.
                "Cash to come in": "1.047,20 EUR",
                "Cash to go out": "476,00 EUR",
                "Difference": "571,20 EUR",
            },
        )
        captions = [caption.value for caption in app.caption]
        self.assertTrue(any("2 invoice(s) have no payment status yet" in caption for caption in captions), captions)
        # The supplier invoice saved twice is counted once; a note names the file left out.
        [left_out] = [caption for caption in captions if "is left out: it looks like a copy of" in caption]
        self.assertIn("lieferantenrechnung.pdf", left_out)
        self.assertIn("lieferantenrechnung-kopie.pdf", left_out)
        text = self._text(app)
        self.assertIn("**17.11.2026** (14 day(s) overdue) · Invoice RT-2026-0815 · Incoming · 476,00 EUR", text)
        # Listed once, not once for each file.
        self.assertEqual(text.count("Invoice RT-2026-0815 · Incoming"), 1)
        self.assertIn("**04.12.2026** (due in 3 days) · Invoice 2026-032 · Outgoing", text)
        [duplicates] = app.warning
        self.assertIn("lieferantenrechnung.pdf", duplicates.value)
        self.assertIn("lieferantenrechnung-kopie.pdf", duplicates.value)
        self.assertIn("(RT-2026-0815)", duplicates.value)
        self.assertIn("6 of 6 document(s)", captions)
        self.assertIn("**Payment reminder mahnung.pdf** · Incoming", text)

    def test_filters_narrow_the_list(self) -> None:
        app = self._page()

        app.selectbox(key="invoice_direction").select(OUTGOING)
        self.assertIn("2 of 6 document(s)", [caption.value for caption in self._run(app).caption])
        app.selectbox(key="invoice_direction").select("all")
        app.selectbox(key="invoice_kind").select(CREDIT_NOTE)
        app = self._run(app)
        self.assertIn("1 of 6 document(s)", [caption.value for caption in app.caption])
        app.selectbox(key="invoice_kind").select("all")
        app.selectbox(key="invoice_status").select(PAID)
        self.assertIn("0 of 6 document(s)", [caption.value for caption in self._run(app).caption])

    def test_an_invoice_opens_with_its_values_sources_links_and_evidence(self) -> None:
        app = self._opened("lieferantenrechnung.pdf")

        self.assertEqual(app.header[0].value, "Invoice RT-2026-0815")
        text = self._text(app)
        self.assertIn("Total amount: **476,00 EUR**", text)
        self.assertIn("VAT rate: **19 %**", text)
        self.assertIn("Due date: **17.11.2026**", text)
        self.assertIn("Names this invoice: Credit note GS-2026-0042 (gutschrift.pdf)", text)
        self.assertIn("Names this invoice: Payment reminder mahnung.pdf (mahnung.pdf)", text)
        self.assertIn("Possible duplicate: Invoice RT-2026-0815 (lieferantenrechnung-kopie.pdf)", text)
        self.assertIn("Lines of your bank records that may show the payment:", text)
        sources = [button for button in app.button if button.label == "Source: page 1"]
        # One for each of the 14 values, and one for the line of the bank record.
        self.assertEqual(len(sources), 15)
        self.assertEqual(len(app.success), 1)
        self.assertIn("Radteile Muster GmbH -476,00", " | ".join(caption.value for caption in app.caption))

        app.button(key=f"invoice_link_1_{self.ids['gutschrift.pdf']}").click()
        self.assertEqual(self._run(app).header[0].value, "Credit note GS-2026-0042")

    def test_paid_is_saved_only_with_the_confirmation_ticked(self) -> None:
        identifier = self.ids["lieferantenrechnung.pdf"]
        app = self._opened("lieferantenrechnung.pdf")

        app.selectbox(key=f"invoice_status_{identifier}").select(PAID)
        app = self._run(app)
        app.button(key=f"invoice_save_status_{identifier}").click()
        app = self._run(app)

        self.assertIn("only when you confirm", app.error[0].value)
        self.assertEqual(get_invoice(identifier).payment_status, UNKNOWN_STATUS)

        app.selectbox(key=f"invoice_evidence_{identifier}").select(0)
        app.checkbox(key=f"invoice_paid_confirmed_{identifier}").check()
        app.button(key=f"invoice_save_status_{identifier}").click()
        app = self._run(app)

        self.assertEqual(get_invoice(identifier).payment_status, PAID)
        [change] = invoice_history(identifier)
        self.assertIn("kontoauszug.pdf: Buchungstag 16.11.2026", change.note)
        self.assertIn("Payment status saved.", [success.value for success in app.success])
        # The reminder that names it is now worth a look.
        self.assertIn("although it is marked as paid", " | ".join(warning.value for warning in app.warning))

    def test_a_correction_in_the_form_is_saved_with_its_history(self) -> None:
        identifier = self.ids["kundenrechnung.pdf"]
        app = self._opened("kundenrechnung.pdf")
        self.assertEqual(app.text_input(key=f"invoice_set_gross_{identifier}").value, "642,60")

        app.text_input(key=f"invoice_set_due_date_{identifier}").set_value("morgen")
        self._submit(app, identifier)
        app = self._run(app)
        self.assertIn("Due date: Enter a date such as 17.11.2026.", [error.value for error in app.error])
        self.assertEqual(invoice_history(identifier), [])

        app.text_input(key=f"invoice_set_due_date_{identifier}").set_value("30.11.2026")
        app.text_input(key=f"invoice_set_note_{identifier}").set_value("mit Kundin vereinbart")
        self._submit(app, identifier)
        app = self._run(app)

        self.assertEqual(get_invoice(identifier).value("due_date"), "2026-11-30")
        [change] = invoice_history(identifier)
        self.assertEqual((change.old_value, change.new_value), ("2026-11-26", "2026-11-30"))
        self.assertEqual(change.note, "mit Kundin vereinbart")
        text = self._text(app)
        self.assertIn("Due date: 26.11.2026 → **30.11.2026** · mit Kundin vereinbart", text)
        self.assertIn("Corrected by you", [caption.value for caption in app.caption])

    def _submit(self, app: AppTest, identifier: str) -> None:
        [button] = [button for button in app.button if button.label == "Save corrections"]
        button.click()

    def test_the_dashboard_sums_up_the_invoices(self) -> None:
        set_payment_status(self.ids["kundenrechnung.pdf"], OPEN)

        app = AppTest.from_function(_dashboard_app, args=(ANNA, self.business.workspace_id), default_timeout=60).run()

        self.assertEqual(len(app.exception), 0, app.exception)
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(metrics["Open, to receive"], "642,60 EUR")
        # The supplier invoice saved twice is counted once.
        self.assertEqual(metrics["Incoming invoices"], "2")

    def test_without_invoices_the_page_says_where_to_add_them(self) -> None:
        self.workspace_id = create_business_workspace(ANNA, "Neu").workspace_id

        app = self._page()

        self.assertIn("No invoices yet", app.info[0].value)
        self.assertEqual(len(app.metric), 0)


if __name__ == "__main__":
    unittest.main()
