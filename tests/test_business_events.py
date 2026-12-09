"""Business deadlines: finding them, their dates and doubts, what a person does with them."""

import io
import json
import unittest
import zipfile
from datetime import date

import business_samples as samples
import database_key  # noqa: F401  (a key for the temporary test databases)
import event_samples as events_of
import invoice_samples as invoices_of
from speed import slow
from streamlit.testing.v1 import AppTest
from test_business_documents import ANNA, BEN, _InboxTestCase

from document_assistant import database
from document_assistant.account_data import export_account
from document_assistant.business_documents import OTHER, delete_business_document, get_business_document
from document_assistant.business_event_detection import detect_document_events, sync_business_events
from document_assistant.business_events import (
    BAD_OFFSETS,
    CALCULATED,
    CANCELLATION,
    CLOSED,
    COMPLETED,
    CONTRACT_PAYMENT,
    CUSTOMER_PAYMENT,
    DISMISSED,
    DOCUMENT_REQUEST,
    FLAG_NO_NOTICE_DATE,
    FLAG_NO_NOTICE_PERIOD,
    FLAG_NO_RULE,
    FLAG_PAYMENT_TERM,
    FLAG_RECEIPT,
    FLAG_REGIONAL,
    FLAG_TERM,
    FLAG_YEARLY,
    HIGH,
    INSURANCE_RENEWAL,
    INVOICE_PAYMENT,
    LEASE_DATE,
    LEGAL_RULE,
    MEDIUM,
    OBJECTION_PERIOD,
    PAID_NOTE,
    PRICE_ADJUSTMENT,
    REQUIRED,
    SET_BY_USER,
    SNOOZE_IN_PAST,
    SNOOZED,
    STATED,
    SUGGESTED,
    TAX_PAYMENT,
    TAX_RESPONSE,
    TERM_END,
    TO_DO,
    BusinessEvent,
    EventError,
    as_calendar_events,
    complete_event,
    dismiss_event,
    event_history,
    get_event,
    list_events,
    reminder_timeline,
    reopen_event,
    reschedule_event,
    set_reminders,
    snooze_event,
)
from document_assistant.business_profile import save_profile
from document_assistant.business_rules import (
    OBJECTION,
    nationwide_holidays,
    next_working_day,
    objection_deadline,
    rule_for,
    rule_version,
)
from document_assistant.calendar_store import calendar_ics, list_calendar_events
from document_assistant.calendar_ui import _month_grid
from document_assistant.document_store import (
    SCHEMA_VERSION,
    WorkspaceAccessError,
    user_database_path,
    workspace_database_path,
)
from document_assistant.invoices import PAID, PARTLY_PAID, correct_invoice, set_payment_status
from document_assistant.pdf_reader import extract_pdf_text
from document_assistant.schema_rollback import rollback_database, schema_version
from document_assistant.workspaces import create_business_workspace

TODAY = date(2026, 12, 1)
OWNER = "Jonas Beispiel"


class _EventTestCase(_InboxTestCase):
    def _put(self, name: str, lines: list[str]) -> str:
        return self._add(name, samples.pdf(lines)).document.document_id

    def _events(self) -> list[BusinessEvent]:
        sync_business_events(OWNER, TODAY)
        return list_events()

    def _of(self, event_type: str) -> BusinessEvent:
        [event] = [event for event in self._events() if event.event_type == event_type]
        return event


class InvoiceDeadlineTests(_EventTestCase):
    def test_a_supplier_invoice_gives_its_stated_payment_date(self) -> None:
        document_id = self._put("lieferantenrechnung.pdf", invoices_of.SUPPLIER_LINES)

        event = self._of(INVOICE_PAYMENT)

        self.assertEqual((event.due_date, event.trigger_date), (date(2026, 11, 17), date(2026, 11, 3)))
        self.assertEqual((event.date_basis, event.confidence, event.flags), (STATED, 0.9, ()))
        self.assertEqual((event.document_id, event.filename, event.page), (document_id, "lieferantenrechnung.pdf", 1))
        self.assertEqual(event.passage, "Zahlbar bis 17.11.2026")
        self.assertEqual(event.subject, "RT-2026-0815 · Radteile Muster GmbH · 476,00 EUR")
        self.assertEqual((event.action_kind, event.priority, event.status), (REQUIRED, MEDIUM, TO_DO))
        self.assertEqual(event.action, "Pay the invoice, then set its payment status.")
        self.assertEqual((event.workspace_id, event.responsible), (self.business.workspace_id, OWNER))
        self.assertEqual((event.reminder_offsets, event.rule_id), ((7, 1), ""))
        self.assertEqual(event.days_until(TODAY), -14)
        self.assertTrue(event.needs_reminder(TODAY))

    def test_a_customer_invoice_is_followed_until_it_is_paid_and_says_its_date_is_calculated(self) -> None:
        document_id = self._put("kundenrechnung.pdf", invoices_of.CUSTOMER_LINES)

        event = self._of(CUSTOMER_PAYMENT)

        self.assertEqual((event.due_date, event.date_basis), (date(2026, 11, 26), CALCULATED))
        self.assertEqual((event.confidence, event.flags), (0.7, (FLAG_PAYMENT_TERM,)))
        self.assertIn("14 Tagen", event.passage)
        self.assertEqual((event.action_kind, event.days_until(TODAY)), (SUGGESTED, -5))

        set_payment_status(document_id, PAID, confirmed_by_user=True)
        event = self._of(CUSTOMER_PAYMENT)
        self.assertEqual(event.status, COMPLETED)
        self.assertEqual(event_history(event.event_id)[0].note, PAID_NOTE)

    def test_one_invoice_is_one_event_however_often_it_is_found(self) -> None:
        self._put("lieferantenrechnung.pdf", invoices_of.SUPPLIER_LINES)
        self.assertEqual(sync_business_events(OWNER, TODAY), 1)
        # A second file of the same invoice, and looking again.
        self._put("lieferantenrechnung-kopie.pdf", invoices_of.DUPLICATE_LINES)

        self.assertEqual(sync_business_events(OWNER, TODAY), 0)
        self.assertEqual(sync_business_events(OWNER, TODAY), 0)
        self.assertEqual(len(list_events()), 1)
        # One event is on each reminder day and on its due date once.
        self.assertEqual(reminder_timeline(list_events(), date(2026, 11, 1)).__len__(), 3)

    def test_an_invoice_marked_paid_gives_no_event_and_one_without_a_due_date_neither(self) -> None:
        paid = self._put("lieferantenrechnung.pdf", invoices_of.SUPPLIER_LINES)
        set_payment_status(paid, PAID, confirmed_by_user=True)
        self._put("ohne-ziel.pdf", [line for line in invoices_of.WRONG_SUMS_LINES if "Zahlbar" not in line])

        self.assertEqual(self._events(), [])

    def test_the_event_follows_its_invoice_but_not_against_the_persons_own_date(self) -> None:
        document_id = self._put("lieferantenrechnung.pdf", invoices_of.SUPPLIER_LINES)
        event = self._of(INVOICE_PAYMENT)

        # A reminder for the invoice arrives: the event becomes urgent.
        self._put("mahnung.pdf", invoices_of.REMINDER_LINES)
        self.assertEqual(self._of(INVOICE_PAYMENT).priority, HIGH)
        # The due date of the invoice is corrected: the event follows.
        correct_invoice(document_id, {"due_date": "20.11.2026"})
        self.assertEqual(self._of(INVOICE_PAYMENT).due_date, date(2026, 11, 20))

        reschedule_event(event.event_id, date(2026, 12, 5), "mit Lieferant vereinbart")
        correct_invoice(document_id, {"due_date": "21.11.2026"})
        event = self._of(INVOICE_PAYMENT)
        self.assertEqual((event.due_date, event.date_basis), (date(2026, 12, 5), SET_BY_USER))

    def test_a_reminder_with_a_later_day_to_pay_moves_the_event_to_the_reminder(self) -> None:
        self._put("lieferantenrechnung.pdf", invoices_of.SUPPLIER_LINES)
        self.assertEqual(self._of(INVOICE_PAYMENT).due_date, date(2026, 11, 17))

        reminder_id = self._put("mahnung.pdf", invoices_of.REMINDER_LINES)
        event = self._of(INVOICE_PAYMENT)

        # One debt, one event: now due on the reminder's day, with the reminder's line.
        self.assertEqual((event.due_date, event.priority, event.document_id), (date(2026, 11, 30), HIGH, reminder_id))
        self.assertIn("30.11.2026", event.passage)
        self.assertEqual(len(list_events()), 1)
        self.assertEqual(event_history(event.event_id)[-1].new_value, "2026-11-30")

    def test_the_event_names_what_is_still_to_pay(self) -> None:
        document_id = self._put("lieferantenrechnung.pdf", invoices_of.SUPPLIER_LINES)
        # A reminder that asks for the invoice and its fee.
        reminder = invoices_of.letter(
            *invoices_of.SUPPLIER,
            invoices_of.US,
            [
                "Mahnung",
                "Unsere Rechnung RT-2026-0815 ist noch nicht beglichen.",
                "Zu zahlender Betrag: 481,00 EUR",
                "Bitte zahlen Sie spätestens bis zum 30.11.2026.",
            ],
        )
        self._put("mahnung.pdf", reminder)
        self.assertEqual(self._of(INVOICE_PAYMENT).subject, "RT-2026-0815 · Radteile Muster GmbH · 481,00 EUR")

        # Part of it is paid: what is left, as the Invoices page counts it.
        set_payment_status(document_id, PARTLY_PAID, confirmed_by_user=True, paid_amount="300.00")

        self.assertEqual(self._of(INVOICE_PAYMENT).subject, "RT-2026-0815 · Radteile Muster GmbH · 176,00 EUR")

    def test_a_reminder_for_an_invoice_that_is_not_here_is_the_event(self) -> None:
        self._put("mahnung.pdf", samples.REMINDER_LINES)

        event = self._of(INVOICE_PAYMENT)

        self.assertEqual((event.due_date, event.priority), (date(2026, 11, 30), HIGH))
        self.assertIn("RT-2026-0711", event.subject)


class InsuranceRenewalTests(_EventTestCase):
    def test_renewal_last_day_to_cancel_and_new_price_are_three_events(self) -> None:
        document_id = self._put("versicherung.pdf", events_of.insurance())

        found = {event.event_type: event for event in self._events()}

        self.assertEqual(set(found), {INSURANCE_RENEWAL, CANCELLATION, PRICE_ADJUSTMENT})
        renewal = found[INSURANCE_RENEWAL]
        self.assertEqual((renewal.due_date, renewal.date_basis, renewal.flags), (date(2027, 6, 1), STATED, ()))
        self.assertEqual(renewal.passage, "Vertragsablauf: 01.06.2027")
        # Three months before the end, as the policy states: calculated, and marked so.
        cancel = found[CANCELLATION]
        self.assertEqual((cancel.due_date, cancel.trigger_date), (date(2027, 3, 1), date(2027, 6, 1)))
        self.assertEqual((cancel.date_basis, cancel.confidence, cancel.flags), (CALCULATED, 0.7, (FLAG_TERM,)))
        self.assertIn("Kündigungsfrist: 3 Monate", cancel.passage)
        self.assertEqual(cancel.reminder_offsets, (30, 7))
        price = found[PRICE_ADJUSTMENT]
        self.assertEqual((price.due_date, price.date_basis), (date(2027, 6, 1), STATED))
        self.assertIn("neuer Jahresbeitrag 410,00 EUR", price.passage)
        self.assertTrue(all(event.document_id == document_id and not event.rule_id for event in found.values()))
        # Every passage is a line of the saved document.
        text = " ".join(extract_pdf_text(samples.pdf(events_of.insurance())).split())
        for event in found.values():
            for part in event.passage.split(" · "):
                self.assertIn(part, text)

    def test_a_date_of_an_earlier_year_moves_to_the_next_and_says_so(self) -> None:
        document_id = self._put("versicherung-alt.pdf", events_of.insurance("01.06.2024", notice=False, price=False))
        document = get_business_document(document_id)
        text = extract_pdf_text(samples.pdf(events_of.insurance("01.06.2024", notice=False, price=False)))

        [renewal] = detect_document_events(document, text, TODAY)

        self.assertEqual((renewal.event_type, renewal.due_date), (INSURANCE_RENEWAL, date(2027, 6, 1)))
        self.assertEqual((renewal.date_basis, renewal.confidence), (CALCULATED, 0.6))
        # No period of notice is stated: no last day to cancel is made up.
        self.assertEqual(renewal.flags, (FLAG_YEARLY, FLAG_NO_NOTICE_PERIOD))

    def test_a_minimum_term_ends_a_term_after_its_start(self) -> None:
        self._put("stromliefervertrag.pdf", samples.SUBSCRIPTION_LINES)

        event = self._of(TERM_END)

        self.assertEqual((event.due_date, event.date_basis), (date(2027, 12, 31), CALCULATED))
        self.assertEqual(event.flags, (FLAG_TERM, FLAG_NO_NOTICE_PERIOD))

    def test_documents_without_a_date_to_act_on_give_no_event(self) -> None:
        for name, lines in (
            ("mietvertrag.pdf", samples.RENT_LINES),
            ("rahmenvertrag.pdf", samples.CONTRACT_LINES),
            ("police.pdf", samples.INSURANCE_LINES),
            ("gewerbeanmeldung.pdf", samples.REGISTRATION_LINES),
            ("kontoauszug.pdf", samples.BANK_LINES),
        ):
            self._put(name, lines)

        self.assertEqual(self._events(), [])


class StatedDayTests(_EventTestCase):
    """Days a document states in so many words: to cancel by, to pay a deposit by, to return a form by."""

    def test_a_stated_last_day_to_cancel_is_taken_as_written(self) -> None:
        lines = [
            *events_of.insurance(notice=False, price=False),
            "Die Kündigung muss dem Versicherer spätestens am 01.03.2027 zugehen.",
        ]
        self._put("versicherung.pdf", lines)

        found = {event.event_type: event for event in self._events()}

        cancel = found[CANCELLATION]
        self.assertEqual((cancel.due_date, cancel.date_basis, cancel.flags), (date(2027, 3, 1), STATED, ()))
        self.assertEqual(cancel.passage, "Die Kündigung muss dem Versicherer spätestens am 01.03.2027 zugehen.")
        self.assertEqual(cancel.trigger_date, date(2027, 6, 1))
        # A day to cancel is stated, so the renewal does not say that none could be found.
        self.assertEqual(found[INSURANCE_RENEWAL].flags, ())

    def test_a_stated_day_of_an_earlier_year_moves_on_with_the_renewal(self) -> None:
        lines = [
            *events_of.insurance("01.06.2024", notice=False, price=False),
            "Die Kündigung muss spätestens am 01.03.2024 eingehen.",
        ]
        document_id = self._put("versicherung-alt.pdf", lines)

        found = {
            event.event_type: event
            for event in detect_document_events(get_business_document(document_id), "\n".join(lines), TODAY)
        }

        self.assertEqual(found[INSURANCE_RENEWAL].due_date, date(2027, 6, 1))
        cancel = found[CANCELLATION]
        self.assertEqual(
            (cancel.due_date, cancel.date_basis, cancel.flags), (date(2027, 3, 1), CALCULATED, (FLAG_YEARLY,))
        )

    def test_the_end_of_a_lease_is_the_date_after_its_words_and_a_deposit_is_a_payment(self) -> None:
        lines = [
            *samples.RENT_LINES[:5],
            "§ 2 Mietbeginn: ab dem 01.01.2027. Das Mietverhältnis ist befristet bis zum 31.12.2029.",
            "§ 4 Kaution: 2.550,00 EUR, zahlbar bis zum 15.12.2026.",
        ]
        self._put("gewerbemietvertrag.pdf", lines)

        found = {event.event_type: event for event in self._events()}

        self.assertEqual(found[LEASE_DATE].due_date, date(2029, 12, 31))
        payment = found[CONTRACT_PAYMENT]
        self.assertEqual(
            (payment.due_date, payment.priority, payment.action_kind), (date(2026, 12, 15), HIGH, REQUIRED)
        )
        self.assertIn("Kaution", payment.passage)

    def test_a_form_to_return_by_a_day_is_a_request_and_not_a_bank_record(self) -> None:
        lines = samples.letter(
            "Eventagentur Muster GmbH",
            "Festplatz 2 · 54321 Beispielstadt",
            samples.US,
            [
                "Lieferantenstammblatt",
                "Bitte senden Sie das ausgefüllte Formular bis zum 10.12.2026 zurück.",
                "Firmenname:",
                "IBAN:",
            ],
        )
        document_id = self._put("lieferantenstammblatt.pdf", lines)

        self.assertEqual(get_business_document(document_id).category, OTHER)
        event = self._of(DOCUMENT_REQUEST)
        self.assertEqual((event.due_date, event.action_kind, event.date_basis), (date(2026, 12, 10), REQUIRED, STATED))


class TaxOfficeTests(_EventTestCase):
    def test_a_notice_gives_its_stated_payment_date_and_the_objection_period_by_rule(self) -> None:
        self._put("bescheid.pdf", events_of.tax_notice())

        found = {event.event_type: event for event in self._events()}

        self.assertEqual(set(found), {TAX_PAYMENT, OBJECTION_PERIOD})
        payment = found[TAX_PAYMENT]
        self.assertEqual((payment.due_date, payment.date_basis), (date(2026, 12, 10), STATED))
        self.assertEqual(
            (payment.passage, payment.priority, payment.action_kind), ("Fällig am 10.12.2026", HIGH, REQUIRED)
        )
        self.assertEqual(payment.reminder_offsets, (14, 7, 1))
        # Posted 02.11., received on the fourth day, one month, and the Sunday moves to Monday.
        objection = found[OBJECTION_PERIOD]
        self.assertEqual((objection.due_date, objection.trigger_date), (date(2026, 12, 7), date(2026, 11, 2)))
        self.assertEqual((objection.date_basis, objection.confidence), (LEGAL_RULE, 0.6))
        self.assertEqual((objection.rule_id, objection.rule_version), (OBJECTION, "2025-01"))
        self.assertEqual(objection.flags, (FLAG_RECEIPT, FLAG_REGIONAL))
        self.assertEqual((objection.passage, objection.action_kind), ("Datum: 02.11.2026", SUGGESTED))
        rule = rule_version(objection.rule_id, objection.rule_version)
        self.assertIn("§ 355 Abs. 1", rule.citation)
        self.assertTrue(all(source.startswith("https://www.gesetze-im-internet.de/") for source in rule.sources))

    def test_a_notice_without_a_date_gets_no_calculated_deadline(self) -> None:
        self._put("bescheid-ohne-datum.pdf", events_of.tax_notice(None))

        objection = self._of(OBJECTION_PERIOD)

        self.assertIsNone(objection.due_date)
        self.assertEqual((objection.flags, objection.rule_id, objection.confidence), ((FLAG_NO_NOTICE_DATE,), "", 0.3))
        self.assertTrue(objection.needs_attention(TODAY))
        self.assertFalse(objection.needs_reminder(TODAY))
        # The person reads the date from the envelope and sets the deadline.
        reschedule_event(objection.event_id, date(2026, 12, 9))
        self.assertEqual(get_event(objection.event_id).date_basis, SET_BY_USER)

    def test_a_notice_from_before_the_checked_rule_gets_no_calculated_deadline(self) -> None:
        self._put("bescheid-2024.pdf", events_of.tax_notice("02.11.2024"))

        objection = self._of(OBJECTION_PERIOD)

        self.assertIsNone(objection.due_date)
        self.assertEqual((objection.flags, objection.trigger_date), ((FLAG_NO_RULE,), date(2024, 11, 2)))

    def test_a_request_is_a_stated_date_and_no_objection_period(self) -> None:
        self._put("anfrage.pdf", events_of.TAX_REQUEST_LINES)

        event = self._of(TAX_RESPONSE)

        self.assertEqual((event.due_date, event.date_basis), (date(2026, 12, 15), STATED))
        self.assertIn("bis zum 15.12.2026", event.passage)

    def test_no_deadline_follows_from_the_kind_of_business_alone(self) -> None:
        save_profile(samples.PROFILE)

        self.assertEqual(sync_business_events(OWNER, TODAY), 0)
        self.assertEqual(list_events(), [])

    def test_a_letter_of_a_chamber_gives_its_stated_date(self) -> None:
        self._add("ihk-beitragsbescheid.eml", samples.chamber_email())

        [event] = self._events()

        self.assertEqual(
            (event.due_date, event.date_basis, event.passage), (date(2026, 12, 1), STATED, "Fällig am 01.12.2026")
        )


class RuleTests(unittest.TestCase):
    def test_the_objection_period_is_counted_as_the_law_says(self) -> None:
        deadline = objection_deadline(date(2026, 11, 2))
        self.assertEqual((deadline.received, deadline.due), (date(2026, 11, 6), date(2026, 12, 7)))
        # An end on Easter Monday moves to Tuesday.
        self.assertEqual(objection_deadline(date(2026, 3, 2)).due, date(2026, 4, 7))
        # A plain working day stays; the 31st plus a month is the last day of the month.
        self.assertEqual(objection_deadline(date(2026, 2, 5)).due, date(2026, 3, 9))
        self.assertEqual(objection_deadline(date(2026, 1, 27)).due, date(2026, 3, 2))

    def test_only_a_checked_version_of_a_rule_is_used(self) -> None:
        self.assertIsNone(objection_deadline(date(2024, 12, 31)))
        self.assertIsNone(rule_for(OBJECTION, date(2024, 6, 1)))
        self.assertIsNone(rule_for("something-else", date(2026, 1, 1)))
        rule = rule_for(OBJECTION, date(2025, 1, 1))
        self.assertEqual((rule.version, rule.days_until_received, rule.months), ("2025-01", 4, 1))
        self.assertEqual(rule.verified_on, date(2026, 12, 1))

    def test_working_days_know_weekends_and_nationwide_holidays(self) -> None:
        holidays = nationwide_holidays(2026)
        for day in (date(2026, 4, 3), date(2026, 4, 6), date(2026, 5, 14), date(2026, 5, 25), date(2026, 10, 3)):
            self.assertIn(day, holidays)
        self.assertEqual(len(holidays), 9)
        self.assertEqual(next_working_day(date(2026, 12, 25)), date(2026, 12, 28))
        self.assertEqual(next_working_day(date(2026, 12, 1)), date(2026, 12, 1))


class WhatAPersonDoesTests(_EventTestCase):
    def setUp(self) -> None:
        super().setUp()
        self._put("bescheid.pdf", events_of.tax_notice())
        self.payment = self._of(TAX_PAYMENT)

    def test_snoozing_hides_the_reminder_until_the_day_and_keeps_the_due_date(self) -> None:
        self.assertTrue(self.payment.needs_reminder(TODAY))

        snooze_event(self.payment.event_id, date(2026, 12, 4), TODAY)

        event = get_event(self.payment.event_id)
        self.assertEqual(
            (event.status, event.snoozed_until, event.due_date), (SNOOZED, date(2026, 12, 4), date(2026, 12, 10))
        )
        self.assertFalse(event.needs_reminder(date(2026, 12, 3)))
        self.assertEqual(reminder_timeline([event], date(2026, 12, 3)), [])
        # When the day comes, it is to do again without anyone doing anything.
        self.assertEqual(event.status_on(date(2026, 12, 4)), TO_DO)
        self.assertTrue(event.needs_reminder(date(2026, 12, 4)))
        with self.assertRaises(EventError) as refused:
            snooze_event(self.payment.event_id, TODAY, TODAY)
        self.assertEqual(str(refused.exception), SNOOZE_IN_PAST)

    def test_a_dismissed_event_stays_dismissed_when_the_documents_are_looked_through_again(self) -> None:
        dismiss_event(self.payment.event_id, "bereits per Lastschrift")

        self.assertEqual(sync_business_events(OWNER, TODAY), 0)
        event = get_event(self.payment.event_id)
        self.assertEqual(event.status, DISMISSED)
        self.assertFalse(event.needs_reminder(TODAY))
        self.assertEqual(len(list_events()), 2)
        with self.assertRaises(EventError) as refused:
            reschedule_event(self.payment.event_id, date(2026, 12, 20))
        self.assertEqual(str(refused.exception), CLOSED)

        reopen_event(self.payment.event_id)
        self.assertEqual(get_event(self.payment.event_id).status, TO_DO)

    def test_completing_and_rescheduling_are_kept_in_the_history(self) -> None:
        reschedule_event(self.payment.event_id, date(2026, 12, 15), "Stundung bewilligt")
        complete_event(self.payment.event_id)

        event = get_event(self.payment.event_id)
        self.assertEqual((event.status, event.due_date, event.date_basis), (COMPLETED, date(2026, 12, 15), SET_BY_USER))
        history = event_history(self.payment.event_id)
        self.assertEqual([change.change for change in history], ["status", "due_date"])
        self.assertEqual(
            (history[1].old_value, history[1].new_value, history[1].note),
            ("2026-12-10", "2026-12-15", "Stundung bewilligt"),
        )
        self.assertEqual((history[0].old_value, history[0].new_value), (TO_DO, COMPLETED))

    def test_reminder_days_and_the_responsible_person_can_be_set(self) -> None:
        set_reminders(self.payment.event_id, [3, 30, 3], "Mira Muster")

        event = get_event(self.payment.event_id)
        self.assertEqual((event.reminder_offsets, event.responsible), ((30, 3), "Mira Muster"))
        self.assertEqual(event.reminder_dates, [date(2026, 11, 10), date(2026, 12, 7)])
        with self.assertRaises(EventError) as refused:
            set_reminders(self.payment.event_id, [2])
        self.assertEqual(str(refused.exception), BAD_OFFSETS)

    def test_the_timeline_has_each_reminder_day_once(self) -> None:
        entries = reminder_timeline(list_events(), date(2026, 11, 20))

        self.assertEqual(
            [(entry.day, entry.offset, entry.event.event_type) for entry in entries],
            [
                (date(2026, 11, 23), 14, OBJECTION_PERIOD),
                (date(2026, 11, 26), 14, TAX_PAYMENT),
                (date(2026, 11, 30), 7, OBJECTION_PERIOD),
                (date(2026, 12, 3), 7, TAX_PAYMENT),
                (date(2026, 12, 6), 1, OBJECTION_PERIOD),
                (date(2026, 12, 7), 0, OBJECTION_PERIOD),
                (date(2026, 12, 9), 1, TAX_PAYMENT),
                (date(2026, 12, 10), 0, TAX_PAYMENT),
            ],
        )

    def test_events_use_the_calendars_own_entries_and_calendar_file(self) -> None:
        dismiss_event(self._of(OBJECTION_PERIOD).event_id)

        entries = as_calendar_events(list_events(), TODAY, lambda event: f"Zahlung: {event.subject}")

        [entry] = entries
        self.assertEqual(
            (entry.due_date, entry.remind_days_before, entry.extra_reminder_days), (date(2026, 12, 10), 14, (7, 1))
        )
        self.assertTrue(entry.needs_reminder(TODAY))
        file = calendar_ics(entries)
        self.assertEqual(file.count("BEGIN:VEVENT"), 1)
        self.assertEqual(file.count("BEGIN:VALARM"), 3)
        self.assertIn(f"UID:hauskompass-business-{self.business.workspace_id}-{entry.event_id}@localhost", file)
        self.assertIn("SUMMARY:Zahlung: Finanzamt Beispielstadt", file)
        # Nothing was written into the calendar the person confirms deadlines for.
        self.assertEqual(list_calendar_events(), [])


class StorageTests(_EventTestCase):
    def test_events_stay_in_the_workspace_of_their_document(self) -> None:
        self._put("bescheid.pdf", events_of.tax_notice())
        self.assertEqual(len(self._events()), 2)
        business_file = workspace_database_path(ANNA, self.business.workspace_id)
        self.assertEqual({event.workspace_id for event in list_events(business_file)}, {self.business.workspace_id})

        self.workspace_id = None
        self.assertEqual(self._events(), [])
        self.workspace_id = create_business_workspace(ANNA, "Zweites Geschäft").workspace_id
        self.assertEqual(self._events(), [])
        self.user, self.workspace_id = BEN, None
        self.assertEqual(list_events(), [])
        self.workspace_id = self.business.workspace_id
        with self.assertRaises(WorkspaceAccessError):
            list_events()
        with self.assertRaises(WorkspaceAccessError):
            sync_business_events(OWNER, TODAY)

    def test_events_go_with_their_document(self) -> None:
        document_id = self._put("bescheid.pdf", events_of.tax_notice())
        self._put("versicherung.pdf", events_of.insurance())
        payment = self._of(TAX_PAYMENT)
        complete_event(payment.event_id)

        delete_business_document(document_id)

        self.assertEqual({event.filename for event in self._events()}, {"versicherung.pdf"})
        self.assertEqual(event_history(payment.event_id), [])

    def test_the_download_holds_the_events_and_going_back_refuses_them(self) -> None:
        self._put("bescheid.pdf", events_of.tax_notice())
        complete_event(self._of(TAX_PAYMENT).event_id)

        archive = zipfile.ZipFile(io.BytesIO(export_account()))
        folder = "business-Beispiel Fahrradwerkstatt/database"
        rows = json.loads(archive.read(f"{folder}/business_events.json"))
        self.assertEqual({row["event_type"] for row in rows}, {TAX_PAYMENT, OBJECTION_PERIOD})
        self.assertEqual(len(json.loads(archive.read(f"{folder}/business_event_changes.json"))), 1)

        business = workspace_database_path(ANNA, self.business.workspace_id)
        with self.assertRaises(database.Error):
            rollback_database(business, 5)
        self.assertEqual(schema_version(business), SCHEMA_VERSION)
        self.workspace_id = None
        self.assertEqual(list_events(), [])
        self.assertEqual(rollback_database(user_database_path(ANNA), 5), SCHEMA_VERSION)
        self.assertEqual(schema_version(user_database_path(ANNA)), 5)


def _actions_app() -> None:
    from datetime import date

    from document_assistant.business_actions_ui import render_action_center

    render_action_center(date(2026, 12, 1))


def _calendar_app() -> None:
    from datetime import date

    from document_assistant.business_actions_ui import calendar_entries
    from document_assistant.calendar_ui import render_calendar_page

    render_calendar_page(calendar_entries(date(2026, 12, 1)))


@slow
class ActionCenterPageTests(_EventTestCase):
    def setUp(self) -> None:
        super().setUp()
        save_profile(samples.PROFILE)
        self._put("lieferantenrechnung.pdf", invoices_of.SUPPLIER_LINES)
        self._put("versicherung.pdf", events_of.insurance())
        self._put("bescheid.pdf", events_of.tax_notice())
        self._put("bescheid-ohne-datum.pdf", events_of.tax_notice(None))

    def _page(self, script=_actions_app) -> AppTest:
        app = AppTest.from_function(script, default_timeout=60).run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def _run(self, app: AppTest) -> AppTest:
        app.run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def _text(self, app: AppTest) -> str:
        return " | ".join(element.value for element in app.markdown)

    def _id(self, event_type: str, filename: str) -> int:
        return next(
            event.event_id for event in self._events() if event.event_type == event_type and event.filename == filename
        )

    def test_the_page_lists_what_is_to_do_with_dates_doubts_and_the_timeline(self) -> None:
        app = self._page()

        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(metrics, {"Overdue": "1", "Due within 7 days": "1", "To check": "3", "Snoozed": "0"})
        text = self._text(app)
        self.assertIn(
            "**17.11.2026** (14 day(s) overdue) · **Supplier invoice to pay: RT-2026-0815 · Radteile Muster GmbH", text
        )
        self.assertIn(
            "**07.12.2026** (due in 6 days) · **Objection period (Einspruch): Finanzamt Beispielstadt**", text
        )
        self.assertIn("**No date yet** · **Objection period (Einspruch): Finanzamt Beispielstadt**", text)
        self.assertIn("Required: Pay the amount to the tax office.", text)
        self.assertIn("**01.03.2027** (due in 90 days) · **Last day to cancel: Muster Versicherung AG**", text)
        captions = " | ".join(caption.value for caption in app.caption)
        self.assertIn("Date calculated by a legal rule · High priority · Confidence: 60 % · To do", captions)
        self.assertIn("Legal rule: § 355 Abs. 1, § 122 Abs. 2 Nr. 1, § 108 Abs. 3 AO (rule version 2025-01", captions)
        self.assertIn("Date calculated from terms in the document · Medium priority · Confidence: 70 %", captions)
        self.assertIn("Counted from 02.11.2026", captions)
        # A last day to cancel lies before the renewal it is counted from.
        self.assertIn("Counted back from", captions)
        self.assertIn("bescheid.pdf: “Fällig am 10.12.2026”", captions)
        warnings = " | ".join(warning.value for warning in app.warning)
        self.assertIn("The day you received the notice is not known.", warnings)
        self.assertIn("its date was not found", warnings)
        # The timeline: the reminders ahead, then the day itself.
        self.assertIn(
            "**03.12.2026** · Reminder, 7 day(s) before · Payment to the tax office: Finanzamt Beispielstadt", text
        )
        self.assertIn("**10.12.2026** · **Due** · Payment to the tax office: Finanzamt Beispielstadt", text)
        self.assertGreaterEqual(len([button for button in app.button if button.label == "Source: page 1"]), 8)

    def test_the_list_can_be_narrowed_to_overdue_soon_or_unsure_events(self) -> None:
        app = self._page()

        def listed() -> int:
            return len([button for button in app.button if button.label == "Done"])

        every = listed()
        self.assertGreater(every, 3)
        for option, count in (("Overdue", 1), ("Due within {count} days", 1), ("To check", 3), ("All", every)):
            app.segmented_control(key="action_filter").set_value(option)
            self._run(app)
            self.assertEqual(listed(), count, option)

    def test_done_snooze_dismiss_and_reschedule_work_from_the_page(self) -> None:
        invoice = self._id(INVOICE_PAYMENT, "lieferantenrechnung.pdf")
        payment = self._id(TAX_PAYMENT, "bescheid.pdf")
        price = self._id(PRICE_ADJUSTMENT, "versicherung.pdf")
        undated = self._id(OBJECTION_PERIOD, "bescheid-ohne-datum.pdf")
        app = self._page()

        app.button(key=f"action_done_{invoice}").click()
        app = self._run(app)
        app.selectbox(key=f"action_snooze_days_{payment}").select(3)
        app.button(key=f"action_snooze_{payment}").click()
        app = self._run(app)
        app.button(key=f"action_dismiss_{price}").click()
        app = self._run(app)
        app.date_input(key=f"action_new_date_{undated}").set_value(date(2026, 12, 9))
        app.text_input(key=f"action_note_{undated}").set_value("Poststempel 05.11.")
        app.button(key=f"action_reschedule_{undated}").click()
        app = self._run(app)

        self.assertEqual(get_event(invoice).status, COMPLETED)
        snoozed = get_event(payment)
        self.assertEqual((snoozed.status, snoozed.snoozed_until), (SNOOZED, date(2026, 12, 4)))
        self.assertEqual(get_event(price).status, DISMISSED)
        moved = get_event(undated)
        self.assertEqual((moved.due_date, moved.date_basis), (date(2026, 12, 9), SET_BY_USER))
        self.assertEqual(event_history(undated)[0].note, "Poststempel 05.11.")
        labels = [expander.label for expander in app.expander]
        for label in ("Snoozed (1)", "Completed (1)", "Dismissed (1)"):
            self.assertIn(label, labels)
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual((metrics["Overdue"], metrics["Snoozed"]), ("0", "1"))
        self.assertIn("**09.12.2026** (due in 8 days) · **Objection period (Einspruch)", self._text(app))

        app.button(key=f"action_reopen_{payment}").click()
        self._run(app)
        self.assertEqual(get_event(payment).status, TO_DO)

    def test_the_calendar_file_needs_a_confirmation_first(self) -> None:
        app = self._page()
        self.assertFalse(app.checkbox(key="action_calendar_confirmed").value)
        captions = " | ".join(caption.value for caption in app.caption)
        self.assertIn("The app sends no e-mails or messages.", captions)

        app.checkbox(key="action_calendar_confirmed").check()
        app = self._run(app)

        self.assertTrue(app.checkbox(key="action_calendar_confirmed").value)

    def test_overdue_events_are_listed_and_the_calendar_is_not_called_empty(self) -> None:
        from document_assistant.business_actions_ui import calendar_entries

        app = self._page(_calendar_app)

        overdue = [
            entry for entry in calendar_entries(TODAY) if not entry.done and entry.days_until(date.today()) < 0
        ]
        # The supplier invoice was due in November 2026.
        self.assertTrue(overdue)
        self.assertIn("Overdue", [header.value for header in app.subheader])
        text = self._text(app)
        for entry in overdue:
            self.assertIn(entry.title, text)
        self.assertFalse(any("Your calendar is empty" in info.value for info in app.info))

    def test_the_calendar_shows_the_events_in_its_month_view(self) -> None:
        app = self._page(_calendar_app)

        captions = " | ".join(caption.value for caption in app.caption)
        self.assertIn("The month view also shows the deadlines of the Action center.", captions)
        # The grid itself, as the page builds it from the same entries.
        entries = as_calendar_events(self._events(), TODAY, lambda event: f"Frist: {event.subject}")
        grid = _month_grid(2026, 12, entries)
        self.assertIn("Frist: Finanzamt Beispielstadt", grid)
        november = _month_grid(2026, 11, entries)
        self.assertIn("Frist: RT-2026-0815", november)
        # The reminders of the December deadlines start in November.
        self.assertIn('class="event reminder"', november)

    def test_a_workspace_without_documents_says_where_deadlines_come_from(self) -> None:
        self.workspace_id = create_business_workspace(ANNA, "Neu").workspace_id

        app = self._page()

        self.assertIn("No deadlines found yet", app.info[0].value)


if __name__ == "__main__":
    unittest.main()
