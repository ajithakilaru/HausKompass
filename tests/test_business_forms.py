"""Business forms: prefill with sources, what is missing or contradictory, formats, review, access."""

import unittest
from dataclasses import replace
from datetime import date

import business_samples as samples
import contract_samples as contracts_of
import database_key  # noqa: F401  (a key for the temporary test databases)
import pymupdf
from speed import slow
from streamlit.testing.v1 import AppTest
from test_business_documents import ANNA, BEN, _InboxTestCase

from document_assistant.business_documents import INCOMING, REGISTRATION, review_business_document
from document_assistant.business_form_facts import PROFILE_SOURCE, gather_facts, newest_registration, profile_facts
from document_assistant.business_form_specs import (
    CLAIM,
    ELSTER,
    FORMS,
    GEWA1,
    GEWA2,
    NEW_ACTIVITY,
    RELOCATION,
    SUPPLIER,
)
from document_assistant.business_forms import (
    AWAITING,
    BAD_ADDRESS,
    BAD_FORM_DATE,
    BAD_IBAN,
    BAD_TAX_ID,
    BLOCK_AWAITING,
    BLOCK_CONFLICT,
    BLOCK_INVALID,
    BLOCK_NEEDED,
    BLOCK_REVIEW,
    CONFIRMED,
    CONFLICTING,
    ENTERED,
    MISSING,
    PREFILLED,
    Candidate,
    FieldState,
    FormNotReady,
    evaluate,
    export_blockers,
    fill_official_pdf,
    iban_is_valid,
    match_pdf_fields,
    worksheet,
)
from document_assistant.business_profile import (
    BAD_POSTAL_CODE,
    BAD_TAX_NUMBER,
    FREELANCE,
    NEEDED,
    UNKNOWN,
    VAT_ID_TYPO,
    YES,
    save_profile,
)
from document_assistant.document_store import WorkspaceAccessError
from document_assistant.form_filling import pdf_form_fields

TODAY = date(2026, 12, 2)
# The profile of the samples, with the activity in the words of the registration.
PROFILE = replace(samples.PROFILE, activity="Reparatur und Verkauf von Fahrrädern")
OLD_ADDRESS = "Musterweg 3, 54321 Beispielstadt"
NEW_ADDRESS = "Neue Gasse 7, 54321 Beispielstadt"
# What only the person knows: the app has no source for these.
PERSONAL = {
    "birth_date": "14.03.1988",
    "birth_place": "Beispielstadt, Deutschland",
    "nationality": "deutsch",
    "home_address": "Wohnweg 5, 54321 Beispielstadt",
}
MOVE = {
    **PERSONAL,
    "change": RELOCATION,
    "new_site_address": NEW_ADDRESS,
    "other_reasons": "Verlegung der Betriebsstätte innerhalb der Gemeinde",
    "changed_on": "01.01.2027",
}


def _by_key(states: list[FieldState]) -> dict[str, FieldState]:
    return {state.spec.key: state for state in states}


def _gewa2_pdf() -> bytes:
    """A fillable PDF with some of the fields of GewA 2, labelled as the form prints them."""
    document = pymupdf.open()
    page = document.new_page()
    widgets = [
        ("f3", pymupdf.PDF_WIDGET_TYPE_TEXT, "3 Name des Geschäfts"),
        ("f4", pymupdf.PDF_WIDGET_TYPE_TEXT, "4 Name"),
        ("f5", pymupdf.PDF_WIDGET_TYPE_TEXT, "5 Vornamen"),
        ("f15", pymupdf.PDF_WIDGET_TYPE_TEXT, "15 Betriebsstätte"),
        ("f17", pymupdf.PDF_WIDGET_TYPE_TEXT, "17 Frühere Betriebsstätte"),
        ("f21", pymupdf.PDF_WIDGET_TYPE_TEXT, "21 Datum der Änderung"),
        ("f23", pymupdf.PDF_WIDGET_TYPE_CHECKBOX, "23 eine Hauptniederlassung"),
    ]
    for number, (name, kind, label) in enumerate(widgets):
        widget = pymupdf.Widget()
        widget.field_name = name
        widget.field_label = label
        widget.field_type = kind
        widget.rect = pymupdf.Rect(150, 70 + 30 * number, 500, 90 + 30 * number)
        page.add_widget(widget)
    return document.tobytes()


def _values(pdf_bytes: bytes) -> dict[str, str]:
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        return {widget.field_name: widget.field_value for page in document for widget in page.widgets()}


class _FormTestCase(_InboxTestCase):
    def _registration(self, confirmed: bool = True, lines: list[str] | None = None) -> str:
        document_id = self._add(
            "gewerbeanmeldung.pdf", samples.pdf(lines or samples.REGISTRATION_LINES)
        ).document.document_id
        if confirmed:
            review_business_document(document_id, REGISTRATION, INCOMING)
        return document_id

    def _states(self, form, entries=None, confirmed=()) -> dict[str, FieldState]:
        return _by_key(evaluate(form, gather_facts(TODAY), entries, confirmed))


class PrefillTests(_FormTestCase):
    def test_a_gewerbeummeldung_is_prefilled_from_the_registration_and_a_new_confirmed_address(self) -> None:
        save_profile(PROFILE)
        registration_id = self._registration()
        facts = gather_facts(TODAY)

        states = evaluate(GEWA2, facts, MOVE, confirmed=["new_site_address"])
        by_key = _by_key(states)

        # The proprietor's legal name and the trading name are separate fields.
        self.assertEqual((by_key["last_name"].value, by_key["first_names"].value), ("Beispiel", "Jonas"))
        self.assertEqual(by_key["trading_name"].value, "Beispiel Fahrradwerkstatt")
        for key in ("last_name", "first_names", "trading_name", "continued_activity", "previous_site_address"):
            self.assertEqual(by_key[key].status, PREFILLED, key)
        # Field 17, the address so far: the profile and the registration agree, and both are named.
        previous = by_key["previous_site_address"]
        self.assertEqual(previous.value, OLD_ADDRESS)
        self.assertEqual(
            {(candidate.source, candidate.document_id, candidate.page) for candidate in previous.candidates},
            {(PROFILE_SOURCE, "", None), ("gewerbeanmeldung.pdf", registration_id, 1)},
        )
        [from_document] = [candidate for candidate in previous.candidates if candidate.document_id]
        self.assertEqual(from_document.quote, f"Betriebsstätte: {OLD_ADDRESS}")
        self.assertTrue(from_document.confirmed)
        self.assertEqual(by_key["continued_activity"].value, "Reparatur und Verkauf von Fahrrädern")
        # Field 15, the new address: entered by the person and confirmed by them.
        self.assertEqual(
            (by_key["new_site_address"].status, by_key["new_site_address"].value), (CONFIRMED, NEW_ADDRESS)
        )
        self.assertEqual(by_key["signed_on"].value, "02.12.2026")
        self.assertEqual(by_key["changed_on"].status, ENTERED)
        # Fields 1 and 2 are for businesses in the register; this one is not.
        self.assertNotIn("registered_name", by_key)
        # Fields that belong to another kind of change are not shown.
        self.assertNotIn("new_activity", by_key)
        self.assertNotIn("site_address", by_key)

        self.assertEqual(export_blockers(states, reviewed=True), [])
        sheet = worksheet(GEWA2, states, reviewed=True)
        self.assertIn(f"15 Betriebsstätte: {NEW_ADDRESS}", sheet)
        self.assertIn(f"17 Frühere Betriebsstätte: {OLD_ADDRESS}", sheet)
        self.assertIn("4 Name: Beispiel", sheet)
        self.assertIn("- 17 Frühere Betriebsstätte: Business profile, gewerbeanmeldung.pdf", sheet)
        self.assertIn("nicht übermittelt", sheet)

    def test_a_new_address_waits_for_confirmation_and_nothing_is_exported_before_the_review(self) -> None:
        save_profile(PROFILE)
        self._registration()
        facts = gather_facts(TODAY)

        states = evaluate(GEWA2, facts, MOVE)
        self.assertEqual(_by_key(states)["new_site_address"].status, AWAITING)
        self.assertEqual(
            export_blockers(states, reviewed=True), [(BLOCK_AWAITING, ["New address of the business premises"])]
        )
        with self.assertRaises(FormNotReady):
            worksheet(GEWA2, states, reviewed=True)
        # Confirmed, but not reviewed: still nothing.
        states = evaluate(GEWA2, facts, MOVE, confirmed=["new_site_address"])
        self.assertEqual(export_blockers(states, reviewed=False), [(BLOCK_REVIEW, [])])
        with self.assertRaises(FormNotReady):
            worksheet(GEWA2, states, reviewed=False)
        with self.assertRaises(FormNotReady):
            fill_official_pdf(_gewa2_pdf(), GEWA2, states, reviewed=False)

    def test_a_value_from_a_document_nobody_confirmed_waits_for_confirmation(self) -> None:
        save_profile(replace(PROFILE, tax_number=""))
        bank_id = self._add("kontoauszug.pdf", samples.pdf(samples.BANK_LINES)).document.document_id
        self._add("finanzamt.pdf", samples.pdf(samples.TAX_OFFICE_LINES))

        by_key = self._states(SUPPLIER)
        iban = by_key["iban"]
        self.assertEqual((iban.status, iban.value), (AWAITING, "DE02 1203 0000 0000 2020 51"))
        [candidate] = iban.candidates
        self.assertEqual(
            (candidate.source, candidate.page, candidate.quote, candidate.confirmed),
            ("kontoauszug.pdf", 1, "IBAN: DE02 1203 0000 0000 2020 51", False),
        )
        self.assertEqual((by_key["tax_number"].status, by_key["tax_number"].value), (AWAITING, "000/000/00000"))
        # The person confirms the field, or confirms the document on the Inbox page.
        self.assertEqual(self._states(SUPPLIER, confirmed=["iban"])["iban"].status, CONFIRMED)
        review_business_document(bank_id, "bank", INCOMING)
        self.assertEqual(self._states(SUPPLIER)["iban"].status, PREFILLED)

    def test_a_claim_notification_takes_insurer_and_policy_number_from_the_policy(self) -> None:
        save_profile(PROFILE)
        self._add("versicherungsschein.pdf", samples.pdf(contracts_of.policy()))

        by_key = self._states(CLAIM)
        self.assertEqual(
            (by_key["insurer"].value, by_key["policy_number"].value, by_key["policyholder"].value),
            ("Muster Versicherung AG", "BHV-2026-4711", "Beispiel Fahrradwerkstatt"),
        )
        self.assertEqual(by_key["policy_number"].status, AWAITING)
        self.assertEqual(by_key["policy_number"].candidates[0].quote, "Versicherungsschein-Nr.: BHV-2026-4711")
        self.assertEqual(by_key["street"].status, PREFILLED)
        self.assertEqual(by_key["loss_date"].status, MISSING)
        # Asked only when the police was informed, or someone else was harmed.
        self.assertNotIn("police_reference", by_key)
        shown = self._states(CLAIM, {"police": YES, "who": "third_party"})
        self.assertIn("police_reference", shown)
        self.assertIn("third_party", shown)


class MissingDataTests(_FormTestCase):
    def test_a_missing_tax_number_or_iban_stays_empty_and_blocks_the_export(self) -> None:
        save_profile(replace(PROFILE, tax_number="", vat_id=""))

        states = evaluate(SUPPLIER, gather_facts(TODAY))
        by_key = _by_key(states)
        for key in ("tax_number", "iban", "account_holder"):
            self.assertEqual((by_key[key].status, by_key[key].value, by_key[key].problem), (MISSING, "", NEEDED), key)
        # Not needed and not known: empty, and not in the way.
        self.assertEqual((by_key["vat_id"].status, by_key["vat_id"].value, by_key["vat_id"].problem), (MISSING, "", ""))
        [(message, fields)] = export_blockers(states, reviewed=True)
        self.assertEqual(message, BLOCK_NEEDED)
        self.assertEqual(fields, ["Tax number (Steuernummer)", "IBAN", "Account holder"])
        with self.assertRaises(FormNotReady) as raised:
            worksheet(SUPPLIER, states, reviewed=True)
        self.assertIn("Fill in these fields: Tax number (Steuernummer), IBAN, Account holder.", str(raised.exception))

    def test_what_only_the_person_knows_is_never_taken_from_somewhere_else(self) -> None:
        save_profile(PROFILE)
        self._registration()

        by_key = self._states(GEWA1)
        for key in ("birth_date", "birth_place", "nationality", "home_address"):
            self.assertEqual((by_key[key].status, by_key[key].value), (MISSING, ""), key)
        # The business address is known; it is not offered as the home address.
        self.assertEqual(by_key["site_address"].value, OLD_ADDRESS)
        self.assertEqual(by_key["home_address"].candidates, ())
        elster = self._states(ELSTER)
        self.assertEqual((elster["tax_id"].status, elster["tax_id"].value), (MISSING, ""))
        self.assertEqual(elster["iban"].value, "")

    def test_without_a_trading_name_the_owner_works_under_their_own_name(self) -> None:
        save_profile(replace(PROFILE, business_name=""))

        by_key = self._states(SUPPLIER)
        self.assertEqual(by_key["legal_name"].value, "Jonas Beispiel")
        self.assertEqual((by_key["trading_name"].status, by_key["trading_name"].value), (MISSING, ""))
        self.assertEqual(by_key["legal_form"].value, "Einzelunternehmen")

    def test_a_workspace_without_a_profile_has_only_what_its_documents_state(self) -> None:
        self._registration(confirmed=False)

        by_key = self._states(GEWA1)
        self.assertEqual((by_key["site_address"].status, by_key["site_address"].value), (AWAITING, OLD_ADDRESS))
        self.assertEqual(by_key["site_email"].status, MISSING)
        self.assertEqual(by_key["signed_on"].status, PREFILLED)


class ContradictionTests(_FormTestCase):
    def test_a_contradictory_address_is_shown_as_a_conflict_until_the_person_chooses_and_confirms(self) -> None:
        save_profile(replace(PROFILE, street="Hafenstraße 9"))
        registration_id = self._registration()
        facts = gather_facts(TODAY)

        states = evaluate(GEWA1, facts)
        address = _by_key(states)["site_address"]
        self.assertEqual((address.status, address.value), (CONFLICTING, ""))
        self.assertEqual(
            {(candidate.value, candidate.source) for candidate in address.candidates},
            {
                ("Hafenstraße 9, 54321 Beispielstadt", PROFILE_SOURCE),
                (OLD_ADDRESS, "gewerbeanmeldung.pdf"),
            },
        )
        self.assertIn((BLOCK_CONFLICT, ["Address of the business premises"]), export_blockers(states, True))
        # Choosing is not enough: the choice counts when it is confirmed.
        chosen = {"site_address": OLD_ADDRESS}
        self.assertEqual(_by_key(evaluate(GEWA1, facts, chosen))["site_address"].status, CONFLICTING)
        confirmed = _by_key(evaluate(GEWA1, facts, chosen, ["site_address"]))["site_address"]
        self.assertEqual((confirmed.status, confirmed.value), (CONFIRMED, OLD_ADDRESS))
        # The parts of the address conflict in the forms that ask for them one by one.
        self.assertEqual(_by_key(evaluate(SUPPLIER, facts))["street"].status, CONFLICTING)
        self.assertEqual(_by_key(evaluate(SUPPLIER, facts))["city"].status, PREFILLED)
        self.assertTrue(registration_id)

    def test_the_same_value_written_differently_is_no_conflict(self) -> None:
        save_profile(replace(PROFILE, street="musterweg  3"))
        self._registration()

        self.assertEqual(self._states(GEWA1)["site_address"].status, PREFILLED)

    def test_two_policies_are_two_candidates_for_the_claim(self) -> None:
        save_profile(PROFILE)
        self._add("versicherungsschein.pdf", samples.pdf(contracts_of.policy()))
        self._add("inhaltsversicherung.pdf", samples.pdf(contracts_of.PROPERTY_LINES))

        number = self._states(CLAIM)["policy_number"]
        self.assertEqual(number.status, CONFLICTING)
        self.assertEqual({candidate.value for candidate in number.candidates}, {"BHV-2026-4711", "GIV-2026-0099"})


class FormatTests(_FormTestCase):
    def test_values_that_are_not_well_formed_are_named_and_block_the_export(self) -> None:
        save_profile(PROFILE)
        entries = {
            "iban": "DE02 1203 0000 0000 2020 52",
            "postal_code": "5432",
            "tax_number": "12/345",
            "vat_id": "DE123456789",
            "signed_on": "31.02.2026",
            "email": "werkstatt-at-example",
            "account_holder": "Jonas Beispiel",
        }
        states = evaluate(SUPPLIER, gather_facts(TODAY), entries)
        problems = {state.spec.key: state.problem for state in states if state.problem}

        self.assertEqual(
            problems,
            {
                "iban": BAD_IBAN,
                "postal_code": BAD_POSTAL_CODE,
                "tax_number": BAD_TAX_NUMBER,
                "vat_id": VAT_ID_TYPO,
                "signed_on": BAD_FORM_DATE,
                "email": "Enter an e-mail address such as name@example.org.",
            },
        )
        [(message, fields)] = export_blockers(states, reviewed=True)
        self.assertEqual(message, BLOCK_INVALID)
        self.assertEqual(len(fields), 6)
        with self.assertRaises(FormNotReady):
            worksheet(SUPPLIER, states, reviewed=True)

    def test_addresses_dates_and_numbers_of_the_official_forms_are_checked(self) -> None:
        save_profile(PROFILE)
        by_key = self._states(
            GEWA2,
            {
                **MOVE,
                "new_site_address": "Neue Gasse 7, Beispielstadt",
                "changed_on": "2027-01-01",
                "staff_full_time": "zwei",
            },
        )
        self.assertEqual(by_key["new_site_address"].problem, BAD_ADDRESS)
        self.assertEqual(by_key["changed_on"].problem, BAD_FORM_DATE)
        self.assertEqual(by_key["staff_full_time"].problem, "Enter a whole number.")
        self.assertEqual(self._states(ELSTER, {"tax_id": "1234"})["tax_id"].problem, BAD_TAX_ID)
        self.assertEqual(self._states(ELSTER, {"tax_id": "12 345 678 901"})["tax_id"].problem, "")

    def test_an_iban_is_checked_by_its_length_and_check_digits(self) -> None:
        self.assertTrue(iban_is_valid("DE02 1203 0000 0000 2020 51"))
        self.assertTrue(iban_is_valid("de02120300000000202051"))
        self.assertFalse(iban_is_valid("DE02 1203 0000 0000 2020 52"))
        self.assertFalse(iban_is_valid("DE02 1203 0000 0000 2020"))
        self.assertFalse(iban_is_valid("not an iban"))


class ConditionalFieldTests(_FormTestCase):
    def test_fields_appear_with_the_answers_they_depend_on(self) -> None:
        save_profile(replace(PROFILE, commercial_register=YES))

        registered = self._states(GEWA1)
        self.assertEqual(registered["in_register"].value, YES)
        # The app has no source for the registered name: it is asked for, not built from the names it has.
        self.assertEqual(
            (registered["registered_name"].status, registered["registered_name"].problem), (MISSING, NEEDED)
        )
        self.assertNotIn("previous_owner", registered)
        self.assertNotIn("craft_card", registered)
        more = self._states(GEWA1, {"reason": "uebernahme", "business_kind": "handwerk", "permit": YES})
        for key in ("previous_owner", "craft_card", "permit_details"):
            self.assertIn(key, more)
        activity = self._states(GEWA2, {"change": NEW_ACTIVITY})
        self.assertIn("new_activity", activity)
        self.assertIn("site_address", activity)
        self.assertNotIn("previous_site_address", activity)
        self.assertNotIn("other_reasons", activity)

    def test_the_vat_id_is_asked_unless_the_small_business_rule_applies(self) -> None:
        save_profile(PROFILE)
        self.assertIn("vat_id", self._states(SUPPLIER))
        save_profile(replace(PROFILE, small_business=YES))
        self.assertNotIn("vat_id", self._states(SUPPLIER))


class OfficialPdfTests(_FormTestCase):
    def _ready(self) -> list[FieldState]:
        save_profile(PROFILE)
        self._registration()
        return evaluate(GEWA2, gather_facts(TODAY), MOVE, confirmed=["new_site_address"])

    def test_an_uploaded_official_pdf_is_filled_in_a_copy_and_stays_as_it_was(self) -> None:
        states = self._ready()
        template = _gewa2_pdf()
        before = bytes(template)

        filled = fill_official_pdf(template, GEWA2, states, reviewed=True)

        self.assertEqual(template, before)
        self.assertEqual(set(_values(template).values()) - {"Off"}, {""})
        self.assertEqual(
            {name: value for name, value in _values(filled.pdf_bytes).items() if name != "f23"},
            {
                "f3": "Beispiel Fahrradwerkstatt",
                "f4": "Beispiel",
                "f5": "Jonas",
                "f15": NEW_ADDRESS,
                "f17": OLD_ADDRESS,
                "f21": "01.01.2027",
            },
        )
        self.assertEqual(len(filled.written), 6)
        # Values the PDF has no field for are named, so they are not lost.
        self.assertIn("Home address", filled.not_found)
        # Boxes are left to the person.
        self.assertNotEqual(_values(filled.pdf_bytes)["f23"], "Yes")

    def test_fields_are_matched_by_their_labels_and_a_pdf_without_fields_gives_nothing_to_fill(self) -> None:
        matched = match_pdf_fields(GEWA2, pdf_form_fields(_gewa2_pdf()))
        self.assertEqual(
            {key: field.label for key, field in matched.items()},
            {
                "trading_name": "3 Name des Geschäfts",
                "last_name": "4 Name",
                "first_names": "5 Vornamen",
                "new_site_address": "15 Betriebsstätte",
                "previous_site_address": "17 Frühere Betriebsstätte",
                "changed_on": "21 Datum der Änderung",
            },
        )
        plain = fill_official_pdf(samples.pdf(["Gewerbe-Ummeldung"]), GEWA2, self._ready(), reviewed=True)
        self.assertEqual(plain.written, [])

    def test_the_elster_questionnaire_is_a_worksheet_and_never_a_pdf(self) -> None:
        self.assertTrue(ELSTER.worksheet_only)
        self.assertFalse(ELSTER.takes_pdf)
        self.assertEqual(
            [form.key for form in FORMS.values() if form.takes_pdf], ["gewa1", "gewa2", "supplier", "claim"]
        )
        save_profile(PROFILE)
        self._add("kontoauszug.pdf", samples.pdf(samples.BANK_LINES))
        entries = {
            "birth_date": "14.03.1988",
            "tax_id": "12345678901",
            "home_address": "Wohnweg 5, 54321 Beispielstadt",
            "revenue_first_year": "18.000 EUR",
            "revenue_next_year": "30.000 EUR",
            "profit_first_year": "9.000 EUR",
            "wants_vat_id": "no",
            "employs_staff": "no",
        }
        states = evaluate(ELSTER, gather_facts(TODAY), entries, confirmed=["iban"])
        self.assertEqual(export_blockers(states, reviewed=True), [])

        sheet = worksheet(ELSTER, states, reviewed=True)
        self.assertIn("Arbeitsblatt zur Vorbereitung. Kein Formular, keine Übermittlung", sheet)
        self.assertIn("Tax identification number (IdNr.): 12345678901", sheet)
        self.assertNotIn("staff_from", _by_key(states))


class AccessTests(_FormTestCase):
    def test_facts_come_only_from_the_open_workspace_and_only_for_its_owner(self) -> None:
        save_profile(PROFILE)
        self._registration()
        self.assertIn("site_address", gather_facts(TODAY))

        # Another workspace of the same account, and Personal: nothing of the business.
        self.workspace_id = None
        self.assertEqual(set(gather_facts(TODAY)), {"today"})
        self.assertEqual(self._states(GEWA1)["last_name"].status, MISSING)
        # Another account has no access to the workspace at all.
        self.user, self.workspace_id = BEN, self.business.workspace_id
        with self.assertRaises(WorkspaceAccessError):
            gather_facts(TODAY)
        self.user, self.workspace_id = ANNA, self.business.workspace_id
        self.assertIn("site_address", gather_facts(TODAY))


def _forms_app() -> None:
    from datetime import date

    from document_assistant.business_forms_ui import render_business_forms_page

    render_business_forms_page(date(2026, 12, 2))


@slow
class FormsPageTests(_FormTestCase):
    def _page(self) -> AppTest:
        app = AppTest.from_function(_forms_app, default_timeout=60).run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def _run(self, app: AppTest) -> AppTest:
        app.run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def test_the_page_asks_for_the_profile_first(self) -> None:
        app = self._page()
        self.assertIn("Set up your business profile first", app.info[0].value)

    def test_a_freiberufler_is_told_that_the_trade_forms_do_not_apply(self) -> None:
        save_profile(replace(PROFILE, business_type=FREELANCE, trade_registered_on="", commercial_register=""))
        app = self._page()

        self.assertIn("According to your profile you are a Freiberufler.", app.warning[0].value)
        self.assertEqual(len(app.text_input), 0)

    def test_the_ummeldung_is_prefilled_reviewed_and_ready_on_the_page(self) -> None:
        save_profile(PROFILE)
        self._registration()
        app = self._page()
        app.selectbox(key="bform_choice").set_value("gewa2")
        self._run(app)
        app.selectbox(key="bform_gewa2_change").set_value(RELOCATION)
        self._run(app)

        labels = [element.label for element in app.text_input]
        self.assertIn("17 Frühere Betriebsstätte · Previous address of the business premises *", labels)
        self.assertEqual(app.text_input(key="bform_gewa2_previous_site_address").value, OLD_ADDRESS)
        self.assertEqual(app.text_input(key="bform_gewa2_last_name").value, "Beispiel")
        captions = " | ".join(caption.value for caption in app.caption)
        self.assertIn("Field numbers and labels as in Anlage 1 und 2 der Gewerbeanzeigeverordnung", captions)
        self.assertIn(f"📄 gewerbeanmeldung.pdf (confirmed document): {OLD_ADDRESS}", captions)
        self.assertIn(f"Business profile: {OLD_ADDRESS} · entered by you, not officially verified", captions)
        warnings = " | ".join(warning.value for warning in app.warning)
        self.assertIn("Fill in these fields:", warnings)
        self.assertIn("Say that you have reviewed the form.", warnings)

        for key, value in MOVE.items():
            if key != "change":
                app.text_input(key=f"bform_gewa2_{key}").set_value(value)
        self._run(app)
        text = " | ".join(element.value for element in app.markdown)
        self.assertIn(":orange[**Awaiting confirmation**]", text)
        self.assertIn("Confirm these values: New address of the business premises.", [w.value for w in app.warning])
        app.checkbox(key="bform_ok_gewa2_new_site_address").check()
        app.checkbox(key="bform_reviewed_gewa2").check()
        self._run(app)

        self.assertEqual([warning.value for warning in app.warning], [])
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(
            (metrics["Missing"], metrics["Conflicting"], metrics["Awaiting confirmation"]), ("0", "0", "0")
        )


class RegistrationRuleTests(unittest.TestCase):
    def test_of_two_registration_documents_the_newer_one_gives_the_value(self) -> None:
        old = Candidate("Hafenstraße 1, 20457 Hamburg", "gewerbeanmeldung.pdf", "a")
        new = Candidate("Ringstraße 9, 20095 Hamburg", "gewerbeummeldung.pdf", "b")
        invoice = Candidate("Ringstraße 9, 20095 Hamburg", "rechnung.pdf", "c")
        facts = newest_registration({"address": [old, new, invoice]}, {"a": "2023-05-02", "b": "2026-03-01"})
        # The older address is replaced, not a contradiction; other documents keep their values.
        self.assertEqual(facts["address"], [new, invoice])

    def test_a_confirmed_document_or_a_single_registration_is_kept(self) -> None:
        old = Candidate("Hafenstraße 1, 20457 Hamburg", "gewerbeanmeldung.pdf", "a", confirmed=True)
        new = Candidate("Ringstraße 9, 20095 Hamburg", "gewerbeummeldung.pdf", "b")
        self.assertEqual(
            newest_registration({"address": [old, new]}, {"a": "2023-05-02", "b": "2026-03-01"})["address"],
            [old, new],
        )
        alone = Candidate("Ringstraße 9, 20095 Hamburg", "gewerbeummeldung.pdf", "b")
        self.assertEqual(newest_registration({"address": [alone]}, {"b": "2026-03-01"})["address"], [alone])

    def test_an_unknown_commercial_register_answer_fills_nothing(self) -> None:
        facts = profile_facts(replace(PROFILE, commercial_register=UNKNOWN), date(2026, 12, 1))
        self.assertNotIn("commercial_register", facts)
        registered = profile_facts(replace(PROFILE, commercial_register=YES), date(2026, 12, 1))
        self.assertEqual(registered["commercial_register"][0].value, YES)


if __name__ == "__main__":
    unittest.main()
