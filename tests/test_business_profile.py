"""The business profile: its entries, checks, history, documents, and where it stays."""

import io
import json
import tempfile
import unittest
import zipfile
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from unittest import mock

import database_key  # noqa: F401  (a key for the temporary test databases)
from speed import slow
from streamlit.testing.v1 import AppTest

from document_assistant import database, document_store
from document_assistant.account_data import export_account
from document_assistant.business_profile import (
    ANSWERS,
    BAD_DATE,
    BAD_EMAIL,
    BAD_EMPLOYEES,
    BAD_PHONE,
    BAD_POSTAL_CODE,
    BAD_TAX_NUMBER,
    BAD_VAT_ID,
    BUSINESS_TYPES,
    CHOOSE,
    FIELDS,
    FREELANCE,
    LEGAL_FORM,
    NEEDED,
    NO,
    TOO_LONG,
    TRADE,
    UNKNOWN,
    VAT_ID_TYPO,
    BusinessProfile,
    ProfileError,
    ProfileLinkError,
    changed_fields,
    fictional_profile,
    fields_for,
    link_document,
    linked_documents,
    load_profile,
    model_context,
    normalized,
    profile_history,
    save_profile,
    sensitive_values,
    unlink_document,
    validate,
    vat_id_check_digit_fits,
)
from document_assistant.document_store import (
    SCHEMA_VERSION,
    _add_workspace_settings,
    _create_tables,
    delete_document,
    list_documents,
    save_document,
    set_user_id_provider,
    set_workspace_provider,
    user_database_path,
    workspace_database_path,
)
from document_assistant.schema_rollback import rollback_database, schema_version
from document_assistant.workspaces import create_business_workspace

ANNA = "issuer|anna"
BEN = "issuer|ben"

# A fictional Einzelunternehmen of a Gewerbetreibende: every entry filled in.
TRADE_PROFILE = BusinessProfile(
    owner_name="Jonas Beispiel",
    business_name="Beispiel Fahrradwerkstatt",
    street="Musterweg 3",
    postal_code="54321",
    city="Beispielstadt",
    activity="Bicycle repair and sales",
    business_type=TRADE,
    start_date="2023-05-02",
    small_business=NO,
    vat_id="DE123456788",
    tax_number="000/000/00000",
    email="werkstatt@beispiel-fahrrad.example",
    phone="030 23125 027",
    employees=2,
    trade_registered_on="2023-04-20",
    commercial_register=NO,
    fictional=True,
)


def _add_business_document(filename: str, lines: list[str], profile: BusinessProfile | None = None) -> str:
    """Upload a sample business document to the open workspace, as the Inbox does."""
    from business_samples import pdf

    from document_assistant.business_intake import add_to_inbox

    return add_to_inbox(filename, pdf(lines), profile).document.document_id


class _ProfileTestCase(unittest.TestCase):
    """Anna, signed in, in a business workspace of her own."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        patcher = mock.patch.object(document_store, "USERS_DIRECTORY", Path(directory.name) / "users")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.user: str | None = ANNA
        self.workspace_id: str | None = None
        set_user_id_provider(lambda: self.user)
        set_workspace_provider(lambda: self.workspace_id)
        self.addCleanup(set_user_id_provider, None)
        self.addCleanup(set_workspace_provider, None)
        self.business = create_business_workspace(ANNA, "Beispiel Übersetzungen")
        self.workspace_id = self.business.workspace_id


class ValidationTests(unittest.TestCase):
    def test_the_fictional_profiles_are_well_formed(self) -> None:
        self.assertEqual(validate(fictional_profile()), {})
        self.assertEqual(validate(TRADE_PROFILE), {})
        self.assertTrue(fictional_profile().fictional)

    def test_each_type_of_business_has_its_own_entries(self) -> None:
        trade = {field.name for field in fields_for(TRADE)}
        freelance = {field.name for field in fields_for(FREELANCE)}

        self.assertEqual(trade - freelance, {"trade_registered_on", "commercial_register"})
        self.assertEqual(freelance - trade, {"professional_chamber"})
        # What the task asks for is asked of both.
        for name in (
            "owner_name",
            "business_name",
            "street",
            "postal_code",
            "city",
            "activity",
            "business_type",
            "start_date",
            "small_business",
            "vat_id",
            "tax_number",
            "email",
            "phone",
            "employees",
        ):
            self.assertIn(name, trade & freelance)

    def test_entries_of_the_other_type_are_not_kept(self) -> None:
        became_freelance = normalized(
            replace(TRADE_PROFILE, business_type=FREELANCE, professional_chamber="Beispielkammer")
        )
        self.assertEqual(became_freelance.trade_registered_on, "")
        self.assertEqual(became_freelance.commercial_register, "")
        self.assertEqual(became_freelance.professional_chamber, "Beispielkammer")

        became_trade = normalized(replace(became_freelance, business_type=TRADE))
        self.assertEqual(became_trade.professional_chamber, "")
        self.assertEqual(became_trade.commercial_register, UNKNOWN)

    def test_legal_form_type_and_vat_arrangement_do_not_depend_on_each_other(self) -> None:
        for business_type in BUSINESS_TYPES:
            for small_business in ANSWERS:
                with self.subTest(business_type=business_type, small_business=small_business):
                    profile = normalized(
                        replace(TRADE_PROFILE, business_type=business_type, small_business=small_business)
                    )
                    self.assertEqual(validate(profile), {})
                    # Neither entry was changed to fit the other.
                    self.assertEqual(profile.legal_form, LEGAL_FORM)
                    self.assertEqual(profile.business_type, business_type)
                    self.assertEqual(profile.small_business, small_business)
                    # A VAT ID is kept whatever the VAT arrangement.
                    self.assertEqual(profile.vat_id, "DE123456788")

    def test_each_entry_is_checked_by_itself(self) -> None:
        cases = [
            ("owner_name", "", NEEDED),
            ("owner_name", "x" * 121, TOO_LONG),
            ("street", "  ", NEEDED),
            ("city", "", NEEDED),
            ("activity", "", NEEDED),
            ("postal_code", "", NEEDED),
            ("postal_code", "1234", BAD_POSTAL_CODE),
            ("postal_code", "D-12345", BAD_POSTAL_CODE),
            ("business_type", "", CHOOSE),
            ("business_type", "gmbh", CHOOSE),
            ("legal_form", "gmbh", CHOOSE),
            ("small_business", "", CHOOSE),
            ("small_business", "maybe", CHOOSE),
            ("commercial_register", "maybe", CHOOSE),
            ("start_date", "31.12.2023", BAD_DATE),
            ("start_date", "2023-02-30", BAD_DATE),
            ("start_date", "1850-01-01", BAD_DATE),
            ("trade_registered_on", "soon", BAD_DATE),
            ("vat_id", "123456788", BAD_VAT_ID),
            ("vat_id", "ATU12345678", BAD_VAT_ID),
            ("vat_id", "DE12345678", BAD_VAT_ID),
            ("vat_id", "DE123456789", VAT_ID_TYPO),
            ("tax_number", "12/345", BAD_TAX_NUMBER),
            ("tax_number", "12/345/6789A", BAD_TAX_NUMBER),
            ("email", "werkstatt", BAD_EMAIL),
            ("email", "a@b", BAD_EMAIL),
            ("email", "a b@example.org", BAD_EMAIL),
            ("phone", "12345", BAD_PHONE),
            ("phone", "call me", BAD_PHONE),
            ("employees", None, NEEDED),
            ("employees", -1, BAD_EMPLOYEES),
            ("employees", 6, BAD_EMPLOYEES),
            ("employees", 1.5, BAD_EMPLOYEES),
            ("employees", True, BAD_EMPLOYEES),
        ]
        for name, value, problem in cases:
            with self.subTest(name=name, value=value):
                # Only the entry that is wrong is reported.
                self.assertEqual(validate(replace(TRADE_PROFILE, **{name: value})), {name: problem})

    def test_optional_and_unknown_entries_may_stay_open(self) -> None:
        bare = BusinessProfile(
            owner_name="Mara Beispiel",
            street="Musterstraße 12",
            postal_code="12345",
            city="Musterstadt",
            activity="Translations",
            business_type=FREELANCE,
            small_business=UNKNOWN,
            employees=0,
        )
        self.assertEqual(validate(bare), {})
        optional = {field.name for field in FIELDS if not field.required}
        self.assertEqual(
            optional,
            {
                "business_name",
                "start_date",
                "vat_id",
                "tax_number",
                "email",
                "phone",
                "trade_registered_on",
                "commercial_register",
                "professional_chamber",
            },
        )

    def test_numbers_are_accepted_as_people_write_them(self) -> None:
        for tax_number in ("21/815/08150", "181/815/08155", "2181508150", "1121081508150"):
            with self.subTest(tax_number=tax_number):
                self.assertEqual(validate(replace(TRADE_PROFILE, tax_number=tax_number)), {})
        tidy = normalized(
            replace(
                TRADE_PROFILE,
                vat_id=" de 123 456 788 ",
                email=" Werkstatt@Beispiel-Fahrrad.EXAMPLE ",
                city=" Beispiel   stadt ",
            )
        )
        self.assertEqual(tidy.vat_id, "DE123456788")
        self.assertEqual(tidy.email, "werkstatt@beispiel-fahrrad.example")
        self.assertEqual(tidy.city, "Beispiel stadt")
        for phone in ("+49 30 23125 027", "(030) 23125-027", "030/23125027"):
            with self.subTest(phone=phone):
                self.assertEqual(validate(replace(TRADE_PROFILE, phone=phone)), {})

    def test_the_check_digit_of_a_vat_id(self) -> None:
        self.assertTrue(vat_id_check_digit_fits("DE136695976"))
        self.assertTrue(vat_id_check_digit_fits("DE123456788"))
        for last in "012345789":
            self.assertFalse(vat_id_check_digit_fits("DE13669597" + last))


class ProfileStoreTests(_ProfileTestCase):
    def test_a_fictional_einzelunternehmen_is_saved_with_every_entry(self) -> None:
        self.assertIsNone(load_profile())

        self.assertTrue(save_profile(fictional_profile()))

        saved = load_profile()
        self.assertEqual(
            asdict(saved),
            {
                "owner_name": "Mara Beispiel",
                "business_name": "Beispiel Übersetzungen",
                "street": "Musterstraße 12",
                "postal_code": "12345",
                "city": "Musterstadt",
                "activity": "Translations (English and German)",
                "legal_form": "einzelunternehmen",
                "business_type": "freelance",
                "start_date": "2024-03-01",
                "small_business": "yes",
                "vat_id": "DE123456788",
                "tax_number": "00/000/00000",
                "email": "kontakt@beispiel-uebersetzungen.example",
                "phone": "030 23125 014",
                "employees": 0,
                "trade_registered_on": "",
                "commercial_register": "",
                "professional_chamber": "",
                "fictional": True,
            },
        )

    def test_a_trade_keeps_its_own_entries(self) -> None:
        save_profile(TRADE_PROFILE)

        self.assertEqual(load_profile(), TRADE_PROFILE)

    def test_the_profile_is_encrypted_on_disk(self) -> None:
        save_profile(fictional_profile())
        path = workspace_database_path(ANNA, self.business.workspace_id)

        raw = path.read_bytes()
        self.assertFalse(database.is_plaintext(path))
        for value in sensitive_values(fictional_profile()):
            self.assertNotIn(value.encode("utf-8"), raw)

    def test_a_profile_that_is_not_well_formed_is_not_saved(self) -> None:
        with self.assertRaises(ProfileError) as error:
            save_profile(replace(fictional_profile(), postal_code="123", email="nobody"))

        self.assertEqual(error.exception.problems, {"postal_code": BAD_POSTAL_CODE, "email": BAD_EMAIL})
        self.assertIsNone(load_profile())
        self.assertEqual(profile_history(), [])

    def test_every_change_is_a_version_and_the_earlier_ones_stay(self) -> None:
        first = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
        save_profile(fictional_profile(), now=first)
        # Saving the same again adds nothing.
        self.assertFalse(save_profile(fictional_profile()))

        edited = replace(fictional_profile(), small_business=NO, phone="", employees=1)
        self.assertTrue(save_profile(edited, now=datetime(2027, 1, 15, 9, 0, tzinfo=UTC)))

        history = profile_history()
        self.assertEqual([version.version for version in history], [1, 2])
        self.assertEqual(history[0].saved_at, "2026-12-01T09:00:00+00:00")
        self.assertEqual(history[0].profile, fictional_profile())
        self.assertEqual(history[1].profile, edited)
        self.assertEqual(load_profile(), edited)
        self.assertEqual(
            changed_fields(history[0].profile, history[1].profile),
            ["small_business", "phone", "employees"],
        )
        self.assertIn("owner_name", changed_fields(None, history[0].profile))
        self.assertNotIn("professional_chamber", changed_fields(None, history[0].profile))

    def test_what_a_model_may_be_told_names_nobody_and_claims_nothing(self) -> None:
        context = model_context(TRADE_PROFILE)

        for value in sensitive_values(TRADE_PROFILE):
            self.assertNotIn(value, context)
        self.assertEqual(len(sensitive_values(TRADE_PROFILE)), 9)
        self.assertIn("entered by the user; not officially verified", context)
        self.assertIn("Legal form: Einzelunternehmen", context)
        self.assertIn("Type of business: Gewerbetreibender", context)
        self.assertIn("Kleinunternehmerregelung (§ 19 UStG): does not apply", context)
        self.assertIn("Employees: 2", context)
        self.assertIn("fictional example", context)
        self.assertIn("not known", model_context(replace(TRADE_PROFILE, small_business=UNKNOWN)))


class SupportingDocumentTests(_ProfileTestCase):
    def setUp(self) -> None:
        super().setUp()
        save_profile(TRADE_PROFILE)
        save_document("doc-trade", "gewerbeanmeldung.pdf", "Other", "Trade registration", b"%PDF-trade")

    def test_an_entry_is_linked_to_a_saved_document_of_the_workspace(self) -> None:
        link_document("business_type", "doc-trade")
        link_document("business_type", "doc-trade")
        link_document("trade_registered_on", "doc-trade")

        linked = linked_documents()
        self.assertEqual(sorted(linked), ["business_type", "trade_registered_on"])
        self.assertEqual([record.filename for record in linked["business_type"]], ["gewerbeanmeldung.pdf"])

        unlink_document("business_type", "doc-trade")
        self.assertEqual(sorted(linked_documents()), ["trade_registered_on"])

    def test_only_entries_and_documents_that_exist_here_can_be_linked(self) -> None:
        with self.assertRaises(ProfileLinkError):
            link_document("password", "doc-trade")
        with self.assertRaises(ProfileLinkError):
            link_document("business_type", "doc-nowhere")
        # A letter of the Personal workspace is not a document of this one.
        self.workspace_id = None
        save_document("doc-private", "private.pdf", "Other", "Private", b"%PDF-private")
        self.workspace_id = self.business.workspace_id
        with self.assertRaises(ProfileLinkError):
            link_document("owner_name", "doc-private")
        self.assertEqual(linked_documents(), {})

    def test_a_link_to_a_deleted_document_is_no_longer_shown(self) -> None:
        link_document("business_type", "doc-trade")

        delete_document("doc-trade")

        self.assertEqual(linked_documents(), {})


class SeparationTests(_ProfileTestCase):
    def test_the_profile_is_in_its_workspace_and_nowhere_else(self) -> None:
        save_profile(fictional_profile())
        other = create_business_workspace(ANNA, "Zweites Geschäft")
        bens = create_business_workspace(BEN, "Bens Laden")

        self.workspace_id = None
        self.assertIsNone(load_profile())
        self.assertEqual(profile_history(), [])
        self.workspace_id = other.workspace_id
        self.assertIsNone(load_profile())
        self.user, self.workspace_id = BEN, bens.workspace_id
        self.assertIsNone(load_profile())
        self.workspace_id = None
        self.assertIsNone(load_profile())
        # Ben's session claiming Anna's workspace reads nothing.
        self.workspace_id = self.business.workspace_id
        with self.assertRaises(document_store.WorkspaceAccessError):
            load_profile()
        with self.assertRaises(document_store.WorkspaceAccessError):
            save_profile(TRADE_PROFILE)

        self.user = ANNA
        self.assertEqual(load_profile(), fictional_profile())

    def test_each_workspace_has_a_profile_of_its_own(self) -> None:
        save_profile(fictional_profile())
        other = create_business_workspace(ANNA, "Fahrradwerkstatt")
        self.workspace_id = other.workspace_id
        save_profile(TRADE_PROFILE)

        self.assertEqual(load_profile(), TRADE_PROFILE)
        self.workspace_id = self.business.workspace_id
        self.assertEqual(load_profile(), fictional_profile())
        self.assertEqual(len(profile_history()), 1)

    def test_the_download_holds_the_profile_in_its_workspace_only(self) -> None:
        save_profile(fictional_profile())

        archive = zipfile.ZipFile(io.BytesIO(export_account()))

        folder = "business-Beispiel Übersetzungen"
        versions = json.loads(archive.read(f"{folder}/database/business_profile_versions.json"))
        self.assertEqual(json.loads(versions[0]["profile_json"])["owner_name"], "Mara Beispiel")
        self.assertEqual(json.loads(archive.read("database/business_profile_versions.json")), [])

    def test_the_documents_of_the_workspace_give_the_entries_with_their_source(self) -> None:
        import business_samples as samples

        from document_assistant.business_profile_ui import FoundValue, found_values

        # Uploaded while the profile was saved, so the app knows which invoices are the business's own.
        for filename, lines in (
            ("gewerbeanmeldung.pdf", samples.REGISTRATION_LINES),
            ("finanzamt.pdf", samples.TAX_OFFICE_LINES),
            ("kundenrechnung.pdf", samples.CUSTOMER_INVOICE_LINES),
            ("radteile.pdf", samples.SUPPLIER_INVOICE_LINES),
        ):
            _add_business_document(filename, lines, samples.PROFILE)

        self.assertEqual(
            found_values(),
            {
                "business_type": FoundValue(TRADE, "gewerbeanmeldung.pdf"),
                "owner_name": FoundValue("Jonas Beispiel", "gewerbeanmeldung.pdf"),
                "business_name": FoundValue("Beispiel Fahrradwerkstatt", "kundenrechnung.pdf"),
                "street": FoundValue("Musterweg 3", "gewerbeanmeldung.pdf"),
                "postal_code": FoundValue("54321", "gewerbeanmeldung.pdf"),
                "city": FoundValue("Beispielstadt", "gewerbeanmeldung.pdf"),
                "activity": FoundValue("Reparatur und Verkauf von Fahrrädern", "gewerbeanmeldung.pdf"),
                "start_date": FoundValue("02.05.2023", "gewerbeanmeldung.pdf"),
                # The tax office's number, also on the customer invoice, the newest document.
                "tax_number": FoundValue("000/000/00000", "kundenrechnung.pdf"),
                # The customer invoice shows 19 % VAT.
                "small_business": FoundValue(NO, "kundenrechnung.pdf"),
            },
        )
        # The supplier's VAT ID is on an incoming invoice: not the business's own.
        self.assertNotIn("vat_id", found_values())
        # Reading saved nothing.
        self.assertIsNone(load_profile())

    def test_the_gewa1_form_and_a_later_change_of_address_are_read(self) -> None:
        from document_assistant.business_profile_ui import FoundValue, found_values

        office = ["Stadt Musterbach - Gewerbeamt", "Stadt Musterbach - Gewerbeamt · Rathausplatz 1 · 00761 Musterbach"]
        to_anna = ["", "Frau Anna Weber", "Lindenstraße 8", "00761 Musterbach", ""]
        # The form puts each value on the line below its numbered field.
        _add_business_document(
            "Gewerbeanmeldung_GewA1.pdf",
            [
                *office,
                *to_anna,
                "Gewerbeanmeldung (Vordruck GewA 1) - Empfangsbescheinigung",
                "1 Name:",
                "Weber",
                "2 Vorname:",
                "Anna",
                "7 Telefon:",
                "0171 3920061",
                "8 E-Mail:",
                "kontakt@kreativstudio.example",
                "10 Betriebsbezeichnung:",
                "Muster Kreativstudio",
                "11 Anschrift der Betriebsstätte:",
                "Lindenstraße 8, 00761 Musterbach",
                "13 Angemeldete Tätigkeit:",
                "Henna-Körperkunst (Mehndi), kreative Dienstleistungen",
                "(Workshops, Gestaltung)",
                "14 Beginn der angemeldeten Tätigkeit:",
                "15.01.2024",
                "20 Handwerksrolle / Handelsregister:",
                "nicht eingetragen",
                "Eingang der Anmeldung:",
                "10.01.2024",
                # The office's own phone, in its letterhead.
                "Telefon",
                "030 23125 761",
            ],
        )
        _add_business_document(
            "Gewerbeummeldung_Adressaenderung.pdf",
            [
                *office,
                *to_anna,
                "Gewerbeummeldung (Vordruck GewA 2) - Empfangsbescheinigung",
                "Ihre Gewerbeummeldung ist am 04.03.2025 beim Gewerbeamt eingegangen.",
                "Bisherige Anschrift der Betriebsstätte:",
                "Lindenstraße 8, 00761 Musterbach",
                "Neue Anschrift der Betriebsstätte:",
                "Gartenstraße 23, 00761 Musterbach",
                "Angemeldete Tätigkeit:",
                "unverändert: Henna-Körperkunst (Mehndi), kreative Dienstleistungen",
                "(Workshops, Gestaltung)",
            ],
        )
        # A blank form to fill in states nothing.
        _add_business_document(
            "Gewerbeummeldung_GewA2_blanko.pdf",
            [
                *office,
                "Gewerbeummeldung GewA 2 (blanko)",
                "Betriebsbezeichnung:",
                "____________",
                "Neue Anschrift der Betriebsstätte:",
                "............",
            ],
        )
        _add_business_document(
            "Mitteilung_Steuernummer.pdf",
            [
                "Finanzamt Musterbach",
                "Finanzamt Musterbach · Am Finanzpark 4 · 00762 Musterbach",
                *to_anna,
                "Mitteilung über die Vergabe der Steuernummer",
                "Steuernummer:",
                "99999/00427 (Testwert)",
                "Datum: 12.02.2024",
            ],
        )

        found = found_values()

        self.assertEqual(
            {name: value.value for name, value in found.items()},
            {
                "business_type": TRADE,
                "owner_name": "Anna Weber",
                "business_name": "Muster Kreativstudio",
                # From the change of address, which is newer.
                "street": "Gartenstraße 23",
                "postal_code": "00761",
                "city": "Musterbach",
                "activity": "Henna-Körperkunst (Mehndi), kreative Dienstleistungen (Workshops, Gestaltung)",
                "start_date": "15.01.2024",
                "trade_registered_on": "10.01.2024",
                "commercial_register": NO,
                "tax_number": "99999/00427",
                "email": "kontakt@kreativstudio.example",
                "phone": "0171 3920061",
            },
        )
        self.assertEqual(found["street"], FoundValue("Gartenstraße 23", "Gewerbeummeldung_Adressaenderung.pdf"))
        self.assertEqual(found["phone"].source, "Gewerbeanmeldung_GewA1.pdf")

    def test_invoices_whose_direction_is_not_known_are_not_used(self) -> None:
        import business_samples as samples

        from document_assistant.business_profile_ui import found_values

        # File names that do not say the direction either.
        _add_business_document("rechnung-flink.pdf", samples.CUSTOMER_INVOICE_LINES)
        _add_business_document("radteile.pdf", samples.SUPPLIER_INVOICE_LINES)

        self.assertEqual(found_values(), {})

    def test_the_letters_of_the_personal_workspace_are_not_read(self) -> None:
        import business_samples as samples

        from document_assistant.business_profile_ui import found_values

        self.workspace_id = None
        _add_business_document("gewerbeanmeldung.pdf", samples.REGISTRATION_LINES)
        self.workspace_id = self.business.workspace_id

        self.assertEqual(found_values(), {})

class MigrationTests(_ProfileTestCase):
    def test_a_database_of_the_version_before_gets_the_tables_and_keeps_its_data(self) -> None:
        self.user, self.workspace_id = BEN, None
        with mock.patch.object(document_store, "_MIGRATIONS", (_create_tables, _add_workspace_settings)):
            save_document("doc-old", "old.pdf", "Tax", "From before", b"%PDF-old")
        self.assertEqual(schema_version(user_database_path(BEN)), 2)

        self.assertIsNone(load_profile())

        self.assertEqual(schema_version(user_database_path(BEN)), SCHEMA_VERSION)
        self.assertEqual([document.filename for document in list_documents()], ["old.pdf"])

    def test_going_back_drops_empty_tables_and_refuses_to_drop_a_profile(self) -> None:
        self.workspace_id = None
        save_document("doc-1", "a.pdf", "Other", "Summary", b"%PDF-1")
        personal = user_database_path(ANNA)

        self.assertEqual(rollback_database(personal, 2), SCHEMA_VERSION)
        self.assertEqual(schema_version(personal), 2)
        self.assertEqual([document.filename for document in list_documents()], ["a.pdf"])

        self.workspace_id = self.business.workspace_id
        save_profile(fictional_profile())
        business = workspace_database_path(ANNA, self.business.workspace_id)
        with self.assertRaises(database.Error):
            rollback_database(business, 1)
        self.assertEqual(schema_version(business), SCHEMA_VERSION)
        self.assertEqual(load_profile(), fictional_profile())


def _profile_app(user_id: str = "issuer|anna") -> None:
    from document_assistant.business_profile_ui import render_business_profile_page

    render_business_profile_page(user_id)


def _profile_and_inbox_app(user_id: str = "issuer|anna") -> None:
    from document_assistant.business_home_ui import render_profile_and_inbox

    render_profile_and_inbox(user_id, lambda: None, "test-model")


def _dashboard_app() -> None:
    from document_assistant.business_dashboard_ui import render_business_dashboard
    from document_assistant.workspace_ui import open_workspace

    render_business_dashboard(open_workspace("issuer|anna"), "issuer|anna")


@slow
class ProfilePageTests(_ProfileTestCase):
    def _run(self, app: AppTest) -> AppTest:
        app.run()
        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertEqual(len(app.warning), 0, [warning.value for warning in app.warning])
        return app

    def _page(self, user_id: str = ANNA) -> AppTest:
        return self._run(AppTest.from_function(_profile_app, args=(user_id,), default_timeout=30))

    def _labels(self, app: AppTest) -> list[str]:
        return [element.label for element in [*app.text_input, *app.radio, *app.date_input, *app.number_input]]

    def _click(self, app: AppTest, label: str) -> AppTest:
        next(button for button in app.button if button.label == label).click()
        return self._run(app)

    def _captions(self, app: AppTest) -> str:
        return " | ".join(caption.value for caption in app.caption)

    def test_the_profile_and_the_inbox_are_one_page_that_opens_on_the_profile_until_one_is_saved(self) -> None:
        app = self._run(AppTest.from_function(_profile_and_inbox_app, default_timeout=30))

        self.assertEqual([title.value for title in app.title], ["Profile & inbox"])
        self.assertEqual([tab.label for tab in app.tabs], ["Inbox", "Business profile"])
        # Only the open tab is drawn: the profile form, not the inbox.
        self.assertIn("Type of business", self._labels(app))
        self.assertNotIn("The inbox is empty.", self._captions(app))

        save_profile(fictional_profile())
        app = self._run(AppTest.from_function(_profile_and_inbox_app, default_timeout=30))

        self.assertIn("The inbox is empty.", self._captions(app))
        self.assertNotIn("Type of business", self._labels(app))

    def test_only_the_entries_of_the_chosen_type_are_asked(self) -> None:
        app = self._page()
        self.assertEqual(self._labels(app), ["Legal form", "Type of business"])
        self.assertNotIn("Save business profile", [button.label for button in app.button])

        app.radio(key="profile_business_type").set_value(TRADE)
        labels = self._labels(self._run(app))
        self.assertIn("Trade registered on (Gewerbeanmeldung) (optional)", labels)
        self.assertIn("Entered in the commercial register (e. K.) (optional)", labels)
        self.assertNotIn("Professional chamber (optional)", labels)

        app.radio(key="profile_business_type").set_value(FREELANCE)
        labels = self._labels(self._run(app))
        self.assertIn("Professional chamber (optional)", labels)
        self.assertFalse([label for label in labels if "Gewerbeanmeldung" in label or "e. K." in label])
        # Needed entries carry no mark; the others say that they are optional.
        self.assertIn("Owner's full name", labels)
        self.assertIn("VAT ID (USt-IdNr.) (optional)", labels)
        self.assertIn("Business start date (optional)", labels)
        self.assertEqual(list(app.radio(key="profile_small_business").options), ["Yes", "No", "I don't know"])
        self.assertIsNone(app.radio(key="profile_small_business").value)

    def test_what_is_wrong_is_said_at_the_entry_and_nothing_is_saved(self) -> None:
        app = self._page()
        app.radio(key="profile_business_type").set_value(FREELANCE)
        self._run(app)
        app.text_input(key="profile_postal_code").set_value("123")
        app.text_input(key="profile_vat_id").set_value("DE123456789")

        app = self._click(app, "Save business profile")

        self.assertEqual(app.error[0].value, "Check the marked entries.")
        captions = self._captions(app)
        for problem in (NEEDED, CHOOSE, BAD_POSTAL_CODE, VAT_ID_TYPO):
            self.assertIn(problem, captions)
        self.assertIsNone(load_profile())
        # What was typed is still there to be corrected.
        self.assertEqual(app.text_input(key="profile_postal_code").value, "123")

    def test_a_fictional_company_is_offered_in_the_demo_only(self) -> None:
        self.assertNotIn("Fill in a fictional example", [button.label for button in self._page().button])

        demo = document_store.DEMO_USER_ID
        self.user = demo
        self.workspace_id = create_business_workspace(demo, "Demo").workspace_id
        app = self._page(demo)
        # The demo account is shared: it offers no personal data, only the
        # documents of its own business workspace.
        self.assertEqual([expander.label for expander in app.expander], ["Use data from my business documents"])

        app = self._click(app, "Fill in a fictional example")
        self.assertIn("fictional example profile", app.info[0].value)
        self.assertIsNone(load_profile())

        app = self._click(app, "Save business profile")

        self.assertEqual(app.success[0].value, "Business profile saved.")
        self.assertEqual(load_profile(), fictional_profile())

    def test_the_form_is_filled_from_the_business_documents_only_when_asked_for(self) -> None:
        import business_samples as samples

        _add_business_document("gewerbeanmeldung.pdf", samples.REGISTRATION_LINES)
        _add_business_document("finanzamt.pdf", samples.TAX_OFFICE_LINES)
        with mock.patch(
            "document_assistant.business_profile_ui.found_values",
            wraps=__import__("document_assistant.business_profile_ui", fromlist=["x"]).found_values,
        ) as looked_up:
            app = self._page()
            app.radio(key="profile_business_type").set_value(TRADE)
            self._run(app)
            app.text_input(key="profile_city").set_value("Musterhausen")
            self._run(app)
            # Nothing was read, and nothing filled in.
            looked_up.assert_not_called()
            self.assertEqual(app.text_input(key="profile_owner_name").value, "")

            app = self._click(app, "Fill in from my business documents")
            looked_up.assert_called_once()

        self.assertEqual(app.text_input(key="profile_owner_name").value, "Jonas Beispiel")
        self.assertEqual(app.text_input(key="profile_street").value, "Musterweg 3")
        self.assertEqual(app.text_input(key="profile_postal_code").value, "54321")
        self.assertEqual(app.text_input(key="profile_activity").value, "Reparatur und Verkauf von Fahrrädern")
        self.assertEqual(f"{app.date_input(key='profile_start_date').value:%Y-%m-%d}", "2023-05-02")
        self.assertEqual(app.text_input(key="profile_tax_number").value, "000/000/00000")
        # What was entered before is kept; nothing is read for e-mail and phone.
        self.assertEqual(app.text_input(key="profile_city").value, "Musterhausen")
        self.assertEqual(app.text_input(key="profile_email").value, "")
        notice = app.info[0].value
        self.assertIn("Filled in from your business documents: Owner's full name (gewerbeanmeldung.pdf); ", notice)
        self.assertIn("Tax number (Steuernummer) (finanzamt.pdf).", notice)
        self.assertIn("Kept what you had entered: City.", notice)
        # Filling in is not saving.
        self.assertIsNone(load_profile())

    def test_a_workspace_without_such_documents_says_so(self) -> None:
        app = self._page()

        app = self._click(app, "Fill in from my business documents")

        self.assertIn("Nothing for the profile was found", app.info[0].value)
        self.assertIsNone(load_profile())

    def test_the_profile_is_edited_and_its_history_and_documents_are_shown(self) -> None:
        save_profile(TRADE_PROFILE)
        save_document("doc-trade", "gewerbeanmeldung.pdf", "Other", "Trade registration", b"%PDF-trade")
        app = self._page()
        self.assertEqual(app.text_input(key="profile_owner_name").value, "Jonas Beispiel")
        self.assertEqual(app.number_input(key="profile_employees").value, 2)
        self.assertEqual(f"{app.date_input(key='profile_start_date').value:%Y-%m-%d}", "2023-05-02")

        app.number_input(key="profile_employees").set_value(3)
        app.radio(key="profile_small_business").set_value(UNKNOWN)
        app = self._click(app, "Save business profile")

        self.assertEqual(load_profile(), replace(TRADE_PROFILE, employees=3, small_business=UNKNOWN))
        self.assertEqual(len(profile_history()), 2)
        captions = self._captions(app)
        self.assertIn("Number of employees: 2 → 3", captions)
        self.assertIn("No → I don't know", captions)

        app = self._click(app, "Save business profile")
        self.assertEqual(app.success[0].value, "Nothing has changed.")
        self.assertEqual(len(profile_history()), 2)

        app.selectbox(key="profile_link_field").select("business_type")
        app = self._click(app, "Link document")
        self.assertEqual(sorted(linked_documents()), ["business_type"])
        self.assertIn("gewerbeanmeldung.pdf", " ".join(element.value for element in app.markdown))
        app = self._click(app, "Remove link")
        self.assertEqual(linked_documents(), {})

    def test_the_page_says_that_nothing_is_verified(self) -> None:
        self.assertIn("does not check it with any authority", self._captions(self._page()))

    def test_the_dashboard_asks_for_the_profile_first(self) -> None:
        from document_assistant.workspace_ui import session_workspace_id
        from document_assistant.workspaces import remember_open_workspace

        remember_open_workspace(ANNA, self.business.workspace_id)
        set_workspace_provider(lambda: session_workspace_id(ANNA))
        app = self._run(AppTest.from_function(_dashboard_app, default_timeout=30))
        self.assertEqual(app.subheader[0].value, "Set up your business profile")
        self.assertEqual(len(app.metric), 0)

        self.workspace_id = self.business.workspace_id
        save_profile(TRADE_PROFILE, workspace_database_path(ANNA, self.business.workspace_id))
        app = self._run(AppTest.from_function(_dashboard_app, default_timeout=30))

        self.assertEqual(len(app.metric), 3)
        self.assertIn("Gewerbetreibender", app.markdown[0].value)
        self.assertIn("§ 19 UStG): No", app.markdown[0].value)


if __name__ == "__main__":
    unittest.main()
