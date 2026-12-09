"""Business documents: reading every format, classifying, keeping originals, staying apart."""

import io
import tempfile
import unittest
import zipfile
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from unittest import mock

import business_samples as samples
import database_key  # noqa: F401  (a key for the temporary test databases)
from speed import slow
from streamlit.testing.v1 import AppTest
from test_document_search import RecordingEmbeddings

from document_assistant import business_intake, database, document_store
from document_assistant.account_data import export_account
from document_assistant.business_classifier import (
    INVOICE,
    classify_text,
    find_amounts,
    find_dates,
    find_direction,
    find_parties,
    find_references,
)
from document_assistant.business_documents import (
    AUTOMATIC,
    BANK,
    CATEGORY_LABELS,
    CONFIRMED,
    CONTRACT,
    CUSTOMER_INVOICE,
    E_INVOICE,
    INCOMING,
    NEEDS_REVIEW,
    OTHER,
    OUTGOING,
    PAYMENT_RECORD,
    PROPERTY_INSURANCE,
    REGISTRATION,
    REMINDER_OR_CREDIT,
    SUPPLIER_INVOICE,
    TAX_OFFICE,
    UNKNOWN_DIRECTION,
    delete_business_document,
    get_business_document,
    invoice_xml,
    list_business_documents,
    original_file,
    review_business_document,
)
from document_assistant.business_intake import (
    EMAIL,
    JPEG,
    PDF,
    PNG,
    XML,
    IntakeError,
    add_to_inbox,
    read_file,
)
from document_assistant.business_profile import link_document, linked_documents
from document_assistant.document_search import library_vectors, rank_saved_documents
from document_assistant.document_store import (
    SCHEMA_VERSION,
    WorkspaceAccessError,
    delete_document,
    get_document,
    list_documents,
    set_user_id_provider,
    set_workspace_provider,
    user_database_path,
    workspace_database_path,
)
from document_assistant.einvoice import (
    CII,
    UBL,
    XRECHNUNG,
    ZUGFERD,
    EInvoiceError,
    embedded_invoice_xml,
    parse_einvoice,
)
from document_assistant.pdf_reader import extract_pdf_text
from document_assistant.schema_rollback import rollback_database, schema_version
from document_assistant.workspaces import create_business_workspace

ANNA = "issuer|anna"
BEN = "issuer|ben"
MODEL = "test-model"


def _recognised(jpeg_bytes: bytes) -> str:
    raise AssertionError("the test must say which picture is read")


class _InboxTestCase(unittest.TestCase):
    """Anna in a business workspace; pictures "say" what the samples give them."""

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
        self.business = create_business_workspace(ANNA, "Beispiel Fahrradwerkstatt")
        self.workspace_id = self.business.workspace_id

    def _add(self, filename: str, data: bytes, **options):
        # The text recognition itself is tested in test_image_reader.py.
        text = samples.IMAGE_TEXTS.get(filename)
        with mock.patch.object(business_intake, "read_image_text", (lambda _: text) if text else _recognised):
            return add_to_inbox(filename, data, options.pop("profile", samples.PROFILE), **options)

    def _add_all(self) -> dict[str, str]:
        return {filename: self._add(filename, data).document.document_id for filename, data, _, _ in samples.SAMPLES}


class TwelveDocumentsTests(_InboxTestCase):
    def test_one_document_of_each_category_is_classified_and_stored_in_its_workspace(self) -> None:
        self.assertEqual(len(samples.SAMPLES), 12)
        sampled = {category for _, _, category, _ in samples.SAMPLES}
        self.assertEqual(sampled, set(CATEGORY_LABELS) - {OTHER, PROPERTY_INSURANCE, PAYMENT_RECORD})
        # Commercial property insurance came with the contracts: test_contracts.py has its document.
        # Payment advices, receipts, and cash reports have theirs in test_payment_records.py.

        for filename, data, category, direction in samples.SAMPLES:
            with self.subTest(filename=filename):
                result = self._add(filename, data)
                self.assertFalse(result.duplicate)
                self.assertEqual(result.document.category, category)
                self.assertEqual(result.document.direction, direction)
                self.assertGreaterEqual(result.document.confidence, 0.6)

        inbox = list_business_documents()
        self.assertEqual(len(inbox), 12)
        self.assertEqual({document.filename for document in inbox}, {name for name, _, _, _ in samples.SAMPLES})
        # In the library of the business workspace, under the category's name.
        self.assertEqual(
            {document.category for document in list_documents()},
            {CATEGORY_LABELS[category] for _, _, category, _ in samples.SAMPLES},
        )
        business_file = workspace_database_path(ANNA, self.business.workspace_id)
        self.assertEqual(len(list_business_documents(business_file)), 12)

        # Nowhere else: not in Personal, not in another workspace, not in another account.
        self.workspace_id = None
        self.assertEqual(list_business_documents(), [])
        self.assertEqual(list_documents(), [])
        self.workspace_id = create_business_workspace(ANNA, "Zweites Geschäft").workspace_id
        self.assertEqual(list_business_documents(), [])
        self.user, self.workspace_id = BEN, None
        self.assertEqual(list_business_documents(), [])
        self.workspace_id = self.business.workspace_id
        with self.assertRaises(WorkspaceAccessError):
            list_business_documents()

    def test_what_is_unsure_is_marked_for_review(self) -> None:
        ids = self._add_all()
        status = {name: get_business_document(document_id).review_status for name, document_id in ids.items()}

        # A contract has no address block: its parties and direction stay open.
        self.assertEqual(
            {name for name, value in status.items() if value == NEEDS_REVIEW},
            {"gewerbemietvertrag.pdf", "rahmenvertrag.pdf"},
        )
        self.assertEqual(set(status.values()), {AUTOMATIC, NEEDS_REVIEW})
        contract = get_business_document(ids["rahmenvertrag.pdf"])
        self.assertIsNone(contract.metadata.sender)
        self.assertIsNone(contract.metadata.recipient)

    def test_sender_recipient_references_dates_and_amounts_are_read(self) -> None:
        ids = self._add_all()

        def values(filename: str, group: str) -> list[tuple[str, str]]:
            metadata = get_business_document(ids[filename]).metadata
            return [(value.label, value.value) for value in getattr(metadata, group)]

        supplier = get_business_document(ids["lieferantenrechnung.pdf"]).metadata
        self.assertEqual(supplier.sender.value, "Radteile Muster GmbH")
        self.assertEqual(supplier.recipient.value, "Beispiel Fahrradwerkstatt")
        self.assertEqual(
            values("lieferantenrechnung.pdf", "references"),
            [("Invoice number", "RT-2026-0815"), ("Customer number", "K-4471"), ("VAT ID", "DE136695976")],
        )
        self.assertEqual(
            values("lieferantenrechnung.pdf", "dates"),
            [("Invoice date", "2026-11-03"), ("Due date", "2026-11-17")],
        )
        self.assertEqual(
            values("lieferantenrechnung.pdf", "amounts"),
            [("Net amount", "400,00 EUR"), ("Tax amount", "76,00 EUR"), ("Total amount", "476,00 EUR")],
        )
        customer = get_business_document(ids["kundenrechnung.pdf"]).metadata
        self.assertEqual(customer.sender.value, "Beispiel Fahrradwerkstatt")
        self.assertEqual(customer.recipient.value, "Kurierdienst Flink GmbH")
        self.assertIn(("Service date", "2026-11-10"), values("kundenrechnung.pdf", "dates"))
        self.assertEqual(values("finanzamt.png", "amounts"), [("Amount due", "412,30 EUR")])
        self.assertEqual(values("finanzamt.png", "references"), [("Tax number", "000/000/00000")])
        self.assertEqual(values("kontoauszug.pdf", "references"), [("IBAN", "DE02 1203 0000 0000 2020 51")])
        self.assertEqual(values("gewerbeanmeldung.pdf", "references"), [("File reference", "GA-2023-0417")])
        self.assertEqual(values("betriebshaftpflicht.jpg", "references"), [("Policy number", "BH-778899")])
        self.assertEqual(values("gewerbemietvertrag.pdf", "amounts"), [("Rent", "850,00 EUR")])
        self.assertEqual(
            values("mahnung.pdf", "amounts"), [("Amount due", "238,00 EUR"), ("Fee or premium", "5,00 EUR")]
        )
        mail = get_business_document(ids["ihk-beitragsbescheid.eml"]).metadata
        self.assertIn("Industrie- und Handelskammer", mail.sender.value)
        # The address of the profile is the business itself.
        self.assertEqual(mail.recipient.value, "Beispiel Fahrradwerkstatt")
        self.assertEqual(mail.recipient.quote, "To: werkstatt@beispiel-fahrrad.example")

    def test_every_value_points_to_the_line_of_the_saved_document_it_was_read_from(self) -> None:
        ids = self._add_all()
        checked = 0
        for filename, document_id in ids.items():
            if filename in samples.IMAGE_TEXTS:
                # The pictures of the samples are blank; their text is given to the test.
                continue
            saved_text = " ".join(extract_pdf_text(get_document(document_id).pdf_bytes).split())
            metadata = get_business_document(document_id).metadata
            found = [metadata.sender, metadata.recipient, *metadata.references, *metadata.dates, *metadata.amounts]
            for value in filter(None, found):
                with self.subTest(filename=filename, label=value.label):
                    self.assertEqual(value.page, 1)
                    self.assertIn(value.quote, saved_text)
                    checked += 1
        self.assertGreater(checked, 40)

    def test_every_format_keeps_what_was_uploaded(self) -> None:
        ids = self._add_all()
        uploaded = {filename: data for filename, data, _, _ in samples.SAMPLES}
        media = {name: get_business_document(document_id).media_type for name, document_id in ids.items()}
        self.assertEqual(media["finanzamt.png"], PNG)
        self.assertEqual(media["betriebshaftpflicht.jpg"], JPEG)
        self.assertEqual(media["ihk-beitragsbescheid.eml"], EMAIL)
        self.assertEqual(media["xrechnung.xml"], XML)
        self.assertEqual(media["mahnung.pdf"], PDF)

        # A PDF is saved as it is.
        self.assertEqual(get_document(ids["mahnung.pdf"]).pdf_bytes, uploaded["mahnung.pdf"])
        self.assertIsNone(original_file(ids["mahnung.pdf"]))
        # A picture and an e-mail are kept beside the PDF made of them.
        for filename in ("finanzamt.png", "betriebshaftpflicht.jpg", "ihk-beitragsbescheid.eml"):
            with self.subTest(filename=filename):
                self.assertEqual(original_file(ids[filename]), uploaded[filename])
                self.assertTrue(get_document(ids[filename]).pdf_bytes.startswith(b"%PDF"))
        # The XML of a structured invoice is kept byte for byte.
        self.assertEqual(invoice_xml(ids["xrechnung.xml"]), samples.XRECHNUNG)
        self.assertIn("Invoice number: 2026-032", extract_pdf_text(get_document(ids["xrechnung.xml"]).pdf_bytes))
        self.assertIn("Kammerbeitrag", extract_pdf_text(get_document(ids["ihk-beitragsbescheid.eml"]).pdf_bytes))

    def test_the_same_file_is_found_by_its_hash_and_not_stored_twice(self) -> None:
        reminder = samples.pdf(samples.REMINDER_LINES)
        first = self._add("mahnung.pdf", reminder)

        again = self._add("mahnung.pdf", reminder)
        renamed = self._add("scan-0042.pdf", reminder)

        self.assertFalse(first.duplicate)
        self.assertTrue(again.duplicate)
        self.assertTrue(renamed.duplicate)
        self.assertEqual(renamed.document.filename, "mahnung.pdf")
        self.assertEqual(len(list_business_documents()), 1)
        self.assertEqual(len(list_documents()), 1)
        # A document that differs by one character is another document.
        other = self._add("mahnung-2.pdf", samples.pdf([*samples.REMINDER_LINES, "2. Mahnung"]))
        self.assertFalse(other.duplicate)

    def test_the_download_holds_originals_and_invoice_xml_in_the_business_folder(self) -> None:
        ids = self._add_all()
        self._add("zugferd.pdf", samples.zugferd_pdf())

        archive = zipfile.ZipFile(io.BytesIO(export_account()))
        names = archive.namelist()

        folder = "business-Beispiel Fahrradwerkstatt/documents"
        xml_name = f"{folder}/invoice-xml/{ids['xrechnung.xml'][:8]}-xrechnung.xml"
        self.assertEqual(archive.read(xml_name), samples.XRECHNUNG)
        mail = f"{folder}/originals/{ids['ihk-beitragsbescheid.eml'][:8]}-ihk-beitragsbescheid.eml"
        self.assertEqual(archive.read(mail), samples.chamber_email())
        self.assertEqual(len([name for name in names if "/invoice-xml/" in name]), 2)
        self.assertEqual(len([name for name in names if "/originals/" in name]), 3)
        self.assertFalse([name for name in names if name.startswith("documents/")])


class EInvoiceTests(_InboxTestCase):
    def test_an_xrechnung_is_read_from_its_elements(self) -> None:
        invoice = parse_einvoice(samples.XRECHNUNG)

        self.assertEqual((invoice.syntax, invoice.standard), (UBL, XRECHNUNG))
        self.assertEqual(invoice.number, "2026-032")
        self.assertEqual((invoice.issue_date, invoice.due_date), ("2026-11-20", "2026-12-04"))
        self.assertEqual(invoice.seller.name, "Beispiel Fahrradwerkstatt")
        self.assertEqual(invoice.seller.vat_id, "DE123456788")
        self.assertEqual(invoice.buyer.name, "Stadt Beispielstadt")
        self.assertEqual(invoice.buyer_reference, "04011000-12345-06")
        self.assertEqual(
            (invoice.net, invoice.tax, invoice.total), (Decimal("300.00"), Decimal("57.00"), Decimal("357.00"))
        )
        self.assertFalse(invoice.is_credit_note)
        self.assertEqual(invoice.problems, [])

    def test_a_zugferd_pdf_gives_its_xml_unchanged(self) -> None:
        pdf = samples.zugferd_pdf()
        self.assertEqual(embedded_invoice_xml(pdf), samples.ZUGFERD_XML)
        self.assertIsNone(embedded_invoice_xml(samples.pdf(samples.REMINDER_LINES)))

        result = self._add("zugferd.pdf", pdf)

        document = result.document
        self.assertEqual((document.category, document.direction), (E_INVOICE, INCOMING))
        self.assertEqual(document.confidence, 1.0)
        self.assertEqual(document.metadata.invoice_format, f"{ZUGFERD} ({CII})")
        self.assertEqual(invoice_xml(document.document_id), samples.ZUGFERD_XML)
        # The PDF is the uploaded file itself.
        self.assertEqual(get_document(document.document_id).pdf_bytes, pdf)
        self.assertIsNone(original_file(document.document_id))
        self.assertEqual(
            [(value.label, value.value) for value in document.metadata.amounts],
            [
                ("Net amount", "200.00 EUR"),
                ("Tax amount", "38.00 EUR"),
                ("Total amount", "238.00 EUR"),
                ("Amount due", "238.00 EUR"),
            ],
        )
        self.assertEqual(document.metadata.sender.value, "Radteile Muster GmbH, Lagerstraße 5, 10115 Berlin")

    def test_amounts_that_do_not_add_up_are_said_and_reviewed(self) -> None:
        wrong = samples.XRECHNUNG.replace(b">357.00</cbc:TaxInclusiveAmount>", b">375.00</cbc:TaxInclusiveAmount>")

        invoice = parse_einvoice(wrong)
        self.assertEqual(invoice.problems, ["Net and tax do not add up to the total."])
        # The value is shown as written, not corrected.
        self.assertEqual(invoice.total, Decimal("375.00"))

        document = self._add("falsch.xml", wrong).document
        self.assertEqual(document.review_status, NEEDS_REVIEW)
        self.assertIn("Net and tax do not add up to the total.", document.metadata.reasons)

    def test_a_credit_note_is_told_apart(self) -> None:
        credit = samples.ZUGFERD_XML.replace(b"<ram:TypeCode>380</ram:TypeCode>", b"<ram:TypeCode>381</ram:TypeCode>")
        self.assertTrue(parse_einvoice(credit).is_credit_note)

    def test_xml_that_is_not_a_safe_invoice_is_refused(self) -> None:
        bomb = b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><Invoice>&a;</Invoice>'
        external = b'<?xml version="1.0"?><!DOCTYPE x SYSTEM "file:///etc/passwd"><Invoice/>'
        for data, why in (
            (bomb, "document type definition"),
            (external, "document type definition"),
            (b"<letter><to>Anna</to></letter>", "not an invoice"),
            (b"<Invoice", "not well-formed"),
            (b" " * 5_000_001, "too large"),
        ):
            with self.subTest(why=why), self.assertRaises(EInvoiceError) as error:
                parse_einvoice(data)
            self.assertIn(why, str(error.exception))
        with self.assertRaises(IntakeError):
            self._add("brief.xml", b"<letter/>")
        self.assertEqual(list_business_documents(), [])


class ClassifierTests(unittest.TestCase):
    def test_a_text_without_typical_words_is_other_and_unsure(self) -> None:
        classification = classify_text("Hallo Jonas, bis morgen im Laden. Viele Grüße")

        self.assertEqual((classification.category, classification.confidence), (OTHER, 0.0))

    def test_only_supporting_words_do_not_make_a_category(self) -> None:
        # A supplier form asks for an IBAN; that alone does not make it a bank record.
        form = classify_text("Lieferantenstammblatt\nFirmenname:\nSteuernummer:\nIBAN:")

        self.assertEqual((form.category, form.confidence), (OTHER, 0.0))
        self.assertIn("iban", form.reasons[0])
        self.assertEqual(classify_text("Kontoauszug\nIBAN: DE00 0000 0000 0000 0000 00").category, BANK)

    def test_a_reminder_names_an_invoice_without_being_one(self) -> None:
        reminder = classify_text("\n".join(samples.REMINDER_LINES))
        credit = classify_text("Gutschrift zur Rechnung RT-1, Rechnungsnummer: RT-1. Der Betrag wird gutgeschrieben.")

        self.assertEqual(reminder.category, REMINDER_OR_CREDIT)
        self.assertEqual(credit.category, REMINDER_OR_CREDIT)
        self.assertEqual(classify_text("\n".join(samples.SUPPLIER_INVOICE_LINES)).category, INVOICE)

    def test_rival_categories_lower_the_confidence(self) -> None:
        clear = classify_text("Kontoauszug\nAlter Kontostand\nNeuer Kontostand\nSaldo")
        mixed = classify_text("Kontoauszug zum Mietvertrag\nRechnung\nFinanzamt")

        self.assertGreater(clear.confidence, 0.6)
        self.assertLess(mixed.confidence, 0.6)

    def test_the_direction_follows_who_the_business_is(self) -> None:
        sender, recipient = find_parties("[Page 1]\n" + "\n".join(samples.SUPPLIER_INVOICE_LINES))
        self.assertEqual(find_direction(INVOICE, sender, recipient, samples.PROFILE)[0], INCOMING)
        self.assertEqual(find_direction(INVOICE, recipient, sender, samples.PROFILE)[0], OUTGOING)
        # Without a profile nobody is "the business"; a tax office letter still comes in.
        self.assertEqual(find_direction(INVOICE, sender, recipient, None)[0], UNKNOWN_DIRECTION)
        self.assertEqual(find_direction(TAX_OFFICE, None, None, None)[0], INCOMING)
        stranger, other = find_parties(
            "[Page 1]\nA GmbH\nA GmbH · Weg 1 · 10115 Berlin\n\nB GmbH\nWeg 2\n20095 Hamburg"
        )
        self.assertEqual((stranger.value, other.value), ("A GmbH", "B GmbH"))
        self.assertEqual(find_direction(INVOICE, stranger, other, samples.PROFILE)[0], UNKNOWN_DIRECTION)

    def test_only_what_a_line_names_is_read(self) -> None:
        text = (
            "[Page 1]\nWir liefern 20 Ketten zu je 20,00 EUR.\nAm 31.02.2026 ist kein Tag.\n[Page 2]\nSumme: 1.234,56 €"
        )

        self.assertEqual(
            [(value.label, value.value, value.page) for value in find_amounts(text)],
            [("Total amount", "1.234,56 EUR", 2)],
        )
        self.assertEqual(find_dates(text), [])
        self.assertEqual(find_references(text), [])
        self.assertEqual(find_parties("[Page 1]\nRahmenvertrag\nzwischen A und B"), (None, None))
        # A contract's parties: the joining word is not part of the name.
        sender, _ = find_parties(
            "[Page 1]\nGewerbemietvertrag\nzwischen Immobilien Muster KG, Hafenstraße 3, 20457 Hamburg (Vermieter)"
        )
        self.assertEqual(sender.value, "Immobilien Muster KG")


class StoreTests(_InboxTestCase):
    def test_a_persons_decision_replaces_the_rules(self) -> None:
        document = self._add("rahmenvertrag.pdf", samples.pdf(samples.CONTRACT_LINES)).document
        self.assertEqual((document.review_status, document.direction), (NEEDS_REVIEW, UNKNOWN_DIRECTION))

        self.assertTrue(review_business_document(document.document_id, CONTRACT, OUTGOING))

        reviewed = get_business_document(document.document_id)
        self.assertEqual(
            (reviewed.category, reviewed.direction, reviewed.review_status), (CONTRACT, OUTGOING, CONFIRMED)
        )
        with self.assertRaises(ValueError):
            review_business_document(document.document_id, "secret", OUTGOING)
        self.assertFalse(review_business_document("nowhere", CONTRACT, OUTGOING))

    def test_a_document_without_a_profile_keeps_its_direction_open(self) -> None:
        # A file name without "Lieferantenrechnung" or the like: nothing says which way it went.
        document = self._add("rechnung-1.pdf", samples.pdf(samples.SUPPLIER_INVOICE_LINES), profile=None).document

        self.assertEqual((document.category, document.direction), (SUPPLIER_INVOICE, UNKNOWN_DIRECTION))
        self.assertEqual(document.review_status, NEEDS_REVIEW)
        own = self._add("kundenrechnung.pdf", samples.pdf(samples.CUSTOMER_INVOICE_LINES)).document
        self.assertEqual((own.category, own.direction), (CUSTOMER_INVOICE, OUTGOING))

    def test_deleting_removes_the_document_its_file_and_its_links(self) -> None:
        document_id = self._add("finanzamt.png", samples.image("PNG")).document.document_id
        link_document("tax_number", document_id)

        delete_business_document(document_id)

        self.assertIsNone(get_business_document(document_id))
        self.assertIsNone(get_document(document_id))
        self.assertIsNone(original_file(document_id))
        self.assertEqual(linked_documents(), {})

    def test_a_document_deleted_in_the_library_leaves_no_uploaded_file_behind(self) -> None:
        document_id = self._add("ihk-beitragsbescheid.eml", samples.chamber_email()).document.document_id
        self.assertIsNotNone(original_file(document_id))

        delete_document(document_id)

        self.assertEqual(list_business_documents(), [])
        self.assertIsNone(original_file(document_id))

    def test_a_library_delete_takes_everything_read_from_the_document_and_old_leftovers(self) -> None:
        from datetime import date

        from document_assistant.business_event_detection import sync_business_events
        from document_assistant.document_store import DATABASE_PATH, DERIVED_TABLES, _connect
        from document_assistant.invoice_reading import sync_invoices

        added = self._add("lieferantenrechnung.pdf", samples.pdf(samples.SUPPLIER_INVOICE_LINES))
        document_id = added.document.document_id
        sync_invoices()
        sync_business_events(samples.PROFILE.owner_name, date(2026, 12, 1))
        with closing(_connect(DATABASE_PATH)) as connection, connection:
            # Left behind by an earlier version that deleted only the PDF and its passages.
            connection.execute("INSERT INTO document_texts (document_id, text) VALUES ('gone', 'old text')")

        def rows() -> dict[str, int]:
            with closing(_connect(DATABASE_PATH)) as connection:
                return {
                    table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                    for table in (*DERIVED_TABLES, "business_event_changes")
                }

        before = rows()
        self.assertGreater(before["invoices"], 0)
        self.assertGreater(before["business_events"], 0)

        # The Documents page deletes with delete_document, as the inbox does.
        self.assertTrue(delete_document(document_id))

        self.assertEqual({table: count for table, count in rows().items() if count}, {})

    def test_files_that_cannot_be_read_are_refused_and_nothing_is_stored(self) -> None:
        for filename, data in (
            ("tabelle.xlsx", b"PK"),
            ("leer.pdf", b""),
            ("gross.pdf", b"%PDF" + b" " * 20_000_000),
            ("notiz.eml", b"just some text"),
            ("leer.pdf", samples.pdf([])),
        ):
            with self.subTest(filename=filename), self.assertRaises(IntakeError):
                read_file(filename, data)
        with self.assertRaises(IntakeError):
            self._add("tabelle.xlsx", b"PK")
        self.assertEqual(list_business_documents(), [])

    def test_going_back_refuses_a_database_with_business_documents(self) -> None:
        self._add("mahnung.pdf", samples.pdf(samples.REMINDER_LINES))
        business = workspace_database_path(ANNA, self.business.workspace_id)
        with self.assertRaises(database.Error):
            rollback_database(business, 3)
        self.assertEqual(schema_version(business), SCHEMA_VERSION)
        self.assertEqual(len(list_business_documents()), 1)

        self.workspace_id = None
        list_documents()
        self.assertEqual(rollback_database(user_database_path(ANNA), 3), SCHEMA_VERSION)
        self.assertEqual(schema_version(user_database_path(ANNA)), 3)


class RetrievalTests(_InboxTestCase):
    def test_personal_and_business_search_never_see_each_others_documents(self) -> None:
        embeddings = RecordingEmbeddings(["rechnung", "mahnung", "versicherung", "kontoauszug"])
        result = self._add(
            "lieferantenrechnung.pdf",
            samples.pdf(samples.SUPPLIER_INVOICE_LINES),
            embeddings=embeddings,
            embedding_model=MODEL,
        )
        self.assertTrue(result.indexed)
        business_id = result.document.document_id
        query = embeddings.embed_query("rechnung")
        import numpy as np

        query_vector = np.array(query, dtype=np.float32)
        self.assertEqual([hit.document_id for hit in rank_saved_documents(query_vector, MODEL)], [business_id])

        self.workspace_id = None
        self.assertEqual(rank_saved_documents(query_vector, MODEL), [])
        self.assertEqual(library_vectors(MODEL)[0], [])
        self.user = BEN
        self.assertEqual(rank_saved_documents(query_vector, MODEL), [])

    def test_only_masked_text_is_sent_to_be_embedded(self) -> None:
        embeddings = RecordingEmbeddings(["rechnung"])
        lines = [*samples.SUPPLIER_INVOICE_LINES, "IBAN: DE02 1203 0000 0000 2020 51", "E-Mail: jonas@beispiel.example"]

        self._add("rechnung.pdf", samples.pdf(lines), embeddings=embeddings, embedding_model=MODEL)

        sent = " ".join(embeddings.received)
        self.assertNotIn("DE02 1203 0000 0000 2020 51", sent)
        self.assertNotIn("jonas@beispiel.example", sent)
        self.assertIn("Rechnungsnummer", sent)

    def test_without_embeddings_the_document_is_saved_and_not_indexed(self) -> None:
        result = self._add("mahnung.pdf", samples.pdf(samples.REMINDER_LINES))

        self.assertFalse(result.indexed)
        self.assertEqual(library_vectors(MODEL)[0], [])
        self.assertEqual(len(list_business_documents()), 1)


def _inbox_app() -> None:
    from document_assistant.business_inbox_ui import render_business_inbox

    render_business_inbox(None, "test-model")


@slow
class InboxPageTests(_InboxTestCase):
    def setUp(self) -> None:
        super().setUp()
        from document_assistant.business_profile import save_profile

        save_profile(samples.PROFILE)
        self.ids = self._add_all()

    def _page(self) -> AppTest:
        app = AppTest.from_function(_inbox_app, default_timeout=60).run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def _run(self, app: AppTest) -> AppTest:
        app.run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def _titles(self, app: AppTest) -> list[str]:
        return [expander.label for expander in app.expander]

    def test_the_inbox_lists_every_document_with_category_direction_and_values(self) -> None:
        app = self._page()

        titles = self._titles(app)
        self.assertEqual(len(titles), 12)
        # Each names its business partner and its first date, so it is found without opening it.
        self.assertIn("kundenrechnung.pdf · Outgoing · Kurierdienst Flink GmbH · 12.11.2026", titles)
        self.assertIn("xrechnung.xml · Outgoing · Stadt Beispielstadt · 20.11.2026", titles)
        self.assertIn("mahnung.pdf · Incoming · Radteile Muster GmbH · 30.11.2026", titles)
        # A long name is cut.
        self.assertIn(
            "ihk-beitragsbescheid.eml · Incoming · Industrie- und Handelskammer Beispielst… · 01.12.2026", titles
        )
        # What needs a look is flagged in the list itself.
        flagged = [title for title in titles if title.startswith(":material/flag:")]
        self.assertEqual(len(flagged), 2)
        text = " | ".join(element.value for element in app.markdown)
        self.assertIn("Invoice number: RT-2026-0815", text)
        self.assertIn("Total amount: 476,00 EUR", text)
        self.assertIn("Classified automatically", text)
        self.assertIn("Confidence: 100 %", text)
        self.assertIn("XRechnung (UBL)", text)
        # Each value read from a document has a link to its place in it.
        sources = [button for button in app.button if button.label == "Source: page 1"]
        self.assertGreater(len(sources), 40)
        self.assertEqual(app.caption[1].value, "12 of 12 document(s)")
        self.assertEqual(len(app.info), 0)

    def _groups(self, app: AppTest) -> dict[str, list[str]]:
        """Each "Category: ..." heading with the documents listed under it, in page order."""
        groups: dict[str, list[str]] = {}
        heading = ""
        for node in app.main:
            if getattr(node, "type", "") == "subheader":
                heading = node.value
                groups[heading] = []
            elif getattr(node, "type", "") == "expander":
                groups[heading].append(node.label.removeprefix(":material/flag: ").split(" · ")[0])
        return groups

    def test_the_documents_are_listed_under_a_heading_for_their_category(self) -> None:
        app = self._page()

        groups = self._groups(app)
        self.assertTrue(all(heading.startswith("Category: ") for heading in groups), list(groups))
        self.assertEqual(sum(len(names) for names in groups.values()), 12)
        self.assertEqual(groups["Category: Customer invoice"], ["kundenrechnung.pdf"])
        # Every document stands under the heading of its own category.
        for heading, names in groups.items():
            for name in names:
                category = get_business_document(self.ids[name]).category
                self.assertEqual(heading, f"Category: {CATEGORY_LABELS[category]}")
        # The categories keep their usual order.
        labels = [f"Category: {label}" for label in CATEGORY_LABELS.values()]
        self.assertEqual(list(groups), sorted(groups, key=labels.index))

        app.selectbox(key="inbox_direction").select(OUTGOING)
        self.assertEqual(
            self._groups(self._run(app)),
            {
                "Category: Customer invoice": ["kundenrechnung.pdf"],
                "Category: E-invoice (XRechnung, ZUGFeRD)": ["xrechnung.xml"],
            },
        )

    def test_filters_and_search_narrow_the_list(self) -> None:
        app = self._page()

        app.selectbox(key="inbox_direction").select(OUTGOING)
        self.assertEqual(
            sorted(title.split(" · ")[0] for title in self._titles(self._run(app))),
            ["kundenrechnung.pdf", "xrechnung.xml"],
        )
        app.selectbox(key="inbox_category").select(E_INVOICE)
        self.assertEqual(len(self._titles(self._run(app))), 1)

        app.selectbox(key="inbox_direction").select("all")
        app.selectbox(key="inbox_category").select("all")
        app.selectbox(key="inbox_status").select(NEEDS_REVIEW)
        self.assertEqual(len(self._titles(self._run(app))), 2)

        app.selectbox(key="inbox_status").select("all")
        app.text_input(key="inbox_search").set_value("radteile muster")
        titles = self._titles(self._run(app))
        self.assertEqual(sorted(title.split(" · ")[0] for title in titles), ["lieferantenrechnung.pdf", "mahnung.pdf"])
        app.text_input(key="inbox_search").set_value("BH-778899")
        self.assertEqual(len(self._titles(self._run(app))), 1)
        app.text_input(key="inbox_search").set_value("nothing like this")
        app = self._run(app)
        self.assertEqual(self._titles(app), [])
        self.assertIn("0 of 12 document(s)", [caption.value for caption in app.caption])

    def test_a_correction_is_saved_and_the_flag_goes(self) -> None:
        document_id = self.ids["rahmenvertrag.pdf"]
        app = self._page()

        app.selectbox(key=f"inbox_set_direction_{document_id}").select(OUTGOING)
        app.button(key=f"inbox_confirm_{document_id}").click()
        app = self._run(app)

        saved = get_business_document(document_id)
        self.assertEqual((saved.direction, saved.review_status), (OUTGOING, CONFIRMED))
        self.assertTrue(any(title.startswith("rahmenvertrag.pdf · Outgoing") for title in self._titles(app)))

    def test_a_document_is_deleted_only_after_confirmation(self) -> None:
        document_id = self.ids["mahnung.pdf"]
        app = self._page()
        self.assertTrue(app.button(key=f"inbox_delete_{document_id}").disabled)

        app.checkbox(key=f"inbox_confirm_delete_{document_id}").check()
        self._run(app)
        app.button(key=f"inbox_delete_{document_id}").click()
        app = self._run(app)

        self.assertEqual(len(self._titles(app)), 11)
        self.assertIsNone(get_document(document_id))

    def test_an_empty_inbox_without_a_profile_says_so(self) -> None:
        self.workspace_id = create_business_workspace(ANNA, "Neu").workspace_id

        app = self._page()

        self.assertEqual(self._titles(app), [])
        self.assertIn("Without a business profile", app.info[0].value)
        self.assertIn("The inbox is empty.", [caption.value for caption in app.caption])


if __name__ == "__main__":
    unittest.main()


class SavedOnTheDocumentsPageTests(_InboxTestCase):
    """Documents saved in a business workspace without the inbox get their business row later."""

    def _save_as_documents_page(self, filename: str, data: bytes) -> str:
        import hashlib

        from document_assistant.document_store import save_document

        document_id = hashlib.sha256(data).hexdigest()
        save_document(document_id, filename, "Gewerbeanmeldung", "Saved on the Documents page", data)
        return document_id

    def test_saved_documents_are_classified_once_and_keep_their_library_entry(self) -> None:
        from document_assistant.business_intake import classify_saved_documents
        from document_assistant.invoices import list_invoices

        registration = self._save_as_documents_page("gewerbeanmeldung.pdf", samples.pdf(samples.REGISTRATION_LINES))
        invoice = self._save_as_documents_page("kundenrechnung.pdf", samples.pdf(samples.CUSTOMER_INVOICE_LINES))
        # Not readable: a page without text.
        self._save_as_documents_page("scan.pdf", samples.pdf([]))
        self.assertEqual(list_business_documents(), [])

        self.assertEqual(classify_saved_documents(samples.PROFILE), 2)

        categories = {document.document_id: document.category for document in list_business_documents()}
        self.assertEqual(categories, {registration: REGISTRATION, invoice: CUSTOMER_INVOICE})
        self.assertEqual([saved.document_id for saved in list_invoices()], [invoice])
        # The library entry is the one the Documents page saved, not a second one.
        self.assertEqual(len(list_documents()), 3)
        self.assertEqual(get_document(registration).category, "Gewerbeanmeldung")
        # Done once: the next time nothing is left but the scan.
        self.assertEqual(classify_saved_documents(samples.PROFILE), 0)
