"""Importing transactions from a CSV file: reading, mapping, German formats, preview, duplicates, corrections,
confirmation, provenance, rollback, refused files, and authorization."""

import io
import json
import unittest
from datetime import date
from decimal import Decimal

from speed import slow
from streamlit.testing.v1 import AppTest
from test_business_documents import ANNA, BEN
from test_cash_flow import _CashFlowTestCase, _entry
from test_invoice_payments import _PaymentTestCase

from document_assistant import database
from document_assistant.cash_flow import (
    DELETED,
    DEPOSIT_REFUND,
    EXPENSE,
    IMPORTED,
    INCOME,
    INTERNAL_TRANSFER,
    NOT_BUSINESS,
    OPERATING_EXPENSE,
    OPERATING_INCOME,
    PRIVATE_WITHDRAWAL,
    SECURITY_DEPOSIT,
    CashFlowError,
    add_transaction,
    get_transaction,
    transaction_history,
)
from document_assistant.cash_flow_csv import (
    AMOUNT,
    BAD_ENCODING,
    BAD_IMPORT_AMOUNT,
    BAD_IMPORT_DATE,
    BAD_IMPORT_TYPE,
    BOOKING_STATUS,
    CATEGORY,
    CELL_TOO_LONG,
    COUNTERPARTY,
    DATE,
    DESCRIPTION,
    DUPLICATE_HEADER,
    FILE_EMPTY,
    FILE_TOO_LARGE,
    FORMULA,
    FUTURE_DATE,
    MALFORMED,
    MAPPING_NEEDED,
    MAX_CELL,
    MAX_COLUMNS,
    MAX_FILE_BYTES,
    MAX_ROWS,
    NO_HEADER,
    NO_ROWS,
    NO_SEPARATOR,
    NOT_A_COLUMN,
    NOT_CSV,
    NOT_TEXT,
    PLANNED_ROW,
    ROW_CELLS,
    SAME_COLUMN,
    SIGN_MISMATCH,
    TOO_MANY_COLUMNS,
    TOO_MANY_ROWS,
    TYPE,
    UNKNOWN_CATEGORY,
    ZERO_AMOUNT,
    ImportFileError,
    check_mapping,
    detect_decimal,
    looks_like_formula,
    parse_import_amount,
    parse_import_date,
    parse_type,
    read_csv,
    suggest_mapping,
)
from document_assistant.cash_flow_import import (
    ALREADY_ROLLED_BACK,
    CHANGED_SINCE_PREVIEW,
    CONFIRMATION_NEEDED,
    DEFAULT_CATEGORY_USED,
    DUPLICATE,
    DUPLICATE_OF_ROW,
    DUPLICATE_OF_SAVED,
    IMPORT_PAYS_INVOICE,
    NO_SUCH_IMPORT,
    NOTHING_TO_IMPORT,
    PROBLEM,
    READY,
    REASON_NEEDED,
    SAME_FILE,
    Choices,
    ImportOptions,
    add_missing_categories,
    commit_import,
    import_sources,
    imported_rows,
    list_imports,
    missing_categories,
    preview_import,
    rollback_import,
    rows_to_import,
)
from document_assistant.cash_flow_queries import Filter, find_transactions, totals
from document_assistant.document_store import SCHEMA_VERSION, WorkspaceAccessError, workspace_database_path
from document_assistant.invoice_payments import record_payment
from document_assistant.schema_rollback import rollback_database, schema_version
from document_assistant.workspaces import create_business_workspace

# A German bank export of a fictional workshop: semicolons, German dates and amounts. Synthetic test data.
GERMAN = (
    "Buchungstag;Betrag;Art;Verwendungszweck;Kategorie;Empfänger\n"
    "03.11.2026;1.234,56;Einnahme;Rechnung 2026-17;Dienstleistung;Kurierdienst Flink GmbH\n"
    "05.11.2026;-89,90;;Ketten und Ritzel;Material;Radteile Muster GmbH\n"
    "06.11.26;250,00-;Ausgabe;Anzeige;Werbung;Druckerei Beispiel\n"
    "10.11.2026;300,00;Umbuchung;Kasse;;Kasse\n"
    "12.11.2026;45,00;;Laufkundschaft;;\n"
)
GERMAN_MAPPING = {
    DATE: "Buchungstag",
    AMOUNT: "Betrag",
    TYPE: "Art",
    DESCRIPTION: "Verwendungszweck",
    CATEGORY: "Kategorie",
    COUNTERPARTY: "Empfänger",
}
ENGLISH = (
    "Date,Amount,Description,Category,Payee\n"
    '2026-11-03,"1,234.56",Invoice 17,services,Kurierdienst Flink GmbH\n'
    "2026-11-05,-89.90,Chains,materials,Radteile Muster GmbH\n"
)


def _file(text: str, name: str = "umsaetze.csv", encoding: str = "utf-8"):
    return read_csv(text.encode(encoding), name)


def _refusal(data: bytes, name: str = "umsaetze.csv") -> str:
    with unittest.TestCase().assertRaises(ImportFileError) as refused:
        read_csv(data, name)
    return refused.exception.message


class ReadingTests(unittest.TestCase):
    def test_a_german_file_is_read_with_its_separator_encoding_and_line_numbers(self) -> None:
        file = _file("\n" + GERMAN.replace("\n", "\r\n"), encoding="cp1252")

        self.assertEqual((file.delimiter, file.encoding, file.filename), (";", "cp1252", "umsaetze.csv"))
        self.assertEqual(file.headers()[5], "Empfänger")
        # The empty first line is skipped; line numbers are those of the file.
        self.assertEqual([line for line, _ in file.lines][:2], [2, 3])
        self.assertEqual(len(file.rows()), 5)
        bom = read_csv(b"\xef\xbb\xbf" + ENGLISH.encode("utf-8"), "export.txt")
        self.assertEqual((bom.delimiter, bom.encoding, bom.headers()[0]), (",", "utf-8", "Date"))

    def test_a_path_in_the_file_name_is_dropped(self) -> None:
        self.assertEqual(_file(GERMAN, "../../etc/umsaetze.csv").filename, "umsaetze.csv")
        self.assertEqual(_file(GERMAN, "C:/Users/x/umsaetze.CSV").filename, "umsaetze.CSV")

    def test_malicious_malformed_and_oversized_files_are_refused_as_a_whole(self) -> None:
        good = GERMAN.encode("utf-8")
        cases = {
            "xlsx": (good, "umsaetze.xlsx", NOT_CSV),
            "no name": (good, "", NOT_CSV),
            "empty": (b"  \n ", "umsaetze.csv", FILE_EMPTY),
            "too large": (good + b"x" * MAX_FILE_BYTES, "umsaetze.csv", FILE_TOO_LARGE),
            "pdf": (b"%PDF-1.7\n" + good, "umsaetze.csv", NOT_TEXT),
            "zip": (b"PK\x03\x04" + good, "umsaetze.csv", NOT_TEXT),
            "exe": (b"MZ\x90\x00" + good, "umsaetze.csv", NOT_TEXT),
            "nul": (good + b"\x00", "umsaetze.csv", NOT_TEXT),
            "xml entity": (
                b'<?xml version="1.0"?><!DOCTYPE a [<!ENTITY x SYSTEM "file:///etc/passwd">]><a>&x;</a>',
                "umsaetze.csv",
                NOT_TEXT,
            ),
            "html": (b"<html><script>alert(1)</script></html>;a\n1;2", "umsaetze.csv", NOT_TEXT),
            "control": (good + b"\x1b[2J", "umsaetze.csv", NOT_TEXT),
            "encoding": (b"Datum;Betrag\n\x81\x8d;\x8f\x90", "umsaetze.csv", BAD_ENCODING),
            "separator": (b"Datum\n03.11.2026", "umsaetze.csv", NO_SEPARATOR),
            "no rows": (b"Datum;Betrag\n", "umsaetze.csv", NO_ROWS),
            "quote": (b'Datum;Betrag\n03.11.2026;"1,00\n04.11.2026;2,00', "umsaetze.csv", MALFORMED),
            "columns": (
                (";".join(f"c{n}" for n in range(MAX_COLUMNS + 1)) + "\n1;2").encode(),
                "a.csv",
                TOO_MANY_COLUMNS,
            ),
            "cell": (("Datum;Betrag\n03.11.2026;" + "9" * (MAX_CELL + 1)).encode(), "a.csv", CELL_TOO_LONG),
            "rows": (("Datum;Betrag\n" + "03.11.2026;1,00\n" * (MAX_ROWS + 1)).encode(), "a.csv", TOO_MANY_ROWS),
        }
        for case, (data, name, message) in cases.items():
            with self.subTest(case=case):
                self.assertEqual(_refusal(data, name), message)

    def test_the_header_must_name_every_column_once(self) -> None:
        from document_assistant.cash_flow_csv import check_headers

        for headers, message in ((("Datum", ""), NO_HEADER), (("Betrag", "betrag"), DUPLICATE_HEADER)):
            with self.subTest(headers=headers), self.assertRaises(ImportFileError) as refused:
                check_headers(headers)
            self.assertEqual(refused.exception.message, message)


class FormatTests(unittest.TestCase):
    def test_german_and_iso_dates(self) -> None:
        self.assertEqual(parse_import_date("03.11.2026"), date(2026, 11, 3))
        self.assertEqual(parse_import_date("3.1.26"), date(2026, 1, 3))
        self.assertEqual(parse_import_date("03/11/2026"), date(2026, 11, 3))
        self.assertEqual(parse_import_date(" 2026-11-03 "), date(2026, 11, 3))
        self.assertEqual(parse_import_date("29.02.2024"), date(2024, 2, 29))
        for wrong in ("31.02.2026", "29.02.2025", "11/03/2026x", "2026-13-01", "gestern", "", "03.11.2026 12:00"):
            with self.subTest(wrong=wrong):
                self.assertIsNone(parse_import_date(wrong))

    def test_german_and_english_amounts_with_their_sign(self) -> None:
        cases = {
            ("1.234,56", ","): Decimal("1234.56"),
            ("-1.234,56", ","): Decimal("-1234.56"),
            ("250,00-", ","): Decimal("-250.00"),
            ("1234,5", ","): Decimal("1234.5"),
            ("12 345,00 €", ","): Decimal("12345.00"),
            ("+89,90 EUR", ","): Decimal("89.90"),
            ("1,234.56", "."): Decimal("1234.56"),
            ("-89.90", "."): Decimal("-89.90"),
        }
        for (text, decimal), expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(parse_import_amount(text, decimal), expected)
        for text, decimal in (
            ("1.23,4", ","),
            ("12,345", ","),
            ("1,234.56", ","),
            ("1.234,56", "."),
            ("12,3a", ","),
            ("", ","),
            ("--5", ","),
        ):
            with self.subTest(wrong=text):
                self.assertIsNone(parse_import_amount(text, decimal))
        self.assertEqual(detect_decimal(["1.234,56", "-89,90"]), ",")
        self.assertEqual(detect_decimal(["1,234.56", "-89.90"]), ".")

    def test_types_in_german_and_english_and_formula_text(self) -> None:
        self.assertEqual(parse_type("Einnahme"), OPERATING_INCOME)
        self.assertEqual(parse_type("expense"), OPERATING_EXPENSE)
        self.assertEqual(parse_type("Privatentnahme"), PRIVATE_WITHDRAWAL)
        self.assertEqual(parse_type("internal_transfer"), INTERNAL_TRANSFER)
        self.assertIsNone(parse_type("Zauberei"))
        for text in ('=HYPERLINK("x")', "+1+1", "@SUM(A1)", "-cmd|' /C calc'!A0"):
            self.assertTrue(looks_like_formula(text), text)
        for text in ("-89,90", "Rechnung -17", "Müller & Söhne"):
            self.assertFalse(looks_like_formula(text), text)


class MappingTests(unittest.TestCase):
    def test_columns_are_suggested_from_german_and_english_names(self) -> None:
        self.assertEqual(suggest_mapping(_file(GERMAN).headers()), GERMAN_MAPPING)
        self.assertEqual(
            suggest_mapping(_file(ENGLISH).headers()),
            {DATE: "Date", AMOUNT: "Amount", DESCRIPTION: "Description", CATEGORY: "Category", COUNTERPARTY: "Payee"},
        )
        self.assertEqual(suggest_mapping(["Spalte A", "Spalte B"]), {})

    def test_a_mapping_needs_date_and_amount_each_column_once_and_only_columns_of_the_file(self) -> None:
        headers = ("Datum", "Betrag", "Text")
        self.assertEqual(
            check_mapping({DATE: "Datum", AMOUNT: "Betrag", TYPE: ""}, headers), {DATE: "Datum", AMOUNT: "Betrag"}
        )
        for mapping, problem in (
            ({DATE: "Datum"}, MAPPING_NEEDED),
            ({DATE: "Datum", AMOUNT: "Saldo"}, NOT_A_COLUMN),
            ({DATE: "Datum", AMOUNT: "Betrag", DESCRIPTION: "Betrag"}, SAME_COLUMN),
        ):
            with self.subTest(mapping=mapping), self.assertRaises(CashFlowError) as refused:
                check_mapping(mapping, headers)
            self.assertEqual(refused.exception.problems, {"mapping": problem})


class _ImportTestCase(_CashFlowTestCase):
    def _preview(self, text: str = GERMAN, mapping: dict | None = None, choices: Choices | None = None, **options):
        return preview_import(_file(text), mapping or GERMAN_MAPPING, ImportOptions(**options), choices)

    def _commit(self, text: str = GERMAN, mapping: dict | None = None, choices: Choices | None = None, **options):
        choices = choices or Choices()
        preview = self._preview(text, mapping, choices, **options)
        return commit_import(
            _file(text), mapping or GERMAN_MAPPING, ImportOptions(**options), choices, preview.token, True
        )


class PreviewTests(_ImportTestCase):
    def test_the_preview_reads_german_formats_and_types_and_saves_nothing(self) -> None:
        preview = self._preview()

        self.assertEqual([row.status for row in preview.rows], [READY] * 5)
        first, second, third, transfer, sale = (row.entries for row in preview.rows)
        self.assertEqual(
            (first[DATE], first[TYPE], first[AMOUNT], first[CATEGORY]),
            ("2026-11-03", OPERATING_INCOME, "1234.56", "services"),
        )
        # Without a type the sign says it: money went out.
        self.assertEqual((second[TYPE], second[AMOUNT], second[CATEGORY]), (OPERATING_EXPENSE, "89.90", "materials"))
        self.assertEqual((third[DATE], third[AMOUNT], third[CATEGORY]), ("2026-11-06", "250.00", "marketing"))
        self.assertEqual((transfer[TYPE], transfer[CATEGORY]), (INTERNAL_TRANSFER, ""))
        self.assertEqual((sale[TYPE], sale[CATEGORY]), (OPERATING_INCOME, "other_income"))
        self.assertEqual(preview.rows[4].notes[0].message, DEFAULT_CATEGORY_USED)
        self.assertEqual(find_transactions(Filter(include_deleted=True)), [])
        self.assertEqual(list_imports(), [])

    def test_wrong_cells_are_problems_of_their_row_and_never_imported(self) -> None:
        text = (
            "Datum;Betrag;Art;Kategorie;Verwendungszweck\n"
            "31.02.2026;10,00;Ausgabe;Material;a\n"
            "01.11.2026;zehn;Ausgabe;Material;b\n"
            "02.11.2026;0,00;Ausgabe;Material;c\n"
            "03.11.2026;10,00;Zauberei;Material;d\n"
            "04.11.2026;-10,00;Einnahme;Dienstleistung;e\n"
            "05.11.2026;10,00;Ausgabe;Zauberstab;f\n"
            '06.11.2026;10,00;Ausgabe;Material;=HYPERLINK("http://example.invalid")\n'
            "07.11.2026;10,00\n"
            "08.11.2026;12,00;Ausgabe;Material;ok\n"
        )
        mapping = {DATE: "Datum", AMOUNT: "Betrag", TYPE: "Art", CATEGORY: "Kategorie", DESCRIPTION: "Verwendungszweck"}

        preview = self._preview(text, mapping)

        self.assertEqual(
            [row.problems for row in preview.rows[:8]],
            [
                {DATE: BAD_IMPORT_DATE},
                {AMOUNT: BAD_IMPORT_AMOUNT},
                {AMOUNT: ZERO_AMOUNT},
                {TYPE: BAD_IMPORT_TYPE},
                {AMOUNT: SIGN_MISMATCH},
                {CATEGORY: UNKNOWN_CATEGORY},
                {DESCRIPTION: FORMULA},
                {"": ROW_CELLS},
            ],
        )
        self.assertEqual([row.status for row in preview.rows], [PROBLEM] * 8 + [READY])
        self.assertEqual([row.line for row in rows_to_import(preview, Choices())], [10])
        batch = self._commit(text, mapping)
        self.assertEqual((batch.imported, batch.left_out, batch.rows_in_file), (1, 8, 9))
        self.assertEqual([found.description for found in find_transactions()], ["ok"])

    def test_corrections_and_skipped_rows_change_what_is_imported(self) -> None:
        text = "Datum;Betrag;Verwendungszweck\n31.02.2026;-10,00;a\n01.11.2026;-20,00;b\n02.11.2026;-30,00;c\n"
        mapping = {DATE: "Datum", AMOUNT: "Betrag", DESCRIPTION: "Verwendungszweck"}
        choices = Choices(corrections={2: {DATE: "28.02.2026", DESCRIPTION: "a (korrigiert)"}}, skipped=frozenset({4}))

        preview = self._preview(text, mapping, choices)

        self.assertEqual([row.status for row in preview.rows], [READY, READY, READY])
        self.assertTrue(preview.rows[0].corrected)
        self.assertEqual(preview.rows[0].entries[DATE], "2026-02-28")
        batch = self._commit(text, mapping, choices)
        self.assertEqual((batch.imported, batch.left_out), (2, 1))
        saved = sorted(find_transactions(), key=lambda found: found.transaction_date)
        self.assertEqual(
            [(found.transaction_date, found.amount, found.description) for found in saved],
            [(date(2026, 2, 28), Decimal("10.00"), "a (korrigiert)"), (date(2026, 11, 1), Decimal("20.00"), "b")],
        )

    def test_english_amounts_need_the_point_as_decimal_separator(self) -> None:
        mapping = suggest_mapping(_file(ENGLISH).headers())
        german = self._preview(ENGLISH, mapping)
        english = self._preview(ENGLISH, mapping, decimal=".")

        self.assertEqual(german.rows[0].problems, {AMOUNT: BAD_IMPORT_AMOUNT})
        self.assertEqual([row.entries[AMOUNT] for row in english.rows], ["1234.56", "89.90"])
        with self.assertRaises(CashFlowError):
            self._preview(ENGLISH, mapping, decimal=";")


class DuplicateTests(_ImportTestCase):
    def test_the_same_file_again_is_all_possible_duplicates_and_not_imported_unless_kept(self) -> None:
        first = self._commit()

        again = self._preview()

        self.assertEqual(again.file_notes[0].message, SAME_FILE)
        self.assertEqual(dict(again.file_notes[0].values)["batch"], first.batch_id)
        self.assertEqual([row.status for row in again.rows], [DUPLICATE] * 5)
        self.assertEqual(again.rows[0].duplicates[0].message, DUPLICATE_OF_SAVED)
        with self.assertRaises(CashFlowError) as refused:
            self._commit()
        self.assertEqual(refused.exception.problems, {"": NOTHING_TO_IMPORT})
        kept = self._commit(choices=Choices(keep_duplicates=frozenset({2})))
        self.assertEqual(kept.imported, 1)
        self.assertEqual(len(find_transactions()), 6)

    def test_a_row_twice_in_the_file_and_a_saved_transaction_days_apart_are_possible_duplicates(self) -> None:
        add_transaction(_entry("2026-11-04", OPERATING_EXPENSE, "89,90", "materials", "Radteile Muster GmbH"))
        text = (
            "Datum;Betrag;Empfänger\n"
            "05.11.2026;-89,90;Radteile Muster GmbH\n"
            "20.11.2026;-89,90;Radteile Muster GmbH\n"
            "20.11.2026;-89,90;Radteile Muster GmbH\n"
            "05.11.2026;-89,90;Andere GmbH\n"
        )
        mapping = {DATE: "Datum", AMOUNT: "Betrag", COUNTERPARTY: "Empfänger"}

        preview = self._preview(text, mapping)

        self.assertEqual([row.status for row in preview.rows], [DUPLICATE, READY, DUPLICATE, READY])
        self.assertEqual(preview.rows[0].duplicates[0].message, DUPLICATE_OF_SAVED)
        self.assertEqual(
            (preview.rows[2].duplicates[0].message, dict(preview.rows[2].duplicates[0].values)),
            (DUPLICATE_OF_ROW, {"line": "3"}),
        )


class CommitTests(_ImportTestCase):
    def test_nothing_is_saved_without_confirmation_or_after_a_change(self) -> None:
        file, options, choices = _file(GERMAN), ImportOptions(), Choices()
        preview = preview_import(file, GERMAN_MAPPING, options, choices)

        with self.assertRaises(CashFlowError) as refused:
            commit_import(file, GERMAN_MAPPING, options, choices, preview.token, False)
        self.assertEqual(refused.exception.problems, {"": CONFIRMATION_NEEDED})
        for changed in (
            lambda: commit_import(file, GERMAN_MAPPING, options, Choices(skipped=frozenset({2})), preview.token, True),
            lambda: commit_import(file, GERMAN_MAPPING, ImportOptions(currency="CHF"), choices, preview.token, True),
            lambda: commit_import(
                _file(GERMAN + "13.11.2026;1,00;;x;;\n"), GERMAN_MAPPING, options, choices, preview.token, True
            ),
        ):
            with self.assertRaises(CashFlowError) as refused:
                changed()
            self.assertEqual(refused.exception.problems, {"": CHANGED_SINCE_PREVIEW})
        # Saved data that changed since the preview: a new transaction could be a duplicate.
        add_transaction(_entry("2026-11-20", OPERATING_EXPENSE, "1", "materials"))
        with self.assertRaises(CashFlowError) as refused:
            commit_import(file, GERMAN_MAPPING, options, choices, preview.token, True)
        self.assertEqual(refused.exception.problems, {"": CHANGED_SINCE_PREVIEW})
        self.assertEqual(len(find_transactions()), 1)
        self.assertEqual(list_imports(), [])

    def test_an_import_records_its_batch_file_lines_and_history(self) -> None:
        batch = self._commit()

        self.assertTrue(batch.batch_id.startswith("imp-"))
        self.assertEqual(
            (batch.filename, batch.imported, batch.left_out, batch.delimiter, batch.encoding),
            ("umsaetze.csv", 5, 0, ";", "utf-8"),
        )
        self.assertEqual(batch.sha256, _file(GERMAN).sha256)
        self.assertEqual(batch.mapping, GERMAN_MAPPING)
        self.assertEqual(list_imports(), [batch])
        saved = find_transactions()
        self.assertEqual({found.source for found in saved}, {IMPORTED})
        self.assertEqual({found.workspace_id for found in saved}, {self.business.workspace_id})
        sources = import_sources()
        lines = sorted(line for _, _, line in sources.values())
        self.assertEqual(lines, [2, 3, 4, 5, 6])
        first = next(found for found in saved if found.amount == Decimal("1234.56"))
        self.assertEqual(sources[first.transaction_id], (batch.batch_id, "umsaetze.csv", 2))
        self.assertEqual(
            transaction_history(first.transaction_id)[-1].note, f"Import {batch.batch_id}: umsaetze.csv, line 2"
        )


class RollbackTests(_ImportTestCase):
    def test_a_rollback_deletes_the_batch_with_its_reason_and_keeps_the_history(self) -> None:
        manual = add_transaction(_entry("2026-11-04", OPERATING_EXPENSE, "5", "materials"))
        batch = self._commit()

        with self.assertRaises(CashFlowError) as refused:
            rollback_import(batch.batch_id, "  ")
        self.assertEqual(refused.exception.problems, {"note": REASON_NEEDED})
        self.assertEqual(rollback_import(batch.batch_id, "Falsche Datei"), 5)

        self.assertEqual([found.transaction_id for found in find_transactions()], [manual.transaction_id])
        ids = [transaction_id for _, transaction_id in imported_rows(batch.batch_id)]
        self.assertTrue(all(get_transaction(transaction_id).deleted for transaction_id in ids))
        last = transaction_history(ids[0])[0]
        self.assertEqual((last.change, last.note), (DELETED, f"Import {batch.batch_id} rolled back: Falsche Datei"))
        rolled = list_imports()[0]
        self.assertEqual((rolled.active, rolled.rollback_note), (False, "Falsche Datei"))
        with self.assertRaises(CashFlowError) as refused:
            rollback_import(batch.batch_id, "nochmal")
        self.assertEqual(refused.exception.problems, {"": ALREADY_ROLLED_BACK})
        with self.assertRaises(CashFlowError) as refused:
            rollback_import("imp-000000000000", "gibt es nicht")
        self.assertEqual(refused.exception.problems, {"": NO_SUCH_IMPORT})
        # The file can be imported again: the rolled-back rows are no duplicates.
        again = self._preview()
        self.assertEqual((again.file_notes, [row.status for row in again.rows]), ((), [READY] * 5))

    def test_a_transaction_deleted_by_hand_stays_deleted_and_is_not_counted_twice(self) -> None:
        from document_assistant.cash_flow import delete_transaction

        batch = self._commit()
        first = imported_rows(batch.batch_id)[0][1]
        delete_transaction(first, "doppelt")

        self.assertEqual(rollback_import(batch.batch_id, "Falsche Datei"), 4)
        self.assertEqual(find_transactions(), [])

    def test_the_schema_goes_back_only_while_no_import_is_saved(self) -> None:
        business = workspace_database_path(ANNA, self.business.workspace_id)
        self._commit()

        with self.assertRaises(database.Error):
            rollback_database(business, 10)
        self.assertEqual(schema_version(business), SCHEMA_VERSION)
        self.workspace_id = create_business_workspace(ANNA, "Zweites Geschäft").workspace_id
        list_imports()
        other = workspace_database_path(ANNA, self.workspace_id)
        self.assertEqual(rollback_database(other, 10), SCHEMA_VERSION)
        self.assertEqual(schema_version(other), 10)
        self.assertEqual(list_imports(), [])
        self.assertEqual(schema_version(other), SCHEMA_VERSION)


class AuditTests(_ImportTestCase):
    def test_import_and_rollback_are_logged_without_file_name_cells_or_reason(self) -> None:
        import logging

        from document_assistant.app_log import JsonFormatter, logger

        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        level = logger.level
        logger.setLevel(logging.INFO)
        try:
            batch = self._commit()
            rollback_import(batch.batch_id, "Falsche Datei von Kurierdienst Flink")
        finally:
            logger.removeHandler(handler)
            logger.setLevel(level)

        entries = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual(
            [(entry["event"], entry["batch_id"]) for entry in entries],
            [("cash_flow_import", batch.batch_id), ("cash_flow_import_rolled_back", batch.batch_id)],
        )
        self.assertEqual((entries[0]["imported"], entries[1]["deleted"]), (5, 5))
        for secret in ("umsaetze", "Kurierdienst", "1234.56", "Falsche", "Radteile"):
            self.assertNotIn(secret, stream.getvalue())


class PaidInvoiceRollbackTests(_PaymentTestCase):
    def test_an_import_whose_transaction_pays_an_invoice_is_not_rolled_back(self) -> None:
        invoice = self._five_hundred()
        text = "Datum;Betrag;Kategorie;Empfänger\n20.11.2026;-500,00;Material;Radteile Muster GmbH\n"
        mapping = {DATE: "Datum", AMOUNT: "Betrag", CATEGORY: "Kategorie", COUNTERPARTY: "Empfänger"}
        file = _file(text)
        preview = preview_import(file, mapping)
        batch = commit_import(file, mapping, ImportOptions(), Choices(), preview.token, True)
        [(_, transaction_id)] = imported_rows(batch.batch_id)
        record_payment(invoice.document_id, "500,00", "20.11.2026", True, transaction_id=transaction_id)

        with self.assertRaises(CashFlowError) as refused:
            rollback_import(batch.batch_id, "Falsche Datei")

        self.assertEqual(refused.exception.problems, {"": IMPORT_PAYS_INVOICE})
        self.assertFalse(get_transaction(transaction_id).deleted)
        self.assertTrue(list_imports()[0].active)


class AuthorizationTests(_ImportTestCase):
    def test_personal_another_workspace_and_another_account_cannot_import_or_roll_back(self) -> None:
        batch = self._commit()
        file = _file(GERMAN)
        first = self.business.workspace_id

        self.workspace_id = None
        for action in (
            lambda: preview_import(file, GERMAN_MAPPING),
            lambda: commit_import(file, GERMAN_MAPPING, ImportOptions(), Choices(), "x", True),
            list_imports,
            lambda: rollback_import(batch.batch_id, "fremd"),
        ):
            with self.assertRaises(CashFlowError) as refused:
                action()
            self.assertEqual(refused.exception.problems, {"": NOT_BUSINESS})

        self.workspace_id = create_business_workspace(ANNA, "Zweites Geschäft").workspace_id
        self.assertEqual(list_imports(), [])
        self.assertEqual(import_sources(), {})
        with self.assertRaises(CashFlowError) as refused:
            rollback_import(batch.batch_id, "fremd")
        self.assertEqual(refused.exception.problems, {"": NO_SUCH_IMPORT})
        # The same file in the second workspace is no duplicate of the first one's rows.
        self.assertEqual([row.status for row in self._preview().rows], [READY] * 5)

        self.workspace_id = first
        self.user = BEN
        for action in (
            lambda: preview_import(file, GERMAN_MAPPING),
            list_imports,
            lambda: rollback_import(batch.batch_id, "fremd"),
        ):
            with self.assertRaises(WorkspaceAccessError):
                action()
        self.user = ANNA
        self.assertEqual(len(find_transactions()), 5)
        self.assertTrue(list_imports()[0].active)


class TableEditTests(_ImportTestCase):
    def test_edits_in_the_preview_table_become_corrections_and_choices(self) -> None:
        from document_assistant.cash_flow_import_ui import _apply_edits, _table

        self._commit()
        text = GERMAN + "31.02.2026;-5,00;;Fehler;Material;Radteile Muster GmbH\n" + "14.11.2026;-7,00;;neu;;\n"
        preview = self._preview(text)
        self.assertEqual([row.status for row in preview.rows], [DUPLICATE] * 5 + [PROBLEM, READY])
        state = {"sha256": "x", "corrections": {}, "skipped": set(), "keep": set(), "version": 0}
        before = _table(preview, state)
        self.assertEqual(list(before["import"]), [False] * 6 + [True])
        after = before.copy()
        after.loc[0, "import"] = True
        after.loc[6, "import"] = False
        after.loc[5, DATE] = "28.02.2026"

        self.assertTrue(_apply_edits(preview, before, after, state))

        self.assertEqual((state["keep"], state["skipped"], state["version"]), ({2}, {8}, 1))
        self.assertEqual(state["corrections"], {7: {DATE: "28.02.2026"}})
        choices = Choices(state["corrections"], frozenset(state["skipped"]), frozenset(state["keep"]))
        again = self._preview(text, choices=choices)
        self.assertEqual(again.rows[5].status, READY)
        self.assertEqual([row.line for row in rows_to_import(again, choices)], [2, 7])
        self.assertFalse(_apply_edits(again, _table(again, state), _table(again, state), state))


def _cash_app() -> None:
    from datetime import date

    from document_assistant.cash_flow_ui import render_cash_flow_page

    render_cash_flow_page(date(2026, 12, 3))


_PREVIEW = (
    "Buchungstag;Betrag;Verwendungszweck;Empfänger\n"
    "03.11.2026;1.234,56;Rechnung 17;Kurierdienst Flink GmbH\n"
    "31.02.2026;-5,00;Fehler;Radteile Muster GmbH\n"
)


def _preview_app() -> None:
    from document_assistant.cash_flow_csv import read_csv
    from document_assistant.cash_flow_import_ui import _mapping, _options, _render_preview

    text = (
        "Buchungstag;Betrag;Verwendungszweck;Empfänger\n"
        "03.11.2026;1.234,56;Rechnung 17;Kurierdienst Flink GmbH\n"
        "31.02.2026;-5,00;Fehler;Radteile Muster GmbH\n"
    )
    file = read_csv(text.encode("utf-8"), "umsaetze.csv")
    options = _options(file)
    _render_preview(file, _mapping(file, options), options)


@slow
class PageTests(_ImportTestCase):
    def test_the_preview_shows_each_row_and_imports_only_after_confirmation(self) -> None:
        app = self._run(AppTest.from_function(_preview_app, default_timeout=60))

        self.assertEqual(app.selectbox(key=f"cfi_map_{DATE}_{_file(_PREVIEW).sha256[:12]}_1").value, "Buchungstag")
        self.assertEqual(app.radio(key=f"cfi_decimal_{_file(_PREVIEW).sha256[:12]}").value, ",")
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual((metrics["Ready"], metrics["Need a correction"], metrics["Will be imported"]), ("1", "1", "1"))
        app = self._run(app.button(key="cfi_commit").click())
        self.assertEqual([error.value for error in app.error], [CONFIRMATION_NEEDED])
        self.assertEqual(find_transactions(), [])

        confirm = next(box for box in app.checkbox if box.key and box.key.startswith("cfi_confirm_"))
        app = self._run(confirm.check())
        app = self._run(app.button(key="cfi_commit").click())

        self.assertEqual([found.amount for found in find_transactions()], [Decimal("1234.56")])
        self.assertEqual(list_imports()[0].left_out, 1)

    def _run(self, target) -> AppTest:
        app = target.run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def test_an_import_is_listed_and_rolled_back_on_the_page_with_a_reason_and_confirmation(self) -> None:
        batch = self._commit()
        app = self._run(AppTest.from_function(_cash_app, default_timeout=60))

        self.assertIn("Imports", [header.value for header in app.subheader])
        self.assertTrue(any(batch.batch_id in expander.label for expander in app.expander))
        self.assertTrue(app.button(key=f"cfi_rollback_{batch.batch_id}").disabled)
        app = self._run(app.checkbox(key=f"cfi_sure_{batch.batch_id}").check())
        app = self._run(app.button(key=f"cfi_rollback_{batch.batch_id}").click())
        self.assertEqual([error.value for error in app.error], [REASON_NEEDED])
        self.assertEqual(len(find_transactions()), 5)

        app.text_input(key=f"cfi_reason_{batch.batch_id}").set_value("Falsche Datei")
        app = self._run(app.button(key=f"cfi_rollback_{batch.batch_id}").click())

        self.assertEqual(find_transactions(), [])
        self.assertIn(f"Rolled back import {batch.batch_id}: 5 transaction(s) deleted.", app.success[0].value)

    def test_the_reports_tab_shows_the_label_and_personal_has_no_import(self) -> None:
        self._commit()
        app = self._run(AppTest.from_function(_cash_app, default_timeout=60))

        self.assertTrue(any("not an official Anlage EÜR" in warning.value for warning in app.warning))
        self.assertEqual(app.selectbox(key="cfr_preset").value, "this_year")

        self.workspace_id = None
        app = self._run(AppTest.from_function(_cash_app, default_timeout=60))
        self.assertIn(NOT_BUSINESS, [info.value for info in app.info])


# Another tool's export: its own type names, a deposit, its own categories, a status, and planned rows.
OTHER_TOOL = (
    "Datum;Betrag;Art;Kategorie;Status;Verwendungszweck\n"
    "03.11.2026;-1.140,00;security_deposit;;actual;Mietkaution Atelier\n"
    "05.11.2026;-500,00;owner_withdrawal;;actual;Privatentnahme\n"
    "06.11.2026;350,00;Einnahme;Henna-Kunst;actual;Termin\n"
    "07.11.2026;-40,00;Ausgabe;Standgebühren;gebucht;Markt\n"
    "08.11.2026;-60,00;Ausgabe;standgebühren;actual;Markt 2\n"
    "07.12.2026;-400,00;Ausgabe;Material;planned;Planzahlung\n"
    "15.12.2026;-38,00;Ausgabe;Strom;actual;Abschlag\n"
)
OTHER_OPTIONS = ImportOptions(today=date(2026, 12, 10))


class OtherToolTests(_ImportTestCase):
    def _other(self, choices: Choices | None = None):
        file = _file(OTHER_TOOL)
        return preview_import(file, suggest_mapping(file.headers(1)), OTHER_OPTIONS, choices)

    def test_types_of_other_tools_and_deposits_are_read(self) -> None:
        self.assertEqual(parse_type("owner_withdrawal"), PRIVATE_WITHDRAWAL)
        self.assertEqual(parse_type("security_deposit"), SECURITY_DEPOSIT)
        self.assertEqual(parse_type("Mietkaution"), SECURITY_DEPOSIT)
        self.assertEqual(parse_type("Kautionsrückzahlung"), DEPOSIT_REFUND)

    def test_planned_rows_and_rows_dated_after_today_are_not_imported(self) -> None:
        self.assertEqual(suggest_mapping(_file(OTHER_TOOL).headers(1))[BOOKING_STATUS], "Status")

        preview = self._other()

        problems = {row.line: row.problems for row in preview.rows if row.problems.keys() - {CATEGORY}}
        self.assertEqual(problems, {7: {BOOKING_STATUS: PLANNED_ROW}, 8: {DATE: FUTURE_DATE}})
        # The person says the planned one was paid after all: it can be imported.
        corrected = self._other(Choices(corrections={7: {BOOKING_STATUS: "actual"}}))
        self.assertNotIn(BOOKING_STATUS, corrected.rows[5].problems)

    def test_missing_categories_are_listed_once_and_added_when_asked_for(self) -> None:
        preview = self._other()
        self.assertEqual(missing_categories(preview), [(INCOME, "Henna-Kunst"), (EXPENSE, "Standgebühren")])
        self.assertEqual(find_transactions(), [])

        added = add_missing_categories(preview)

        self.assertEqual(
            [(category.kind, category.name) for category in added],
            [(INCOME, "Henna-Kunst"), (EXPENSE, "Standgebühren")],
        )
        preview = self._other()
        self.assertEqual(missing_categories(preview), [])
        self.assertEqual([row.status for row in preview.rows], [READY] * 5 + [PROBLEM] * 2)

    def test_a_deposit_changes_the_balance_but_is_no_expense(self) -> None:
        add_missing_categories(self._other())
        preview = self._other()
        commit_import(_file(OTHER_TOOL), preview.mapping, OTHER_OPTIONS, Choices(), preview.token, True)

        sums = totals(find_transactions())["EUR"]
        self.assertEqual((sums.deposits_paid, sums.private_withdrawals), (Decimal("1140.00"), Decimal("500.00")))
        self.assertEqual((sums.operating_income, sums.operating_expense), (Decimal("350.00"), Decimal("100.00")))
        self.assertEqual(
            sums.net_change, Decimal("350.00") - Decimal("100.00") - Decimal("500.00") - Decimal("1140.00")
        )


def _other_tool_app() -> None:
    from datetime import date

    from document_assistant.cash_flow_csv import read_csv, suggest_mapping
    from document_assistant.cash_flow_import import ImportOptions
    from document_assistant.cash_flow_import_ui import _render_preview

    text = (
        "Datum;Betrag;Art;Kategorie;Status;Verwendungszweck\n"
        "03.11.2026;-1.140,00;security_deposit;;actual;Mietkaution Atelier\n"
        "05.11.2026;-500,00;owner_withdrawal;;actual;Privatentnahme\n"
        "06.11.2026;350,00;Einnahme;Henna-Kunst;actual;Termin\n"
        "07.11.2026;-40,00;Ausgabe;Standgebühren;gebucht;Markt\n"
        "08.11.2026;-60,00;Ausgabe;standgebühren;actual;Markt 2\n"
        "07.12.2026;-400,00;Ausgabe;Material;planned;Planzahlung\n"
        "15.12.2026;-38,00;Ausgabe;Strom;actual;Abschlag\n"
    )
    file = read_csv(text.encode("utf-8"), "umsaetze.csv")
    _render_preview(file, suggest_mapping(file.headers(1)), ImportOptions(today=date(2026, 12, 10)))


@slow
class OtherToolPageTests(_ImportTestCase):
    def test_the_preview_offers_to_add_the_missing_categories(self) -> None:
        app = AppTest.from_function(_other_tool_app, default_timeout=60).run()
        self.assertEqual(
            [info.value for info in app.info],
            ["2 category name(s) of the file are not among your categories: Henna-Kunst, Standgebühren."],
        )

        app = app.button(key="cfi_add_categories").click().run()

        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertEqual(app.info, [])
        self.assertEqual({metric.label: metric.value for metric in app.metric}["Ready"], "5")


if __name__ == "__main__":
    unittest.main()
