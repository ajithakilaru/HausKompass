"""The business test dataset: it is consistent, complete, and keeps its answer keys out of the documents."""

import dataclasses
import io
import json
import tempfile
import unittest
import zipfile
from decimal import Decimal
from pathlib import Path
from unittest import mock

import database_key  # noqa: F401  (a key for the temporary test databases)
from speed import slow

from document_assistant import business_dataset as ds
from document_assistant import business_dataset_cash as cash
from document_assistant import business_dataset_cash_truth as cash_truth
from document_assistant import business_dataset_export as export
from document_assistant import business_dataset_truth as truth
from document_assistant.business_dataset_cash_check import app_cash_check
from document_assistant.business_dataset_check import app_cross_check
from document_assistant.business_forms import iban_is_valid
from document_assistant.einvoice import parse_einvoice


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.files = export.build()

    def test_the_dataset_has_no_errors_and_what_was_asked_for(self) -> None:
        self.assertEqual(export.validate(), [])
        counts = json.loads(self.files["manifest.json"])["counts"]
        self.assertEqual(counts["documents"], 15)
        for name, least in export.MINIMUM.items():
            self.assertGreaterEqual(counts[name], least, name)
        kinds = {finding["finding"] for finding in truth.invoice_findings()}
        self.assertLessEqual({truth.POSSIBLE_DUPLICATE, truth.UNRESOLVED_PAYMENT, truth.MISSING_DATA}, kinds)

    def test_every_document_is_marked_synthetic_and_no_account_can_be_paid(self) -> None:
        for document in ds.DOCUMENTS:
            text = export.rendered_text(document)
            self.assertIn(ds.MARK, text, document.doc_id)
        for iban in (ds.OWN_IBAN, ds.PAINTS_IBAN, ds.SUPPLIES_IBAN):
            self.assertFalse(iban_is_valid(iban))

    def test_the_invoices_add_up_and_the_xrechnung_is_the_second_supplier_invoice(self) -> None:
        paints, supplies = ds.PAINTS_INVOICE, ds.SUPPLIES_INVOICE
        self.assertEqual((str(paints.net), str(paints.vat), str(paints.total)), ("240.00", "45.60", "285.60"))
        self.assertEqual((str(ds.EVENT_INVOICE.total), str(ds.EVENT_INVOICE.vat)), ("365.00", "0"))
        read = parse_einvoice(ds.BY_ID["D07"].xml)
        self.assertEqual((read.number, read.total, read.problems), (supplies.number, supplies.total, []))

    def test_the_answer_keys_stay_out_of_the_folder_to_upload(self) -> None:
        uploaded = [name for name in self.files if name.startswith("documents/")]
        self.assertEqual(len(uploaded), 15)
        self.assertEqual(sum(name.endswith(".xml") for name in uploaded), 1)
        for name in uploaded:
            content = self.files[name]
            for question in truth.answers():
                self.assertNotIn(question["question"].encode(), content)
                self.assertNotIn(question["question_id"].encode(), content)

    def test_the_same_code_writes_the_same_files(self) -> None:
        self.assertEqual(export.build(), self.files)
        with tempfile.TemporaryDirectory() as folder:
            export.write(Path(folder), self.files)
            manifest = json.loads((Path(folder) / "manifest.json").read_text(encoding="utf-8"))
            written = {path.relative_to(folder).as_posix() for path in Path(folder).rglob("*") if path.is_file()}
        self.assertEqual(written, set(manifest["files"]) | {"manifest.json"})
        for name in ("relationships.json", "expected_answers.jsonl", "expected_deadlines.json"):
            self.assertIn(name, written)

    def test_a_broken_relationship_is_found(self) -> None:
        broken = (*ds.RELATIONSHIPS, ("D12", "reminds_of", "D03", "kein gemeinsamer Wert", ""))
        with mock.patch.object(ds, "RELATIONSHIPS", broken):
            checks = {issue.check for issue in export.validate()}
        self.assertEqual(checks, {"relationships"})

    def test_the_cash_history_has_what_was_asked_for_and_agrees_with_itself(self) -> None:
        self.assertEqual(cash_truth.validate(), [])
        truth_file = json.loads(self.files["ground_truth/cash_flow_truth.json"])
        months = [row["month"] for row in truth_file["monthly"]]
        self.assertEqual((months[0], months[-1], len(months)), ("2024-01", "2026-11", 35))
        self.assertTrue(truth_file["negative_months"]["net_cash_flow_below_0"])
        self.assertEqual(len(cash.MANUAL), 3)
        self.assertEqual(
            {row["number"]: row["status"] for row in truth_file["reconciliation"]},
            {"NF-2026-0418": "open", "AB-2026-1107": "open", "2026-007": "paid", "2026-011": "partly_paid"},
        )
        self.assertEqual(truth_file["outstanding"]["receivables"]["total"], "130.00")
        # Owner money is in no operating figure.
        year = truth_file["yearly"]["2026"]
        self.assertEqual(
            sum(Decimal(total) for total in year["categories"]["income"].values()), Decimal(year["operating_income"])
        )
        self.assertNotEqual(year["cash_received"], year["operating_income"])
        self.assertEqual(sum(1 for _ in self.files["expected_cash_answers.jsonl"].splitlines()), 16)

    def test_a_cash_history_that_does_not_follow_the_lease_is_found(self) -> None:
        changed = tuple(
            dataclasses.replace(entry, amount=entry.amount + 1) if entry.category == "rent" else entry
            for entry in cash.ENTRIES
        )
        with mock.patch.object(cash, "ENTRIES", changed), mock.patch.object(cash_truth, "ENTRIES", changed):
            issues = cash_truth.validate()
        self.assertIn("The rent does not follow the lease (from the move, rent and service charge).", issues)

    def test_the_zip_is_the_same_every_time_and_holds_the_cash_files_and_the_limitations(self) -> None:
        first = export.zip_bytes(self.files)
        self.assertEqual(export.zip_bytes(export.build()), first)
        with zipfile.ZipFile(io.BytesIO(first)) as bundle:
            names = bundle.namelist()
            self.assertEqual({info.date_time for info in bundle.infolist()}, {export.ZIP_TIME})
        self.assertEqual(names, sorted(names))
        for name in (cash.HISTORY_FILE, cash.NOVEMBER_FILE, "manual_entries.json"):
            self.assertIn(f"business_dataset/cash_flow/{name}", names)
        self.assertIn("business_dataset/LIMITATIONS.md", names)

    @slow
    def test_the_app_shows_the_cash_history_as_the_keys_expect(self) -> None:
        differences = [row for row in app_cash_check() if not row["agrees"]]
        self.assertEqual(differences, [])

    @slow
    def test_the_app_reads_the_invoices_of_the_dataset_as_the_keys_expect(self) -> None:
        rows = {row["check"]: row for row in app_cross_check()}
        for check in ("D03 invoice figures", "D07 invoice figures", "possible duplicates", "D06 invoice findings"):
            self.assertTrue(rows[check]["agrees"], rows[check])


if __name__ == "__main__":
    unittest.main()
