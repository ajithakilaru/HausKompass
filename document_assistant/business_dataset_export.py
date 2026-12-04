"""Check the business test dataset and write it to a folder.

    uv run python -m document_assistant.business_dataset_export
    uv run python -m document_assistant.business_dataset_export --out my-folder --app-check

What is written (default: evaluation/business_dataset/):

    documents/                         the fifteen files: the folder to upload
    cash_flow/                         the cash history 2024 to November 2026: two CSV files to
                                       import and the three entries to make by hand
    metadata/                          one JSON per document: what it is, from whom, its checksum
    ground_truth/                      the scenario's figures, the lines of every document, the
                                       insurance and form-filling cases, the validation report
    relationships.json                 how the documents refer to each other
    expected_answers.jsonl             questions and expected answers
    expected_deadlines.json
    expected_invoice_findings.json
    expected_cash_answers.jsonl        questions about the cash history, the tool and figures that answer them
    ground_truth/cash_flow_truth.json  monthly, yearly, category, and year-over-year figures, open
                                       invoices, reconciliation, the duplicate and missing-data cases
    LIMITATIONS.md                     what the dataset and its evaluation do not show
    manifest.json                      every file with its checksum, and the counts

The answer keys never go into documents/. The same code writes the same
files, byte for byte. Nothing is written when a check finds an error.

--app-check also runs the documents and the cash history through
HausKompass Business in a temporary database and writes what the app
shows next to what is expected (evaluation_results/). That is a look at
the app, not a check of the dataset: a difference there is a finding
about the app.

--zip also writes everything as one ZIP file (default:
evaluation/business_dataset.zip) with fixed dates and order, so the same
files give the same ZIP, byte for byte.
"""

import argparse
import hashlib
import io
import json
import re
import shutil
import sys
import zipfile
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

from document_assistant import business_dataset as ds
from document_assistant import business_dataset_cash as cash
from document_assistant import business_dataset_cash_truth as cash_truth
from document_assistant import business_dataset_truth as truth
from document_assistant.business_dataset import BY_ID, DOCUMENTS, Document
from document_assistant.business_forms import iban_is_valid
from document_assistant.einvoice import EInvoiceError, parse_einvoice
from document_assistant.pdf_reader import PdfDocumentError, extract_pdf_text

PROJECT_DIRECTORY = Path(__file__).resolve().parent.parent
DEFAULT_FOLDER = PROJECT_DIRECTORY / "evaluation" / "business_dataset"
DEFAULT_ZIP = PROJECT_DIRECTORY / "evaluation" / "business_dataset.zip"
DOCUMENTS_FOLDER, METADATA_FOLDER, TRUTH_FOLDER = "documents", "metadata", "ground_truth"
CASH_FOLDER, RESULTS_FOLDER = "cash_flow", "evaluation_results"
# What the task asks for at least.
MINIMUM = {"answers": 25, "deadlines": 8, "invoice_findings": 5, "insurance_cases": 3, "form_cases": 5}
ZIP_TIME = (2026, 12, 3, 0, 0, 0)
LIMITATIONS = """\
# Remaining limitations of the HausKompass Business test dataset

Synthetic data for testing. Not legal, tax, or accounting advice; no certification of any kind.

## The dataset

- One fictional business (a sole trader under the small-business rule, no employees, EUR only).
  No VAT returns, payroll, loans, foreign currency, bank fees, or refunds.
- The cash history is made by rules (business_dataset_cash.py): seasonal, but smoother than a
  real business. No opening balance is set, so no closing balance is tested.
- The CSV files have one bank-like layout (semicolon, German dates and amounts). Other bank
  exports (MT940, CAMT, other column names) are not covered.
- Only two customer invoices have payments in the history; the other service income has no
  invoice documents behind it, as for takings in cash. Monthly materials are paid without
  invoice documents; the two supplier invoices of the documents stay unpaid.
- The lease deposit is missing on purpose; no case tests a payment that turns up later.

## The evaluation

- The chat model is not run. Each cash question is checked by calling the assistant's tool with
  the arguments of the expected answer. Whether a model picks that tool and those arguments, and
  how it words the answer, is checked only with scripted replies in the end-to-end tests.
- The embeddings are word counts, not a model; search quality is not measured.
- The sign-in (OpenID Connect) is stood in for by a named identity.
- Charts are checked through the data they are drawn from, not as pictures.
- The report PDFs are checked for being reproducible and for their manifest, not for layout.
- Deadline reminders are checked as the deadlines the app finds in the documents; no reminder
  is sent (the app sends no e-mail or push message).
- The evaluation runs on one computer with SQLite; it is not a load or concurrency test.
"""
MOST_CHARACTERS = 95
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?\d{4}){4,7}(?: ?\d{1,3})?\b")
_INVOICES = {"D03": ds.PAINTS_INVOICE, "D04": ds.SUPPLIES_INVOICE, "D05": ds.EVENT_INVOICE, "D06": ds.WEDDING_INVOICE}
# Documents that name both addresses of the business, because they are about the move or made before it.
_BOTH_ADDRESSES = ("D11", "D14")


class DatasetError(RuntimeError):
    """The dataset has errors and was not written."""


@dataclass(frozen=True)
class Issue:
    check: str
    where: str
    message: str


def rendered_text(document: Document) -> str:
    """The text of a document as a reader gets it: of the PDF as the app extracts it, of the XML as it is."""
    if document.xml is not None:
        return document.xml.decode("utf-8")
    return extract_pdf_text(ds.pdf(document))


def _keys() -> dict[str, list[dict]]:
    return {
        "answers": truth.answers(),
        "deadlines": truth.deadlines(),
        "invoice_findings": truth.invoice_findings(),
        "insurance_cases": truth.insurance_cases(),
        "form_cases": truth.form_cases(),
    }


def _check_documents(texts: dict[str, str]) -> list[Issue]:
    issues = []
    if len(DOCUMENTS) != 15 or len({document.filename for document in DOCUMENTS}) != 15:
        issues.append(Issue("documents", "", "There are not fifteen documents with fifteen file names."))
    for document in DOCUMENTS:
        text, where = texts[document.doc_id], document.doc_id
        if ds.MARK not in text:
            issues.append(Issue("synthetic mark", where, "The document does not say that it is synthetic."))
        if ds.OWNER not in text and ds.BUSINESS not in text:
            issues.append(Issue("identity", where, "Neither the owner nor the business is named."))
        for line in document.lines:
            if len(line) > MOST_CHARACTERS:
                issues.append(Issue("layout", where, f"A line is too long for the page: {line[:40]}"))
            elif line and line not in text:
                issues.append(Issue("layout", where, f"A line is not in the PDF as written: {line[:40]}"))
        for number in re.findall(r"Steuernummer: (\S+)", text):
            if number != ds.TAX_NUMBER:
                issues.append(Issue("identity", where, f"Another tax number is named: {number}"))
        for iban in _IBAN.findall(text):
            if iban[2:4] != "00" or iban_is_valid(iban):
                issues.append(Issue("bank identifiers", where, f"{iban} could be a payable account."))
        if document.doc_id not in _BOTH_ADDRESSES and document.xml is None:
            now = ds.NEW_STREET if document.written_on >= ds.MOVED_ON else ds.FIRST_STREET
            other = ds.FIRST_STREET if now == ds.NEW_STREET else ds.NEW_STREET
            if now not in text or other in text:
                issues.append(
                    Issue("address", where, f"The business's address is not the one of {document.written_on}.")
                )
    return issues


def _check_invoices(texts: dict[str, str]) -> list[Issue]:
    issues = []
    for doc_id, invoice in _INVOICES.items():
        text = texts[doc_id]
        if invoice.net != sum((item.amount for item in invoice.items), Decimal(0)):
            issues.append(Issue("invoice sums", doc_id, "The items do not add up to the net amount."))
        if invoice.vat_rate is not None and invoice.vat != (invoice.net * invoice.vat_rate).quantize(ds.CENT):
            issues.append(Issue("invoice sums", doc_id, "The tax is not the rate of the net amount."))
        if invoice.total != invoice.net + invoice.vat or ds.euro(invoice.total) not in text:
            issues.append(Issue("invoice sums", doc_id, "The total is not net plus tax, or is not in the document."))
        if (invoice.vat_rate is None) != ("§ 19 UStG" in text) or (
            invoice.vat_rate is None and "Umsatzsteuer 19" in text
        ):
            issues.append(Issue("tax treatment", doc_id, "VAT and the note on § 19 UStG do not fit each other."))
        if not invoice.issued <= invoice.due or (invoice.service_date and invoice.service_date > invoice.issued):
            issues.append(Issue("dates", doc_id, "The service, invoice, and due dates are not in order."))
    try:
        read = parse_einvoice(BY_ID["D07"].xml or b"")
    except EInvoiceError as error:
        return [*issues, Issue("xml", "D07", f"The XRechnung cannot be read: {error}")]
    same = ds.SUPPLIES_INVOICE
    if read.problems:
        issues.append(Issue("xml", "D07", f"The XRechnung has problems: {read.problems[0]}"))
    if (read.number, read.net, read.tax, read.total) != (same.number, same.net, same.vat, same.total):
        issues.append(Issue("xml", "D07", "The XRechnung does not carry the figures of the PDF invoice."))
    if not ds.PAINTS_INVOICE.due < ds.REMINDED_ON or not ds.REMINDER_DUE > ds.REMINDED_ON:
        issues.append(Issue("dates", "D08", "The reminder does not come after the invoice's due date."))
    return issues


def _check_relationships(texts: dict[str, str]) -> list[Issue]:
    issues = []
    linked = set()
    for origin, kind, target, shared, _ in ds.RELATIONSHIPS:
        where = f"{origin} {kind} {target}"
        if origin not in BY_ID or target not in BY_ID or origin == target:
            issues.append(Issue("relationships", where, "A document of the relationship does not exist."))
            continue
        linked |= {origin, target}
        if any(shared.casefold() not in texts[doc_id].casefold() for doc_id in (origin, target)):
            issues.append(Issue("relationships", where, f"“{shared}” does not stand in both documents."))
        if BY_ID[origin].written_on < BY_ID[target].written_on:
            issues.append(Issue("relationships", where, "The document is older than the one it refers to."))
    for document in DOCUMENTS:
        if (document.doc_id in linked) == (document.doc_id in ds.STANDALONE):
            issues.append(Issue("relationships", document.doc_id, "Linked and standalone do not fit what is declared."))
    return issues


def _check_keys(texts: dict[str, str], keys: dict[str, list[dict]]) -> list[Issue]:
    issues = []
    for name, least in MINIMUM.items():
        if len(keys[name]) < least:
            issues.append(Issue("answer keys", name, f"{len(keys[name])} cases, {least} are needed."))
    for cases in keys.values():
        for case in cases:
            where = next(str(value) for key, value in case.items() if key.endswith("_id"))
            for found in case["sources"]:
                if found["doc_id"] not in BY_ID or found["passage"] not in texts[found["doc_id"]]:
                    issues.append(
                        Issue(
                            "answer keys", where, f"A quoted line is not in {found['doc_id']}: {found['passage'][:50]}"
                        )
                    )
    for question in keys["answers"]:
        where = question["question_id"]
        if any(fact not in question["expected_answer"] for fact in question["answer_facts"]):
            issues.append(Issue("answer keys", where, "An answer fact is not in the expected answer."))
        for document in DOCUMENTS:
            said = texts[document.doc_id]
            if question["question"] in said or where in said or question["expected_answer"] in said:
                issues.append(Issue("leakage", where, f"The question or its answer stands in {document.doc_id}."))
    for deadline in keys["deadlines"]:
        due = deadline["due_date"]
        if due and not any(
            text in found["passage"] for found in deadline["sources"] for text in (due, ds.day(date.fromisoformat(due)))
        ):
            issues.append(Issue("answer keys", deadline["deadline_id"], "The due date is not in the quoted line."))
        if (due is None) != (deadline["status"] == truth.MANUAL_REVIEW):
            issues.append(Issue("answer keys", deadline["deadline_id"], "Status and date do not fit each other."))
    kinds = {finding["finding"] for finding in keys["invoice_findings"]}
    for needed in (truth.POSSIBLE_DUPLICATE, truth.UNRESOLVED_PAYMENT, truth.MISSING_DATA):
        if needed not in kinds:
            issues.append(Issue("scenario", needed, "The scenario's invoice case is missing."))
    if truth.CONFIRMED_EXCLUSION not in {case["expected_result"] for case in keys["insurance_cases"]}:
        issues.append(Issue("scenario", "insurance", "No case rests on an exclusion."))
    if not ds.NEW_PREMIUM > ds.PREMIUM or ds.euro(ds.NEW_PREMIUM) not in texts["D10"]:
        issues.append(Issue("scenario", "D10", "The price increase is not in the adjustment."))
    if "Leistungsdatum" in texts["D06"] or "Umsatzsteuer-Identifikationsnummer wurde nicht erteilt" not in texts["D02"]:
        issues.append(Issue("scenario", "D06", "The missing-data cases are not as the answer keys say."))
    return issues


def validate() -> list[Issue]:
    """Everything wrong with the documents, their relationships, and the answer keys; empty when nothing is."""
    try:
        texts = {document.doc_id: rendered_text(document) for document in DOCUMENTS}
    except PdfDocumentError as error:
        return [Issue("documents", "", f"A PDF cannot be read: {error}")]
    return [
        *_check_documents(texts),
        *_check_invoices(texts),
        *_check_relationships(texts),
        *_check_keys(texts, _keys()),
        *(Issue("cash", "", message) for message in cash_truth.validate()),
    ]


def _json(content: object) -> bytes:
    return (json.dumps(content, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _metadata(document: Document, content: bytes) -> dict:
    related = [
        {"relationship": kind, "direction": "to", "doc_id": target, "document": BY_ID[target].filename}
        for origin, kind, target, _, _ in ds.RELATIONSHIPS
        if origin == document.doc_id
    ] + [
        {"relationship": kind, "direction": "from", "doc_id": origin, "document": BY_ID[origin].filename}
        for origin, kind, target, _, _ in ds.RELATIONSHIPS
        if target == document.doc_id
    ]
    return {
        "doc_id": document.doc_id,
        "filename": document.filename,
        "format": "XRechnung (UBL XML)" if document.is_xml else "PDF",
        "kind": document.kind,
        "expected_category": document.category,
        "expected_direction": document.direction,
        "sender": document.sender,
        "recipient": document.recipient,
        "written_on": document.written_on.isoformat(),
        "reference": document.reference,
        "form_fields": list(document.form_fields),
        "synthetic": True,
        "related_documents": related,
        "sha256": hashlib.sha256(content).hexdigest(),
    }


def _scenario() -> dict:
    def invoice(found: ds.Invoice) -> dict:
        return {
            "number": found.number,
            "seller": found.seller.name,
            "issued": found.issued.isoformat(),
            "service_date": found.service_date.isoformat() if found.service_date else None,
            "due": found.due.isoformat(),
            "items": [
                {
                    "text": item.text,
                    "quantity": item.quantity,
                    "unit_price": str(item.unit_price),
                    "amount": str(item.amount),
                }
                for item in found.items
            ],
            "net": str(found.net),
            "vat_rate": str(found.vat_rate) if found.vat_rate is not None else None,
            "vat": str(found.vat),
            "total": str(found.total),
        }

    return {
        "note": "Hidden ground truth of a fictional business. Not part of any document; not to be uploaded.",
        "as_of": ds.AS_OF.isoformat(),
        "business": {
            "name": ds.BUSINESS,
            "owner": ds.OWNER,
            "federal_state": "Baden-Württemberg",
            "type": "Gewerbetreibende Einzelunternehmerin",
            "employees": 0,
            "activity": ds.ACTIVITY,
            "started_on": ds.STARTED_ON.isoformat(),
            "small_business_rule": "§ 19 UStG, for this fictional scenario",
            "tax_number": ds.TAX_NUMBER,
            "vat_id": None,
            "first_address": f"{ds.FIRST_STREET}, {ds.TOWN}",
            "address_since_move": f"{ds.NEW_STREET}, {ds.TOWN}",
            "moved_on": ds.MOVED_ON.isoformat(),
        },
        "invoices": {doc_id: invoice(found) for doc_id, found in _INVOICES.items()},
        "liability_policy": {
            "number": ds.POLICY_NUMBER,
            "begins": ds.POLICY_BEGINS.isoformat(),
            "renews_on": ds.POLICY_RENEWS.isoformat(),
            "cancel_by": ds.POLICY_CANCEL_BY.isoformat(),
            "sum_insured": str(ds.COVER),
            "deductible": str(ds.DEDUCTIBLE),
            "premium": str(ds.PREMIUM),
            "premium_from_renewal": str(ds.NEW_PREMIUM),
            "exclusions": ["Mietsachschäden an gemieteten Räumen", "Farbstoffe ohne dermatologische Prüfung"],
        },
        "lease": {
            "number": ds.LEASE_NUMBER,
            "begins": ds.MOVED_ON.isoformat(),
            "ends": ds.LEASE_ENDS.isoformat(),
            "rent": str(ds.RENT),
            "service_charge": str(ds.SERVICE_CHARGE),
            "deposit": str(ds.DEPOSIT),
            "required_sum_insured": str(ds.REQUIRED_COVER),
        },
        "software_subscription": {
            "number": ds.SOFTWARE_NUMBER,
            "begins": ds.SOFTWARE_BEGINS.isoformat(),
            "monthly_net": str(ds.SOFTWARE_NET),
            "minimum_term_ends": ds.SOFTWARE_TERM_ENDS.isoformat(),
            "cancel_by": ds.SOFTWARE_CANCEL_BY.isoformat(),
        },
        "built_in_cases": {
            "possible_duplicate": ["D04", "D07"],
            "unresolved_payment": ["D03", "D08"],
            "missing_data": ["D06: no service date", "no VAT ID anywhere (D02 says none was issued)"],
            "insurance_exclusions": ["D09"],
            "price_increase": ["D10"],
        },
    }


def build() -> dict[str, bytes]:
    """Every file of the dataset by its path. Raises DatasetError when a check finds an error."""
    issues = validate()
    if issues:
        first = issues[0]
        raise DatasetError(f"{len(issues)} problems, the first: {first.check} {first.where}: {first.message}")
    keys = _keys()
    files: dict[str, bytes] = {}
    for document in DOCUMENTS:
        content = ds.file_bytes(document)
        files[f"{DOCUMENTS_FOLDER}/{document.filename}"] = content
        files[f"{METADATA_FOLDER}/{Path(document.filename).stem}.json"] = _json(_metadata(document, content))
    files["relationships.json"] = _json(
        {
            "documents": [
                {"doc_id": document.doc_id, "document": document.filename, "kind": document.kind}
                for document in DOCUMENTS
            ],
            "relationships": [
                {"from": origin, "relationship": kind, "to": target, "both_state": shared, "why": why}
                for origin, kind, target, shared, why in ds.RELATIONSHIPS
            ],
            "standalone": list(ds.STANDALONE),
        }
    )
    files["expected_answers.jsonl"] = "".join(
        json.dumps(question, ensure_ascii=False) + "\n" for question in keys["answers"]
    ).encode("utf-8")
    files["expected_deadlines.json"] = _json({"as_of": ds.AS_OF.isoformat(), "deadlines": keys["deadlines"]})
    files["expected_invoice_findings.json"] = _json(keys["invoice_findings"])
    files[f"{TRUTH_FOLDER}/scenario.json"] = _json(_scenario())
    files[f"{TRUTH_FOLDER}/expected_insurance_findings.json"] = _json(keys["insurance_cases"])
    files[f"{TRUTH_FOLDER}/expected_form_fields.json"] = _json(keys["form_cases"])
    for name, content in cash.files().items():
        files[f"{CASH_FOLDER}/{name}"] = content
    files[f"{CASH_FOLDER}/manual_entries.json"] = _json(
        {
            "note": "Enter these by hand on the Cash flow page, after importing the first file and before the second.",
            "entries": [cash.manual_entries(entry) for entry in cash.MANUAL],
        }
    )
    files[f"{TRUTH_FOLDER}/cash_flow_truth.json"] = _json(cash_truth.truth())
    files["expected_cash_answers.jsonl"] = "".join(
        json.dumps(answer, ensure_ascii=False) + "\n" for answer in cash_truth.expected_answers()
    ).encode("utf-8")
    files["LIMITATIONS.md"] = LIMITATIONS.encode("utf-8")
    files[f"{TRUTH_FOLDER}/document_lines.json"] = _json(
        {document.filename: list(document.lines) for document in DOCUMENTS if not document.is_xml}
    )
    files[f"{TRUTH_FOLDER}/validation_report.json"] = _json(
        {
            "errors": 0,
            "checked": [
                "every document says that it is synthetic and names the owner or the business",
                "every line of a PDF stands in the PDF as written",
                "one tax number; every IBAN has the check digits 00 and fails the IBAN check",
                "the business's address on each letter is the one of its date",
                "invoice items, net, tax, and total add up; the XRechnung carries the figures of its PDF",
                "each relationship: both documents exist, state what links them, and are in order of time",
                "every quoted line of every answer key stands in its document",
                "no question, question ID, or expected answer stands in a document",
                "the cash history has every month from January 2024 to November 2026, five or more entries each",
                "service income is seasonal; materials and marketing rise each year; some months are negative",
                "premium, rent, and subscription payments follow the policy, the lease, and the subscription",
                "2026-007 is paid, 2026-011 partly paid, NF-2026-0418 and AB-2026-1107 unpaid",
                "the CSV files and the entries by hand add up to the history; one row is a duplicate",
                "each month's net cash flow is cash received less cash paid",
            ],
        }
    )
    files["manifest.json"] = _json(
        {
            "dataset": "HausKompass Business test dataset: Muster Kreativstudio (fictional)",
            "synthetic": True,
            "as_of": ds.AS_OF.isoformat(),
            "upload_only": [f"{DOCUMENTS_FOLDER}/", f"{CASH_FOLDER}/ (import the CSV files, enter the rest by hand)"],
            "never_upload": [f"{METADATA_FOLDER}/", f"{TRUTH_FOLDER}/", "relationships.json", "expected_*"],
            "counts": {"documents": len(DOCUMENTS), "relationships": len(ds.RELATIONSHIPS)}
            | {name: len(cases) for name, cases in keys.items()}
            | {"cash_transactions": len(cash.ENTRIES), "cash_answers": len(cash_truth.expected_answers())},
            "not_listed": f"{RESULTS_FOLDER}/ is written by --app-check: it is about the app, not the dataset.",
            "files": {name: hashlib.sha256(content).hexdigest() for name, content in sorted(files.items())},
        }
    )
    return files


def write(folder: Path, files: dict[str, bytes]) -> None:
    """Write the files into the folder, replacing what the dataset wrote there before."""
    for name in (DOCUMENTS_FOLDER, METADATA_FOLDER, TRUTH_FOLDER, CASH_FOLDER, RESULTS_FOLDER):
        if (folder / name).is_dir():
            shutil.rmtree(folder / name)
    for name, content in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def zip_bytes(files: dict[str, bytes]) -> bytes:
    """Every file in one ZIP, in name order, with one fixed date: the same files give the same bytes."""
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(files):
            info = zipfile.ZipInfo(f"business_dataset/{name}", ZIP_TIME)
            info.external_attr = 0o644 << 16
            archive.writestr(info, files[name], zipfile.ZIP_DEFLATED)
    return output.getvalue()


def results(document_rows: list[dict], cash_rows: list[dict]) -> dict[str, bytes]:
    """The files of evaluation_results/: a summary by area, every check, and the differences."""
    areas: dict[str, list[int]] = {}
    for row in cash_rows:
        counted = areas.setdefault(row["area"], [0, 0])
        counted[0] += row["agrees"]
        counted[1] += 1
    summary = {
        "note": "What HausKompass Business showed for the dataset, run in a temporary folder with no model.",
        "as_of": ds.AS_OF.isoformat(),
        "documents": {"agree": sum(row["agrees"] for row in document_rows), "checks": len(document_rows)},
        "cash_flow": {"agree": sum(row["agrees"] for row in cash_rows), "checks": len(cash_rows)},
        "cash_flow_by_area": {area: {"agree": agree, "checks": total} for area, (agree, total) in areas.items()},
        "differences": [row for row in (*document_rows, *cash_rows) if not row["agrees"]],
    }
    return {
        f"{RESULTS_FOLDER}/summary.json": _json(summary),
        f"{RESULTS_FOLDER}/document_checks.json": _json(document_rows),
        f"{RESULTS_FOLDER}/cash_flow_checks.json": _json(cash_rows),
    }


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the business test dataset and write it to a folder.")
    parser.add_argument("--out", type=Path, default=DEFAULT_FOLDER, help="Folder to write to.")
    parser.add_argument(
        "--app-check", action="store_true", help="Also run the dataset through HausKompass Business and compare."
    )
    parser.add_argument(
        "--zip", nargs="?", type=Path, const=DEFAULT_ZIP, default=None, help="Also write everything as one ZIP file."
    )
    options = parser.parse_args(arguments)
    try:
        files = build()
    except DatasetError as error:
        print(f"FAILED: {error}")
        return 1
    if options.app_check:
        from document_assistant.business_dataset_cash_check import app_cash_check
        from document_assistant.business_dataset_check import app_cross_check

        rows, cash_rows = app_cross_check(), app_cash_check()
        files |= results(rows, cash_rows)
        for name, found in (("documents", rows), ("cash history", cash_rows)):
            agree = sum(row["agrees"] for row in found)
            print(f"{name}: HausKompass Business agrees with {agree} of {len(found)} expectations")
            for row in found:
                if not row["agrees"]:
                    print(f"  DIFF  {row['check']}: expected {row['expected']}, found {row['found']}")
    write(options.out, files)
    if options.zip:
        options.zip.parent.mkdir(parents=True, exist_ok=True)
        options.zip.write_bytes(zip_bytes(files))
        print(f"Wrote {options.zip}")
    counts = json.loads(files["manifest.json"])["counts"]
    print(f"Wrote {len(files)} files to {options.out}")
    print(", ".join(f"{number} {name.replace('_', ' ')}" for name, number in counts.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
