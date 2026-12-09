"""The forms of a business workspace: their fields, what fills them, and when they may be exported.

Five forms for a German Einzelunternehmen. Their fields are fixed here, in
code, so no model is asked which fields a form has. The values come from
facts (business_form_facts.py): the business profile and documents of the
workspace, each with its source. This module decides, for every field,
which of these it is:

- Prefilled: the sources agree, and one of them is the profile or a
  document a person has confirmed.
- Awaiting confirmation: the only source is a document nobody has
  confirmed, or the field is one a person must confirm (a new address).
- Conflicting: the sources give different values. A person chooses.
- Missing: no source has a value. Nothing is made up: a tax number, an
  IBAN, or an ID that is not known stays empty.
- Entered by you / Confirmed by you: what a person typed or confirmed.

A form can be exported only when nothing is conflicting or awaiting
confirmation, every needed field is filled, every value is well-formed,
and the person has said they reviewed it. export_blockers() says what is
in the way; the exports refuse otherwise.

The layout of GewA 1 and GewA 2 is that of Anlage 1 and 2 of the
Gewerbeanzeigeverordnung, read from the scans published at
gesetze-im-internet.de (GEWA_SOURCE). A Gewerbeamt may hand out its own
print of it. The Fragebogen zur steuerlichen Erfassung is filed in ELSTER
only: for it there is a worksheet to prepare the entries, and no PDF.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date

from document_assistant.business_form_specs import CHOICE, TEXT, FormFieldSpec, FormSpec
from document_assistant.business_profile import (
    _EMAIL,
    _PHONE,
    _POSTAL_CODE,
    _VAT_ID,
    BAD_EMAIL,
    BAD_PHONE,
    BAD_POSTAL_CODE,
    BAD_TAX_NUMBER,
    BAD_VAT_ID,
    NEEDED,
    VAT_ID_TYPO,
    vat_id_check_digit_fits,
)
from document_assistant.form_filling import (
    PdfField,
    fill_in_sheet,
    fill_pdf_form,
    pdf_form_fields,
    split_address,
)

PREFILLED = "prefilled"
MISSING = "missing"
CONFLICTING = "conflicting"
AWAITING = "awaiting_confirmation"
CONFIRMED = "confirmed"
ENTERED = "entered"
# In English; translated where they are shown.
STATUS_LABELS = {
    PREFILLED: "Prefilled",
    MISSING: "Missing",
    CONFLICTING: "Conflicting",
    AWAITING: "Awaiting confirmation",
    CONFIRMED: "Confirmed by you",
    ENTERED: "Entered by you",
}

BAD_IBAN = "This is not a valid IBAN: its length or its check digits do not fit."
BAD_FORM_DATE = "Enter a date as DD.MM.YYYY."
BAD_ADDRESS = "Enter street, house number, 5-digit postal code, and town."
BAD_NUMBER = "Enter a whole number."
PROBLEMS = (BAD_IBAN, BAD_FORM_DATE, BAD_ADDRESS, BAD_NUMBER)

BLOCK_CONFLICT = "Choose and confirm a value where the sources differ: {fields}."
BLOCK_AWAITING = "Confirm these values: {fields}."
BLOCK_NEEDED = "Fill in these fields: {fields}."
BLOCK_INVALID = "Correct these values: {fields}."
BLOCK_REVIEW = "Say that you have reviewed the form."
BLOCKERS = (BLOCK_CONFLICT, BLOCK_AWAITING, BLOCK_NEEDED, BLOCK_INVALID, BLOCK_REVIEW)


@dataclass(frozen=True)
class Candidate:
    """A value a source gives for a fact."""

    value: str
    # "Business profile", or the file name of a document.
    source: str
    document_id: str = ""
    page: int | None = None
    quote: str = ""
    # From the profile, or from a document a person has confirmed.
    confirmed: bool = False


@dataclass(frozen=True)
class FieldState:
    spec: FormFieldSpec
    status: str
    value: str
    # The different values the sources give, each with its sources.
    candidates: tuple[Candidate, ...] = ()
    # What is wrong with the value; one of the problem messages.
    problem: str = ""

    @property
    def blocking(self) -> bool:
        return self.status in (CONFLICTING, AWAITING) or bool(self.problem)


def _valid_date(value: str) -> bool:
    match = re.fullmatch(r"(\d{1,2})\.(\d{1,2})\.(\d{4})", value)
    if match is None:
        return False
    try:
        date(int(match.group(3)), int(match.group(2)), int(match.group(1)))
    except ValueError:
        return False
    return True


def iban_is_valid(value: str) -> bool:
    """Whether an IBAN is well-formed: its length for Germany, and its check digits (ISO 13616, mod 97)."""
    iban = re.sub(r"\s", "", value).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", iban) or (iban.startswith("DE") and len(iban) != 22):
        return False
    moved = iban[4:] + iban[:4]
    return int("".join(str(int(character, 36)) for character in moved)) % 97 == 1


def _vat_id_problem(value: str) -> str:
    vat_id = re.sub(r"[\s.]", "", value).upper()
    if not _VAT_ID.fullmatch(vat_id):
        return BAD_VAT_ID
    return "" if vat_id_check_digit_fits(vat_id) else VAT_ID_TYPO


BAD_TAX_ID = "A tax identification number has 11 digits."
_CHECKS = {
    "postal_code": lambda value: "" if _POSTAL_CODE.fullmatch(value) else BAD_POSTAL_CODE,
    "date": lambda value: "" if _valid_date(value) else BAD_FORM_DATE,
    "address": lambda value: "" if split_address(value) else BAD_ADDRESS,
    "tax_number": lambda value: (
        "" if re.fullmatch(r"[\d\s/]+", value) and len(re.sub(r"\D", "", value)) in (10, 11, 13) else BAD_TAX_NUMBER
    ),
    "tax_id": lambda value: "" if re.fullmatch(r"\d{11}", re.sub(r"\s", "", value)) else BAD_TAX_ID,
    "vat_id": _vat_id_problem,
    "iban": lambda value: "" if iban_is_valid(value) else BAD_IBAN,
    "email": lambda value: "" if _EMAIL.fullmatch(value) else BAD_EMAIL,
    "phone": lambda value: "" if _PHONE.fullmatch(value) and len(re.sub(r"\D", "", value)) >= 6 else BAD_PHONE,
    "number": lambda value: "" if value.isdigit() else BAD_NUMBER,
}


def same(left: str, right: str) -> bool:
    """Whether two values say the same: case, spaces, and punctuation aside."""
    return re.sub(r"[\W_]", "", left.casefold()) == re.sub(r"[\W_]", "", right.casefold())


def distinct(candidates: Sequence[Candidate]) -> list[Candidate]:
    """One candidate for each different value; a confirmed source before an unconfirmed one."""
    found: list[Candidate] = []
    for candidate in sorted(candidates, key=lambda candidate: not candidate.confirmed):
        if candidate.value and not any(same(candidate.value, other.value) for other in found):
            found.append(candidate)
    return found


def evaluate(
    form: FormSpec,
    facts: Mapping[str, Sequence[Candidate]],
    entries: Mapping[str, str] | None = None,
    confirmed: Sequence[str] = (),
) -> list[FieldState]:
    """The state of every field that is shown, in the order of the form.

    entries are what the person typed or chose, by field key; a field
    without an entry takes its value from the facts. confirmed are the
    keys of the fields the person has confirmed.
    """
    entries = entries or {}
    states: list[FieldState] = []
    values: dict[str, str] = {}
    for spec in form.fields:
        if spec.shown_if and values.get(spec.shown_if[0], "") not in spec.shown_if[1]:
            continue
        candidates = tuple(candidate for candidate in facts.get(spec.fact, ()) if candidate.value)
        different = distinct(candidates)
        entered = " ".join(entries.get(spec.key, "").split())
        known = [candidate for candidate in candidates if same(candidate.value, entered)] if entered else []
        if entered and not known:
            value = entered
            status = (CONFIRMED if spec.key in confirmed else AWAITING) if spec.confirm else ENTERED
        elif len(different) > 1:
            # The person has to choose; what is chosen counts once they confirm it.
            value = entered
            status = CONFIRMED if entered and spec.key in confirmed else CONFLICTING
        elif different:
            value = different[0].value
            if any(candidate.confirmed for candidate in candidates):
                status = PREFILLED
            else:
                status = CONFIRMED if spec.key in confirmed else AWAITING
        else:
            value, status = "", MISSING
        problem = ""
        if value and spec.check:
            problem = _CHECKS[spec.check](value)
        elif not value and spec.required and status == MISSING:
            problem = NEEDED
        values[spec.key] = value
        states.append(FieldState(spec, status, value, tuple(candidates), problem))
    return states


def export_blockers(states: Sequence[FieldState], reviewed: bool) -> list[tuple[str, list[str]]]:
    """What stands in the way of an export: (message, labels of the fields it is about)."""

    def labels(wanted) -> list[str]:
        return [state.spec.label for state in states if wanted(state)]

    found = [
        (BLOCK_CONFLICT, labels(lambda state: state.status == CONFLICTING)),
        (BLOCK_AWAITING, labels(lambda state: state.status == AWAITING)),
        (BLOCK_NEEDED, labels(lambda state: state.problem == NEEDED)),
        (BLOCK_INVALID, labels(lambda state: state.problem not in ("", NEEDED))),
    ]
    blockers = [(message, fields) for message, fields in found if fields]
    if not reviewed:
        blockers.append((BLOCK_REVIEW, []))
    return blockers


class FormNotReady(ValueError):
    """The form may not be exported yet; blockers says why."""

    def __init__(self, blockers: list[tuple[str, list[str]]]) -> None:
        super().__init__("; ".join(message.format(fields=", ".join(fields)) for message, fields in blockers))
        self.blockers = blockers


def _shown_value(state: FieldState) -> str:
    if state.spec.kind == CHOICE:
        return dict(state.spec.options).get(state.value, state.value)
    return state.value


def worksheet(form: FormSpec, states: Sequence[FieldState], reviewed: bool) -> str:
    """The reviewed form as text: every field, its value, and where the value comes from.

    Raises FormNotReady while something is in the way. A field without a
    value is a blank line to fill in by hand.
    """
    if blockers := export_blockers(states, reviewed):
        raise FormNotReady(blockers)
    lines = [fill_in_sheet(form.title, sheet_rows(states)), *sheet_notes(form), "", "Quellen / Sources"]
    lines += [f"- {label}: {sources}" for label, sources in sheet_sources(states)]
    return "\n".join(lines) + "\n"


def sheet_rows(states: Sequence[FieldState]) -> list[tuple[str, str]]:
    """(label as the form prints it, value) of every field shown; a value is empty where none is known."""
    return [(state.spec.official or state.spec.label, _shown_value(state)) for state in states]


def sheet_notes(form: FormSpec) -> list[str]:
    """What the prepared form is, and what it leaves to the person; in German, as the form is."""
    if form.worksheet_only:
        notes = ["Arbeitsblatt zur Vorbereitung. Kein Formular, keine Übermittlung: Die Abgabe erfolgt nur in ELSTER."]
    else:
        notes = ["Von HausKompass vorbereitet, nicht übermittelt. Bitte prüfen, unterschreiben und selbst einreichen."]
    if form.not_covered:
        notes.append(f"Nicht vorbereitete Felder des Vordrucks: {form.not_covered}")
    return notes


def sheet_sources(states: Sequence[FieldState]) -> list[tuple[str, str]]:
    """(label, where its value comes from) of every field with a value."""
    found = []
    for state in states:
        used = [candidate for candidate in state.candidates if same(candidate.value, state.value)]
        sources = ", ".join(dict.fromkeys(candidate.source for candidate in used)) or STATUS_LABELS[state.status]
        if state.value:
            found.append((state.spec.official or state.spec.label, sources))
    return found


@dataclass(frozen=True)
class FilledPdf:
    pdf_bytes: bytes
    # The fields of the form that were written into the PDF, and those that were not found in it.
    written: list[str] = field(default_factory=list)
    not_found: list[str] = field(default_factory=list)


def match_pdf_fields(form: FormSpec, pdf_fields: Sequence[PdfField]) -> dict[str, PdfField]:
    """The text field of an uploaded PDF for each field of the form, found by its label or name."""
    matched: dict[str, PdfField] = {}
    taken: set[str] = set()
    for spec in form.fields:
        if not spec.pdf or spec.kind != TEXT:
            continue
        for pdf_field in pdf_fields:
            text = (pdf_field.label or pdf_field.name).lower()
            if pdf_field.kind == "text" and pdf_field.field_id not in taken and re.search(spec.pdf, text):
                matched[spec.key] = pdf_field
                taken.add(pdf_field.field_id)
                break
    return matched


def fill_official_pdf(template: bytes, form: FormSpec, states: Sequence[FieldState], reviewed: bool) -> FilledPdf:
    """A filled-in copy of an uploaded PDF form; the uploaded file itself is not changed.

    Only text fields are written. Boxes to tick stay for the person: the
    worksheet lists what was chosen. Raises FormNotReady while something
    is in the way, and PdfDocumentError for a PDF that cannot be filled.
    """
    if blockers := export_blockers(states, reviewed):
        raise FormNotReady(blockers)
    pdf_fields = pdf_form_fields(template)
    matched = match_pdf_fields(form, pdf_fields)
    values: dict[str, str | bool] = {}
    written, not_found = [], []
    for state in states:
        if state.spec.kind != TEXT or not state.value:
            continue
        if state.spec.key in matched:
            values[matched[state.spec.key].field_id] = state.value
            written.append(state.spec.label)
        else:
            not_found.append(state.spec.label)
    return FilledPdf(fill_pdf_form(template, pdf_fields, values), written, not_found)
