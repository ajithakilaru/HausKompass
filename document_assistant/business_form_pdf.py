"""A business form as a filled-in PDF: the blank form the person uploaded, or one the app makes.

A blank form with fillable fields gets the values in those fields
(business_forms.fill_official_pdf). A flat one, printed with lines such
as "Steuernummer: ________", gets each value written on the line after
the label it belongs to. The label is found with the same pattern as a
fillable field (FormFieldSpec.pdf), and each field goes on the first line
whose label fits. A line whose label names several fields, such as "PLZ
und Ort" or "Telefon / E-Mail", gets all their values, and one asking for
an address as a whole ("Anschrift") gets street, postal code, and town.
Boxes to tick are left to the person: the worksheet names what was
chosen. The uploaded file is never changed; the values go into a copy.

Without a blank form, form_pdf() makes a PDF of the reviewed form: every
field with its value, and where each value comes from.
"""

import html
import io
import re
from collections.abc import Sequence
from dataclasses import dataclass

import pymupdf

from document_assistant.business_form_specs import TEXT, FormSpec
from document_assistant.business_forms import (
    FieldState,
    FilledPdf,
    FormNotReady,
    export_blockers,
    fill_official_pdf,
    match_pdf_fields,
    sheet_notes,
    sheet_rows,
    sheet_sources,
)
from document_assistant.form_filling import pdf_form_fields
from document_assistant.pdf_reader import PdfDocumentError

FILLABLE = "fillable"
FLAT = "flat"

# A line to write on: five underscores or more.
_LINE = re.compile(r"_{5,}")
# The number a form prints before a label: "13 Zahl der Beschäftigten".
_NUMBER = re.compile(r"^\d+[a-z]?\s+")
# A label that asks for an address as a whole.
_ADDRESS_LABEL = re.compile(r"^(?:anschrift|adresse)\b")
_ADDRESS_PARTS = ("street", "postal_code", "city")
# Space kept free at the right edge of the page.
_MARGIN = 36
_INK_CSS = "* { font-family: sans-serif; font-size: 9.5pt; color: #1f3b8f; }"
_PAGE_CSS = (
    "body { font-family: sans-serif; font-size: 10pt; } h1 { font-size: 14pt; margin: 0 0 6pt 0; } "
    "p { margin: 0 0 4pt 0; } p.field { margin: 0 0 7pt 0; } "
    "h2 { font-size: 11pt; margin: 10pt 0 4pt 0; } li { font-size: 9pt; }"
)


@dataclass(frozen=True)
class Blank:
    """A line to write on in a flat form."""

    # Counted from 0.
    page: int
    # The label before the line: lower case, without its number and colon.
    label: str
    # Where the value is written: from the start of the line to whatever follows it on the page.
    rect: tuple[float, float, float, float]


def _label(text: str) -> str:
    return _NUMBER.sub("", " ".join(text.split()).strip(" :").lower())


def _page_blanks(page: pymupdf.Page) -> list[Blank]:
    """The lines to write on of a page, each with the label printed before it."""
    rows: list[list[tuple[float, float, float, float, str]]] = []
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", ()):
            for span in line["spans"]:
                text = "".join(char["c"] for char in span["chars"])
                if text.strip():
                    rows.append([(*char["bbox"], char["c"]) for char in span["chars"]])
    blanks = []
    for chars in rows:
        text = "".join(char[4] for char in chars)
        for match in _LINE.finditer(text):
            x0, top, _, bottom = chars[match.start()][:4]
            middle = (top + bottom) / 2
            on_line = [other for other in rows if other[0][1] < middle < other[0][3]]
            before = sorted(
                (other for other in on_line if other is not chars and other[-1][2] <= x0 + 1),
                key=lambda other: other[0][0],
            )
            label = "".join(char[4] for other in before for char in other) + text[: match.start()]
            label = _LINE.split(label)[-1]
            if label.strip() and not label.rstrip().endswith(":"):
                # A label printed on two lines: "Deckungssumme Personen- und" / "Sachschäden:".
                below = [
                    other
                    for other in rows
                    if before
                    and abs(other[0][0] - before[0][0][0]) < 2
                    and 0.5 * (bottom - top) < other[0][1] - top < 1.8 * (bottom - top)
                ]
                if below:
                    label += " " + "".join(char[4] for char in below[0])
            after = [other[0][0] for other in on_line if other[0][0] >= chars[match.end() - 1][2] - 1]
            if match.end() < len(text):
                after.append(chars[match.end()][0])
            right = min([*after, page.rect.width - _MARGIN])
            if _label(label):
                blanks.append(Blank(page.number, _label(label), (x0 + 2, top - 1, right - 2, bottom + 1)))
    return blanks


def form_blanks(pdf_bytes: bytes) -> list[Blank]:
    """The lines to write on of a flat PDF form, in page order."""
    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
            if document.needs_pass:
                raise PdfDocumentError("This PDF is protected with a password.")
            return [blank for page in document for blank in _page_blanks(page)]
    except (pymupdf.FileDataError, RuntimeError, ValueError) as error:
        raise PdfDocumentError(f"Could not read this PDF: {error}") from error


def place_values(states: Sequence[FieldState], blanks: Sequence[Blank]) -> list[tuple[Blank, list[FieldState]]]:
    """The fields written on each line of a flat form: each field on the first line whose label fits."""
    placed: set[str] = set()
    found = []
    for blank in blanks:
        here = [
            state
            for state in states
            if state.spec.kind == TEXT
            and state.spec.pdf
            and state.spec.key not in placed
            and re.search(state.spec.pdf, blank.label)
        ]
        if not here and _ADDRESS_LABEL.match(blank.label):
            here = [state for state in states if state.spec.key in _ADDRESS_PARTS and state.spec.key not in placed]
        if here:
            placed.update(state.spec.key for state in here)
            found.append((blank, here))
    return found


def _joined(label: str, states: Sequence[FieldState]) -> str:
    values = [(state.spec.key, state.value) for state in states if state.value]
    if len(values) > 1 and values[0][0] == "street":
        return f"{values[0][1]}, {' '.join(value for _, value in values[1:])}"
    separator = " / " if "/" in label else ", " if "," in label else " "
    return separator.join(value for _, value in values)


def template_kind(template: bytes) -> str:
    """FILLABLE for a PDF with fillable text fields, else FLAT."""
    return FILLABLE if any(field.kind == "text" for field in pdf_form_fields(template)) else FLAT


def fields_found(template: bytes, form: FormSpec, states: Sequence[FieldState]) -> int:
    """How many of the fields shown have a place in the blank PDF."""
    if template_kind(template) == FILLABLE:
        matched = match_pdf_fields(form, pdf_form_fields(template))
        return sum(1 for state in states if state.spec.key in matched)
    return sum(len(here) for _, here in place_values(states, form_blanks(template)))


def fill_flat_pdf(template: bytes, states: Sequence[FieldState]) -> FilledPdf:
    """A copy of a flat PDF form with each value written on the line after its label."""
    written: list[str] = []
    try:
        with pymupdf.open(stream=template, filetype="pdf") as document:
            for blank, here in place_values(states, form_blanks(template)):
                text = _joined(blank.label, here)
                if not text:
                    continue
                # Shrunk until it fits the line, if it is long.
                document[blank.page].insert_htmlbox(
                    pymupdf.Rect(blank.rect), html.escape(text), css=_INK_CSS, scale_low=0
                )
                written += [state.spec.label for state in here if state.value]
            pdf_bytes = document.tobytes(garbage=3, deflate=True)
    except (pymupdf.FileDataError, RuntimeError, ValueError) as error:
        raise PdfDocumentError(f"Could not fill in this PDF: {error}") from error
    not_found = [state.spec.label for state in states if state.spec.kind == TEXT and state.value]
    not_found = [label for label in not_found if label not in written]
    return FilledPdf(pdf_bytes, written, not_found)


def fill_blank_form(template: bytes, form: FormSpec, states: Sequence[FieldState], reviewed: bool) -> FilledPdf:
    """A filled-in copy of the blank form the person uploaded, fillable or flat.

    Raises FormNotReady while something is in the way, and
    PdfDocumentError for a PDF that cannot be read or filled.
    """
    if blockers := export_blockers(states, reviewed):
        raise FormNotReady(blockers)
    if template_kind(template) == FILLABLE:
        return fill_official_pdf(template, form, states, reviewed)
    return fill_flat_pdf(template, states)


def form_pdf(form: FormSpec, states: Sequence[FieldState], reviewed: bool) -> bytes:
    """The reviewed form as a PDF the app makes: every field with its value, and the sources.

    Raises FormNotReady while something is in the way. A field without a
    value is a line to fill in by hand.
    """
    if blockers := export_blockers(states, reviewed):
        raise FormNotReady(blockers)
    rows = "".join(
        f"<p class='field'><b>{html.escape(label)}:</b> {html.escape(value) or '_' * 30}</p>"
        for label, value in sheet_rows(states)
    )
    notes = "".join(f"<p>{html.escape(note)}</p>" for note in sheet_notes(form))
    sources = "".join(f"<li>{html.escape(label)}: {html.escape(where)}</li>" for label, where in sheet_sources(states))
    body = (
        f"<h1>{html.escape(form.title)}</h1>{notes}<h2>Angaben / Entries</h2>{rows}"
        f"<p class='field'>Ort, Datum: {'_' * 24} Unterschrift: {'_' * 24}</p>"
        f"<h2>Quellen / Sources</h2><ul>{sources}</ul>"
    )
    story = pymupdf.Story(html=body, user_css=_PAGE_CSS)
    output = io.BytesIO()
    writer = pymupdf.DocumentWriter(output)
    page = pymupdf.paper_rect("a4")
    more = True
    while more:
        device = writer.begin_page(page)
        more, _ = story.place(page + (50, 50, -50, -50))
        story.draw(device)
        writer.end_page()
    writer.close()
    return output.getvalue()
