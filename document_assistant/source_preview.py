"""A saved letter shown page by page, with the part an answer comes from marked.

Used for the sources of a chat answer and for the source of a deadline,
and for the values of an invoice in the cash table, on several pages.
"""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import streamlit as st

from document_assistant import database
from document_assistant.document_store import get_document, list_documents
from document_assistant.i18n import t
from document_assistant.pdf_reader import PdfDocumentError, render_pdf_pages

_DOCUMENT_LINE = re.compile(r"Document: (?P<name>.+?)(?: \(category .*\))?$")
_PAGE_LINE = re.compile(r"\[Page (\d+)\]")
# Amounts, dates and reference numbers: compared by their digits only, so
# "86,40" matches "86.40" and "15.11.2026" matches "15.11.2026".
_NUMBER = re.compile(r"\d[\d.,/:-]*\d|\d")
_WORD = re.compile(r"[^\W\d_]{5,}")
# Lines shorter than this are too likely to match elsewhere on the page.
_MIN_LINE_CHARACTERS = 4
# Session state key of the source link that was clicked last.
_OPEN_SOURCE = "open_source_link"
# Lines shorter than this are taken to be a value, like an amount or a date.
_VALUE_CHARACTERS = 20


@dataclass(frozen=True)
class Excerpt:
    """One source of an answer: the passage and where it comes from."""

    header: list[str]
    text: str
    document: str | None
    page: int | None


def parse_excerpt(excerpt: str) -> Excerpt:
    """Split an excerpt into its "Document: …" and "[Page N]" labels and its text."""
    lines = excerpt.split("\n")
    header: list[str] = []
    document = page = None
    while lines and lines[0].startswith(("Document: ", "[Page ")):
        line = lines.pop(0)
        header.append(line)
        if match := _DOCUMENT_LINE.fullmatch(line):
            document = match.group("name")
        elif match := _PAGE_LINE.fullmatch(line):
            page = int(match.group(1))
    return Excerpt(header, "\n".join(lines).strip(), document, page)


def _numbers(text: str) -> set[str]:
    digits = (re.sub(r"\D", "", number) for number in _NUMBER.findall(text))
    # Page numbers and other short numbers would match almost any line.
    return {number for number in digits if len(number) >= 3}


def _words(text: str) -> set[str]:
    return {word.lower() for word in _WORD.findall(text)}


def answer_lines(passage: str, answer: str) -> list[str]:
    """The lines of a passage that hold what the answer says.

    A line counts when it has an amount, date or number of the answer, or
    two of its longer words; a short line brings the label above it. When
    no line does, as when the answer is in
    another language and gives no number, the whole passage is returned.
    """
    lines = [
        line.strip()
        for line in passage.split("\n")
        if len(line.strip()) >= _MIN_LINE_CHARACTERS
    ]
    numbers, words = _numbers(answer), _words(answer)
    matching: list[str] = []
    for number, line in enumerate(lines):
        if not (_numbers(line) & numbers or len(_words(line) & words) >= 2):
            continue
        # A short line is usually a value below its label, as in
        # "Rechnungsbetrag (brutto)" / "1.336,00 €": the label is marked too.
        if len(line) < _VALUE_CHARACTERS and number and lines[number - 1] not in matching:
            matching.append(lines[number - 1])
        if line not in matching:
            matching.append(line)
    return matching or lines


def cited_excerpts(excerpts: Sequence[Excerpt], answer: str) -> list[Excerpt]:
    """One excerpt per document page, for the pages of saved documents.

    Passages from the same page are joined. Pages of documents the answer
    names come first, in the order of the sources; when the answer names
    none of them, all are returned.
    """
    pages: dict[tuple[str, int | None], Excerpt] = {}
    for excerpt in excerpts:
        if not excerpt.document:
            continue
        place = (excerpt.document, excerpt.page)
        if place in pages:
            joined = pages[place]
            excerpt = Excerpt(joined.header, f"{joined.text}\n{excerpt.text}", *place)
        pages[place] = excerpt
    named = [
        excerpt
        for excerpt in pages.values()
        if excerpt.document and excerpt.document.lower() in answer.lower()
    ]
    return named or list(pages.values())


def find_saved_document(filename: str) -> str | None:
    """The id of the saved document with this file name, if there is one."""
    wanted = filename.strip().lower()
    for document in list_documents():
        if document.filename.lower() == wanted:
            return document.document_id
    return None


def _request_preview(key: str) -> None:
    st.session_state[_OPEN_SOURCE] = key


def source_link(label: str, key: str, show: Callable[[], None]) -> None:
    """A link that opens show() in a pop-up.

    The click is kept in the session state by a callback, so it still opens
    the pop-up when the page runs more than once before reaching the link.
    """
    st.button(
        label,
        key=key,
        type="tertiary",
        icon=":material/description:",
        help=t("Open the document"),
        on_click=_request_preview,
        args=(key,),
    )
    if st.session_state.get(_OPEN_SOURCE) == key:
        del st.session_state[_OPEN_SOURCE]
        # Made here, so the title is in the user's language.
        st.dialog(t("Source document"), width="large")(show)()


def source_label(filename: str, page: int | None) -> str:
    return t(
        "Source: {document}",
        document=filename + (", " + t("page {page}", page=page) if page else ""),
    )


def render_document_preview(
    document_id: str,
    page: int | None,
    note: str,
    key: str,
    highlights: Sequence[str] = (),
) -> None:
    """The saved letter, page by page, with highlights on the given page."""
    render_marked_document(document_id, note, key, {page: highlights} if page and highlights else {}, page)


def render_marked_document(
    document_id: str,
    note: str,
    key: str,
    marks: Mapping[int, Sequence[str]],
    page: int | None = None,
) -> None:
    """The saved letter, page by page, with the texts of marks highlighted on their pages (from 1).

    The pages with marks, and page if given, are marked "▶" also where no text could be highlighted.
    """
    marks = {page: list(texts) for page, texts in marks.items() if texts}
    try:
        document = get_document(document_id)
    except database.Error as error:
        st.error(t("Could not open the saved document: {error}", error=error))
        return
    if document is None:
        st.warning(t("This document is no longer in the library."))
        return
    st.subheader(document.filename)
    st.caption(note)
    st.download_button(
        t("Download original PDF"),
        data=document.pdf_bytes,
        file_name=document.filename,
        mime="application/pdf",
        icon=":material/download:",
        key=f"{key}_download",
        on_click="ignore",
    )
    try:
        rendered = render_pdf_pages(
            document.pdf_bytes,
            highlights=marks or None,
        )
    except PdfDocumentError as error:
        st.error(str(error))
        return
    unmarked = bool(marks) and not rendered.marked
    if unmarked:
        st.info(
            t(
                "The passage could not be highlighted on the page, for example "
                "because the letter is a scan. It is shown below the pages."
            )
        )
    for number, image in enumerate(rendered.images, start=1):
        caption = t("page {page}", page=number)
        st.image(image, caption=f"▶ {caption}" if number in marks or number == page else caption)
    if rendered.page_count > len(rendered.images):
        st.caption(
            t(
                "Only the first {count} pages are shown; download the PDF for all of them.",
                count=len(rendered.images),
            )
        )
    if unmarked:
        st.text("\n".join(text for texts in marks.values() for text in texts))


def render_answer_source(
    document_id: str, excerpt: Excerpt, answer: str, key: str
) -> None:
    """The letter a source passage comes from, with the answer's lines marked."""
    lines = answer_lines(excerpt.text, answer)
    render_document_preview(
        document_id,
        excerpt.page,
        t(
            "The passage is on page {page}; the lines the answer is based on "
            "are highlighted.",
            page=excerpt.page,
        )
        if excerpt.page
        else t("The page of this passage is not known."),
        key,
        lines,
    )
