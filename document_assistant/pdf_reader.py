"""Read the text of a PDF, on this machine.

Pages without selectable text, as in a scanned letter, are read with the
local text recognition (OCR), so a scan is never uploaded anywhere.
"""

import hashlib
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import pymupdf

from document_assistant.image_reader import MAX_IMAGE_DIMENSION, read_image_text

# Chat sends only relevant chunks and long summaries are built section by
# section, so this cap only bounds processing time and cost (~200 pages).
MAX_DOCUMENT_CHARACTERS = 500_000
# Text recognition takes a few seconds per page, so only this many scanned
# pages of one document are read.
MAX_OCR_PAGES = 20
# The text of the scanned documents read last, by the hash of their file, so
# a saved scan is not recognised again for every question about it.
_OCR_CACHE_DOCUMENTS = 32
_ocr_cache: OrderedDict[str, str] = OrderedDict()


class PdfDocumentError(Exception):
    """Raised when an uploaded PDF cannot be analyzed."""


class PdfPasswordError(PdfDocumentError):
    """The PDF is password-protected, or the password given does not open it."""


def pdf_needs_password(pdf_bytes: bytes) -> bool:
    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
            return bool(document.needs_pass)
    except (pymupdf.FileDataError, RuntimeError, ValueError):
        # Not a readable PDF at all; reading it reports that.
        return False


def unlock_pdf(pdf_bytes: bytes, password: str) -> bytes:
    """Return a copy of a password-protected PDF without its password."""
    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
            if document.needs_pass and not document.authenticate(password):
                raise PdfPasswordError("That password does not open this PDF.")
            # PyMuPDF's type hints leave out its constants.
            return document.tobytes(encryption=pymupdf.PDF_ENCRYPT_NONE)  # type: ignore[attr-defined]
    except (pymupdf.FileDataError, RuntimeError, ValueError) as error:
        raise PdfDocumentError(f"Could not read this PDF: {error}") from error


def _read_scanned_page(page: pymupdf.Page) -> str:
    """The text of a page that is a picture, by local text recognition."""
    longest_side = max(page.rect.width, page.rect.height) or 1
    zoom = MAX_IMAGE_DIMENSION / longest_side
    image = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    return read_image_text(image.tobytes("jpeg")).strip()


class RenderedPages(NamedTuple):
    images: list[bytes]
    page_count: int
    # How many places (line parts) were highlighted.
    marked: int


def _covers_whole_words(area: pymupdf.Rect, words: list[pymupdf.Rect]) -> bool:
    """Whether a found area starts and ends where words do.

    So "250,00 EUR" is not found inside "1.250,00 EUR".
    """
    tolerance = 1.0
    on_line = [
        word
        for word in words
        if min(word.y1, area.y1) - max(word.y0, area.y0) > 0.5 * area.height
    ]
    return any(abs(word.x0 - area.x0) <= tolerance for word in on_line) and any(
        abs(word.x1 - area.x1) <= tolerance for word in on_line
    )


def render_pdf_pages(
    pdf_bytes: bytes,
    max_pages: int = MAX_OCR_PAGES,
    zoom: float = 1.5,
    highlights: Mapping[int, Sequence[str]] | None = None,
) -> RenderedPages:
    """The first max_pages pages as PNG images, and the number of pages.

    highlights maps a page number (from 1) to texts to highlight on that
    page, where they are found as selectable text. Only the images are
    marked; the PDF itself is not changed. Nothing leaves this machine.
    """
    marked = 0
    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
            if document.needs_pass:
                raise PdfPasswordError("This PDF is password-protected.")
            for page_number, texts in (highlights or {}).items():
                if not 1 <= page_number <= min(max_pages, document.page_count):
                    continue
                page = document[page_number - 1]
                words = [pymupdf.Rect(word[:4]) for word in page.get_text("words")]
                for text in texts:
                    areas = [
                        area
                        for area in page.search_for(text)
                        if _covers_whole_words(area, words)
                    ]
                    if areas:
                        page.add_highlight_annot(areas)
                        marked += len(areas)
            images = [
                document[number]
                .get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
                .tobytes("png")
                for number in range(min(max_pages, document.page_count))
            ]
            return RenderedPages(images, document.page_count, marked)
    except (pymupdf.FileDataError, RuntimeError, ValueError) as error:
        raise PdfDocumentError(f"Could not read this PDF: {error}") from error


def extract_pdf_text(pdf_bytes: bytes) -> str:
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()
    if file_hash in _ocr_cache:
        _ocr_cache.move_to_end(file_hash)
        return _ocr_cache[file_hash]

    scanned_pages = 0
    document_pages = []
    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
            if document.needs_pass:
                raise PdfPasswordError("This PDF is password-protected.")
            for page_number, page in enumerate(document, start=1):
                page_text = page.get_text().strip()
                if not page_text and scanned_pages < MAX_OCR_PAGES:
                    scanned_pages += 1
                    page_text = _read_scanned_page(page)
                if page_text:
                    document_pages.append(f"[Page {page_number}]\n{page_text}")
    except (pymupdf.FileDataError, RuntimeError, ValueError) as error:
        raise PdfDocumentError(f"Could not read this PDF: {error}") from error

    if not document_pages:
        raise PdfDocumentError(
            "No readable text was found in this PDF. If it is a scan, scan it "
            "again in higher quality, with the whole page straight and in focus."
        )

    document_text = "\n\n".join(document_pages)
    if len(document_text) > MAX_DOCUMENT_CHARACTERS:
        raise PdfDocumentError(
            "This PDF contains too much text to analyze (more than about 200 "
            "pages). Split it into smaller documents and upload the relevant "
            "section."
        )

    if scanned_pages:
        _ocr_cache[file_hash] = document_text
        while len(_ocr_cache) > _OCR_CACHE_DOCUMENTS:
            _ocr_cache.popitem(last=False)
    return document_text
