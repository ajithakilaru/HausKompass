"""Read the text of a PDF, on this machine.

Pages without selectable text, as in a scanned letter, are read with the
local text recognition (OCR), so a scan is never uploaded anywhere.
"""

import hashlib
from collections import OrderedDict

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
            return document.tobytes(encryption=pymupdf.PDF_ENCRYPT_NONE)
    except (pymupdf.FileDataError, RuntimeError, ValueError) as error:
        raise PdfDocumentError(f"Could not read this PDF: {error}") from error


def _read_scanned_page(page: pymupdf.Page) -> str:
    """The text of a page that is a picture, by local text recognition."""
    longest_side = max(page.rect.width, page.rect.height) or 1
    zoom = MAX_IMAGE_DIMENSION / longest_side
    image = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    return read_image_text(image.tobytes("jpeg")).strip()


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
