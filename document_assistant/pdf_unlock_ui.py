"""Ask for the password of a protected PDF, so it can be read on this device."""

import streamlit as st

from document_assistant.i18n import t
from document_assistant.pdf_reader import (
    PdfDocumentError,
    PdfPasswordError,
    pdf_needs_password,
    unlock_pdf,
)


def unlocked_pdf(pdf_bytes: bytes, key: str) -> bytes:
    """Return the PDF without password protection, asking for the password.

    The script stops until the right password has been entered. A PDF that
    needs no password is returned as it is. key makes the input unique to
    this file.
    """
    if not pdf_needs_password(pdf_bytes):
        return pdf_bytes
    password = st.text_input(
        t("This PDF is password-protected. Enter its password to read it."),
        type="password",
        key=f"pdf_password_{key}",
    )
    st.caption(
        t(
            "The password is used only on this device and is not saved. A "
            "saved copy of the document is kept without the password, inside "
            "your encrypted library."
        )
    )
    if not password:
        st.stop()
    try:
        return unlock_pdf(pdf_bytes, password)
    except PdfPasswordError:
        st.error(t("That password does not open this PDF."))
    except PdfDocumentError as error:
        st.error(str(error))
    st.stop()
