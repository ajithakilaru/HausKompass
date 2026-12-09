"""Made-up letters to try the demo with, as one ZIP file to download.

The demo is one account that everyone shares, so its sign-in page asks
people to upload only sample letters, not their own. These are those
letters: the synthetic household letters for the Personal workspace, and
the synthetic documents of the business test dataset for a business
workspace. Every file name starts with "SYNTHETISCH_". They are
downloaded and then uploaded as any letter is, so the demo shows the
app's own way in; nothing is added to the account by itself.
"""

import io
import zipfile
from pathlib import Path

import streamlit as st

from document_assistant.i18n import t

PROJECT_DIRECTORY = Path(__file__).resolve().parent.parent
PERSONAL_FOLDER = PROJECT_DIRECTORY / "Synthetic documents"
BUSINESS_FOLDER = PROJECT_DIRECTORY / "evaluation" / "business_dataset" / "documents"
# Only files marked as made up; a folder may hold other files.
PREFIX = "SYNTHETISCH_"
SUFFIXES = (".pdf", ".xml")
# A fixed date for every file, so the same letters give the same ZIP.
ZIP_DATE = (2026, 1, 1, 0, 0, 0)


def sample_files(business: bool) -> list[Path]:
    """The sample letters for a business workspace or for the Personal one, by name."""
    folder = BUSINESS_FOLDER if business else PERSONAL_FOLDER
    if not folder.is_dir():
        return []
    return sorted(
        path for path in folder.iterdir() if path.name.startswith(PREFIX) and path.suffix.lower() in SUFFIXES
    )


@st.cache_data(show_spinner=False)
def samples_zip(business: bool) -> bytes:
    """The sample letters as one ZIP file."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sample_files(business):
            archive.writestr(zipfile.ZipInfo(path.name, ZIP_DATE), path.read_bytes())
    return buffer.getvalue()


def render_sample_letters(business: bool) -> None:
    """In the sidebar of the demo: the sample letters of the workspace that is open."""
    files = sample_files(business)
    if not files:
        return
    st.sidebar.download_button(
        t("Download sample letters ({count})", count=len(files)),
        data=samples_zip(business),
        file_name="hauskompass-business-samples.zip" if business else "hauskompass-sample-letters.zip",
        mime="application/zip",
        icon=":material/folder_zip:",
        on_click="ignore",
        key=f"demo_samples_{'business' if business else 'personal'}",
    )
    st.sidebar.caption(
        t("Made-up letters to try the demo with. Unzip them and upload them on the Profile & inbox page.")
        if business
        else t("Made-up letters to try the demo with. Unzip them and upload them one at a time on the Documents page.")
    )
