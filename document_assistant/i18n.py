"""Translations of the user interface.

Texts are written in English in the code and wrapped in t(). Each language
has a catalog in locales/<code>.json that maps the English text to its
translation; a text missing from a catalog is shown in English.
"""

import json
from functools import cache
from pathlib import Path

import streamlit as st
from streamlit import runtime

from document_assistant.languages import DEFAULT_LANGUAGE, LANGUAGES

LOCALE_DIRECTORY = Path(__file__).resolve().parent.parent / "locales"
LANGUAGE_KEY = "language"


@cache
def catalog(code: str) -> dict[str, str]:
    path = LOCALE_DIRECTORY / f"{code}.json"
    if code == DEFAULT_LANGUAGE or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def current_language() -> str:
    # Outside a running app, for example in the evaluation CLI, use English.
    if not runtime.exists():
        return DEFAULT_LANGUAGE
    code = st.session_state.get(LANGUAGE_KEY, DEFAULT_LANGUAGE)
    return code if code in LANGUAGES else DEFAULT_LANGUAGE


def t(text: str, **values: object) -> str:
    """Translate text into the chosen language and fill in its {values}."""
    translated = catalog(current_language()).get(text, text)
    return translated.format(**values) if values else translated


def render_language_choice() -> None:
    st.sidebar.selectbox(
        ":material/language: " + t("Language"),
        list(LANGUAGES),
        format_func=lambda code: LANGUAGES[code].native_name,
        key=LANGUAGE_KEY,
        help=t(
            "The language of the app and of the AI's summaries and answers. "
            "Your documents can be in any language."
        ),
    )
    if LANGUAGES[current_language()].right_to_left:
        # Streamlit has no right-to-left mode; set the text direction here.
        # Code, tables of numbers, and charts stay left to right.
        st.markdown(
            "<style>"
            '[data-testid="stMain"], [data-testid="stSidebarContent"] '
            "{direction: rtl; text-align: right;}"
            "pre, code, .vega-embed {direction: ltr; text-align: left;}"
            "</style>",
            unsafe_allow_html=True,
        )
