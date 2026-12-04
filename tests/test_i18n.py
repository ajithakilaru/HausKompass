import json
import re
import string
import unittest

import database_key  # noqa: F401  (a key for the temporary test databases)
from speed import slow
from streamlit.testing.v1 import AppTest

from document_assistant.answer_checks import find_dates, lacks_citation
from document_assistant.i18n import LOCALE_DIRECTORY, catalog
from document_assistant.languages import (
    DEFAULT_LANGUAGE,
    LANGUAGES,
    language_instruction,
)
from document_assistant.translation_messages import all_messages


def _fields(text: str) -> list[str]:
    return sorted(field for _, field, _, _ in string.Formatter().parse(text) if field)


def _translated_page(language: str) -> None:
    import streamlit as st

    from document_assistant.i18n import render_language_choice, t

    st.session_state.setdefault("language", language)
    render_language_choice()
    st.title(t("Documents"))
    st.caption(t("Added {count} deadline(s) to your calendar.", count=3))


class LocaleFileTests(unittest.TestCase):
    def test_every_language_translates_every_text(self) -> None:
        messages = all_messages()
        for code in LANGUAGES:
            if code == DEFAULT_LANGUAGE:
                continue
            with self.subTest(code):
                translations = json.loads((LOCALE_DIRECTORY / f"{code}.json").read_text(encoding="utf-8"))
                self.assertEqual(sorted(translations), messages)
                for source, translation in translations.items():
                    self.assertTrue(translation.strip(), source)
                    self.assertEqual(_fields(source), _fields(translation), source)

    def test_a_translation_keeps_the_form_of_its_text(self) -> None:
        # What a translator must carry over unchanged: code, icons, bold
        # markers, link targets, line breaks, and how the text ends. A
        # mistake here shows as broken formatting, whatever the language.
        kept = {
            "code": r"`[^`]+`",
            "icon": r":material/\w+:",
            "bold": r"\*\*",
            "link": r"\]\([^)]*\)",
            "line break": r"\n",
        }
        endings = {"ellipsis": ("...", "…"), "colon": (":", "："), "question": ("?", "؟")}
        for code in LANGUAGES:
            if code == DEFAULT_LANGUAGE:
                continue
            translations = json.loads((LOCALE_DIRECTORY / f"{code}.json").read_text(encoding="utf-8"))
            for source, translation in translations.items():
                with self.subTest(code=code, source=source[:60]):
                    for name, pattern in kept.items():
                        self.assertEqual(
                            sorted(re.findall(pattern, source)),
                            sorted(re.findall(pattern, translation)),
                            name,
                        )
                    for name, marks in endings.items():
                        self.assertEqual(
                            source.rstrip().endswith(marks),
                            translation.rstrip().endswith(marks),
                            name,
                        )
                    self.assertEqual(source[:1].isspace(), translation[:1].isspace())
                    self.assertEqual(source[-1:].isspace(), translation[-1:].isspace())

    def test_each_language_writes_in_its_own_script(self) -> None:
        scripts = {"ar": r"[؀-ۿ]", "ru": r"[Ѐ-ӿ]"}
        for code, letters in scripts.items():
            translations = json.loads((LOCALE_DIRECTORY / f"{code}.json").read_text(encoding="utf-8"))
            for source, translation in translations.items():
                # Short labels such as "MRR" or "Top-p" are names and stay.
                if len(source) > 12 and source != translation:
                    with self.subTest(code=code, source=source[:60]):
                        self.assertRegex(translation, letters)

    def test_one_word_is_used_for_one_thing(self) -> None:
        # Found in a review: German said "Tool" here and "Werkzeug" there.
        german = json.loads((LOCALE_DIRECTORY / "de.json").read_text(encoding="utf-8"))
        self.assertEqual([text for text in german.values() if "Tool" in text], [])
        self.assertEqual(german["Tools"], "Werkzeuge")

    def test_texts_are_found_in_the_code(self) -> None:
        messages = all_messages()
        self.assertIn("Ask a question", messages)
        self.assertIn("Faithfulness", messages)
        self.assertIn("November", messages)


@slow
class TranslationTests(unittest.TestCase):
    def test_pages_show_the_chosen_language(self) -> None:
        for code in ["de", "tr", "ar"]:
            with self.subTest(code):
                app = AppTest.from_function(_translated_page, args=(code,), default_timeout=30).run()
                self.assertEqual(app.title[0].value, catalog(code)["Documents"])
                self.assertEqual(
                    app.caption[0].value,
                    catalog(code)["Added {count} deadline(s) to your calendar."].format(count=3),
                )
                self.assertEqual(len(app.sidebar.selectbox[0].options), 9)
                right_to_left = any("direction: rtl" in m.value for m in app.markdown)
                self.assertEqual(right_to_left, code == "ar")

    def test_english_is_the_source_text(self) -> None:
        app = AppTest.from_function(_translated_page, args=("en",), default_timeout=30).run()
        self.assertEqual(app.title[0].value, "Documents")


class AnswerLanguageTests(unittest.TestCase):
    def test_instructions_name_the_language_and_keep_citations(self) -> None:
        self.assertIn("Write in Arabic.", language_instruction("ar"))
        self.assertIn("[Page N]", language_instruction("tr"))
        self.assertIn("language of the user's latest question", language_instruction(None))

    def test_dates_and_citations_are_checked_in_every_language(self) -> None:
        for text in [
            "29 Kasım 2026",
            "29 de noviembre de 2026",
            "29 novembre 2026",
            "29 listopada 2026",
            "29 ноября 2026",
            "٢٩ نوفمبر ٢٠٢٦",
        ]:
            with self.subTest(text):
                [(_, found)] = find_dates(text)
                self.assertEqual(found.isoformat(), "2026-11-29")
        self.assertFalse(lacks_citation("Zahlen Sie 184,60 евро (стр. 1).", []))
        self.assertFalse(lacks_citation("ادفع 184,60 يورو (الصفحة 1).", []))
        self.assertTrue(lacks_citation("Paga 184,60 euro.", []))


if __name__ == "__main__":
    unittest.main()
