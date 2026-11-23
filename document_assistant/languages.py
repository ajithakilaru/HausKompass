"""The languages of the app and of the AI's answers."""

from dataclasses import dataclass

DEFAULT_LANGUAGE = "en"


@dataclass(frozen=True)
class Language:
    code: str
    # How the language names itself, for the language menu.
    native_name: str
    # The English name, used in instructions to the model.
    english_name: str
    right_to_left: bool = False


LANGUAGES = {
    language.code: language
    for language in [
        Language("en", "English", "English"),
        Language("de", "Deutsch", "German"),
        Language("tr", "Türkçe", "Turkish"),
        Language("es", "Español", "Spanish"),
        Language("it", "Italiano", "Italian"),
        Language("fr", "Français", "French"),
        Language("ru", "Русский", "Russian"),
        Language("pl", "Polski", "Polish"),
        Language("ar", "العربية", "Arabic", right_to_left=True),
    ]
}


def language_instruction(code: str | None) -> str:
    """Tell the model which language to write in.

    None means the language of the user's question, for chats without a
    chosen language.
    """
    keep = (
        " Keep citations such as [Page N], document names, amounts, dates in "
        "DD.MM.YYYY form, and placeholders such as [NAME_1] exactly as they are. "
    )
    if code is None or code not in LANGUAGES:
        return "Write in the language of the user's latest question." + keep
    return f"Write in {LANGUAGES[code].english_name}." + keep
