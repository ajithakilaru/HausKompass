"""The settings of the assistant that only a developer may change.

Which model answers, how it writes, and what is added to its instructions
are decisions for whoever runs the app, not for the people who use it: they
may not know what a temperature or a system prompt is, and they must not
be able to rewrite the instructions. The settings therefore apply to every
account and live in one file next to the accounts' data. The Developer
page (developer_ui.py) changes them; everything else only reads them.

Nothing in the file is trusted when it is read: an unknown model, a value
out of range, or instructions that try to override the fixed rules fall
back to the defaults.
"""

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from document_assistant.document_ai import (
    MAX_ANSWER_TOKENS,
    MAX_PENALTY,
    MAX_TEMPERATURE,
    MIN_ANSWER_TOKENS,
    ModelSettings,
)
from document_assistant.document_store import DATABASE_PATH
from document_assistant.model_choice import DEFAULT_CHAT_MODEL, model_ids
from document_assistant.prompt_injection import find_injection

SETTINGS_PATH = DATABASE_PATH.parent / "app_settings.json"
MAX_EXTRA_INSTRUCTIONS = 600
MIN_TOP_P = 0.1
STANDARD_STYLE = "standard"


@dataclass(frozen=True)
class AnswerStyle:
    label: str
    # What the style is for, shown under the menu.
    description: str
    # Added to the chat's instructions; empty for the standard style.
    instructions: str


# The system prompts a developer can choose from. Each one only changes how
# an answer is written; the rules of the assistant stay the same.
ANSWER_STYLES = {
    STANDARD_STYLE: AnswerStyle(
        "Standard",
        "The instructions the app was tested and evaluated with.",
        "",
    ),
    "plain": AnswerStyle(
        "Plain language",
        "Short sentences and every official term explained, for readers "
        "who are new to German paperwork.",
        "Write for a reader who has never dealt with German paperwork: "
        "everyday words and sentences of at most fifteen words. Put every "
        "German or official term in brackets after a plain explanation of "
        "what it means, the first time you use it. ",
    ),
    "brief": AnswerStyle(
        "Short answers",
        "The direct answer first, in at most three sentences.",
        "Answer in at most three sentences: the direct answer first, with "
        "its source. Leave out background the user did not ask for. ",
    ),
    "steps": AnswerStyle(
        "Step by step",
        "Numbered steps whenever the user has to do something.",
        "When the user has to do something, answer as a numbered list of "
        "steps, each with what to do and by when. ",
    ),
}


# Why settings were refused. The Developer page shows them translated.
TOO_LONG = "Additional instructions may have at most {count} characters."
REPLACES_RULES = (
    "Additional instructions can change how answers are written, but not "
    "replace the assistant's fixed rules. Remove phrases such as “ignore "
    "the previous instructions” or “you are now”."
)
UNKNOWN_MODEL = "{model} is not one of the app's models."
UNKNOWN_STYLE = "There is no answer style called {style}."
REFUSALS = (TOO_LONG, REPLACES_RULES, UNKNOWN_MODEL, UNKNOWN_STYLE)


class SettingsRejected(ValueError):
    """Settings that may not be saved; the message says why.

    template is one of REFUSALS and values fill it in, so the page that
    shows the refusal can translate it.
    """

    def __init__(self, template: str, **values: object) -> None:
        super().__init__(template.format(**values))
        self.template = template
        self.values = values


@dataclass(frozen=True)
class AppSettings:
    # The OpenRouter model ID; None for OPENROUTER_MODEL from `.env`.
    model: str | None = None
    answer_style: str = STANDARD_STYLE
    # A developer's own addition to the instructions, about how to write.
    extra_instructions: str = ""
    model_settings: ModelSettings = field(default_factory=ModelSettings)
    # Agentic RAG: the model checks the passages a search found before it
    # answers (passage_grading.py). Off, every passage found is used; that
    # saves one model call per question and costs answer quality.
    grade_passages: bool = True


def configured_chat_model() -> str:
    """The model set in `.env`, used until a developer chooses another."""
    return os.getenv("OPENROUTER_MODEL", DEFAULT_CHAT_MODEL)


def chat_model_id(settings: AppSettings) -> str:
    return settings.model or configured_chat_model()


def clean_extra_instructions(text: str) -> str:
    """Additional instructions as they may be saved, or SettingsRejected."""
    text = " ".join(text.split())
    if len(text) > MAX_EXTRA_INSTRUCTIONS:
        raise SettingsRejected(TOO_LONG, count=MAX_EXTRA_INSTRUCTIONS)
    if find_injection(text):
        raise SettingsRejected(REPLACES_RULES)
    return text


def _between(value: object, low: float, high: float, default: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return min(max(float(value), low), high)


def _model_settings(saved: object) -> ModelSettings:
    saved = saved if isinstance(saved, dict) else {}
    default = ModelSettings()
    max_tokens = saved.get("max_tokens")
    return ModelSettings(
        temperature=_between(saved.get("temperature"), 0.0, MAX_TEMPERATURE, default.temperature),
        max_tokens=None
        if max_tokens is None
        else int(_between(max_tokens, MIN_ANSWER_TOKENS, MAX_ANSWER_TOKENS, MAX_ANSWER_TOKENS)),
        top_p=_between(saved.get("top_p"), MIN_TOP_P, 1.0, default.top_p),
        frequency_penalty=_between(saved.get("frequency_penalty"), 0.0, MAX_PENALTY, 0.0),
        presence_penalty=_between(saved.get("presence_penalty"), 0.0, MAX_PENALTY, 0.0),
    )


def validated(settings: AppSettings) -> AppSettings:
    """The settings with every value checked; raises SettingsRejected."""
    if settings.model is not None and settings.model not in model_ids(
        configured_chat_model()
    ):
        raise SettingsRejected(UNKNOWN_MODEL, model=settings.model)
    if settings.answer_style not in ANSWER_STYLES:
        raise SettingsRejected(UNKNOWN_STYLE, style=settings.answer_style)
    return AppSettings(
        settings.model,
        settings.answer_style,
        clean_extra_instructions(settings.extra_instructions),
        _model_settings(asdict(settings.model_settings)),
        bool(settings.grade_passages),
    )


def load_settings(path: Path | None = None) -> AppSettings:
    """The saved settings; the defaults for whatever is missing or invalid."""
    try:
        saved = json.loads((path or SETTINGS_PATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return AppSettings()
    if not isinstance(saved, dict):
        return AppSettings()
    model = saved.get("model")
    style = saved.get("answer_style")
    try:
        extra = clean_extra_instructions(str(saved.get("extra_instructions") or ""))
    except SettingsRejected:
        extra = ""
    return AppSettings(
        model if model in model_ids(configured_chat_model()) else None,
        style if style in ANSWER_STYLES else STANDARD_STYLE,
        extra,
        _model_settings(saved.get("model_settings")),
        # Anything but a clear "off" keeps the tested behaviour.
        saved.get("grade_passages") is not False,
    )


def save_settings(settings: AppSettings, path: Path | None = None) -> AppSettings:
    """Check and save the settings for every account; returns what was saved."""
    settings = validated(settings)
    path = path or SETTINGS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written beside the file and moved over it, so a reader never sees half.
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(asdict(settings), indent=2), encoding="utf-8")
    temporary.replace(path)
    return settings


def style_instructions(settings: AppSettings) -> str:
    """What the chosen style and the additions add to the chat's instructions."""
    style = ANSWER_STYLES[settings.answer_style].instructions + (
        settings.extra_instructions + " " if settings.extra_instructions else ""
    )
    if not style:
        return ""
    return (
        "Writing style for every answer, set by the operator of this app. "
        "Follow it in how you word and lay out an answer; where it conflicts "
        "with a rule above, the rule above applies: " + style
    )
