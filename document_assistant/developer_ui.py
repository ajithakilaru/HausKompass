"""The Developer settings page: the AI model, the system prompt, and how
the model writes.

Only accounts named in HAUSKOMPASS_DEVELOPER_EMAILS get this page. What is
saved here applies to every account; the people who use the app see none
of it.
"""

from datetime import date

import streamlit as st

from document_assistant.app_settings import (
    ANSWER_STYLES,
    MAX_EXTRA_INSTRUCTIONS,
    MIN_TOP_P,
    AppSettings,
    SettingsRejected,
    chat_model_id,
    configured_chat_model,
    load_settings,
    save_settings,
)
from document_assistant.chat_prompt import chat_instructions
from document_assistant.developer_access import DEVELOPER_VARIABLE, is_developer
from document_assistant.document_ai import (
    MAX_ANSWER_TOKENS,
    MAX_PENALTY,
    MAX_TEMPERATURE,
    MIN_ANSWER_TOKENS,
    ModelSettings,
)
from document_assistant.i18n import current_language, t
from document_assistant.model_choice import model_ids, model_label
from document_assistant.observability import tracing_base_url, tracing_configured

NOTICE_KEY = "developer_notice"
# The length the slider starts at when a limit is switched on.
_START_MAX_TOKENS = 1000


def _state_of(settings: AppSettings) -> dict:
    """The widgets' values that show these settings."""
    model = settings.model_settings
    return {
        "developer_model": chat_model_id(settings),
        "developer_style": settings.answer_style,
        "developer_extra": settings.extra_instructions,
        "developer_grading": settings.grade_passages,
        "model_temperature": model.temperature,
        "model_limit_length": model.max_tokens is not None,
        "model_max_tokens": model.max_tokens or _START_MAX_TOKENS,
        "model_top_p": model.top_p,
        "model_frequency_penalty": model.frequency_penalty,
        "model_presence_penalty": model.presence_penalty,
    }


def _chosen() -> AppSettings:
    """The settings as the widgets show them now."""
    state = st.session_state
    model = state.developer_model
    return AppSettings(
        # The model from `.env` is not pinned, so a change there still counts.
        None if model == configured_chat_model() else model,
        state.developer_style,
        " ".join(state.developer_extra.split()),
        ModelSettings(
            temperature=float(state.model_temperature),
            max_tokens=int(state.model_max_tokens) if state.model_limit_length else None,
            top_p=float(state.model_top_p),
            frequency_penalty=float(state.model_frequency_penalty),
            presence_penalty=float(state.model_presence_penalty),
        ),
        bool(state.developer_grading),
    )


def _store(settings: AppSettings, done: str) -> None:
    # Checked again here: this runs on the server for whoever clicked.
    if not is_developer():
        return
    try:
        saved = save_settings(settings)
    except SettingsRejected as error:
        # Said in the language of the page.
        st.session_state[NOTICE_KEY] = ("error", t(error.template, **error.values))
        return
    except OSError as error:
        st.session_state[NOTICE_KEY] = ("error", str(error))
        return
    st.session_state.update(_state_of(saved))
    st.session_state[NOTICE_KEY] = ("success", done)


def _save() -> None:
    _store(_chosen(), t("Saved. The settings apply to every account from the next request on."))


def _reset() -> None:
    _store(AppSettings(), t("The settings are back at their defaults."))


def _render_model_settings() -> None:
    st.caption(
        t(
            "These settings shape what the AI writes: summaries and "
            "answers. Reading amounts, dates, and fields from your "
            "documents always uses fixed settings, so they stay exact."
        )
    )
    st.slider(
        t("Temperature"),
        0.0,
        MAX_TEMPERATURE,
        step=0.1,
        key="model_temperature",
        help=t(
            "How freely the AI chooses its words. 0 gives the same answer "
            "to the same question and is best for facts; higher values "
            "vary the wording and make mistakes more likely."
        ),
    )
    st.toggle(
        t("Limit the length of answers"),
        key="model_limit_length",
        help=t(
            "Without a limit, the model decides how long an answer needs "
            "to be."
        ),
    )
    st.slider(
        t("Maximum tokens per answer"),
        MIN_ANSWER_TOKENS,
        MAX_ANSWER_TOKENS,
        step=100,
        key="model_max_tokens",
        disabled=not st.session_state.model_limit_length,
        help=t(
            "A token is about three quarters of a word. An answer that "
            "reaches the limit stops there, even in the middle of a "
            "sentence."
        ),
    )
    st.slider(
        t("Top-p"),
        MIN_TOP_P,
        1.0,
        step=0.05,
        key="model_top_p",
        help=t(
            "The share of likely next words the AI may choose from. 1 "
            "allows all of them; lower values keep to the most likely "
            "ones. Change this or the temperature, not both."
        ),
    )
    st.slider(
        t("Frequency penalty"),
        0.0,
        MAX_PENALTY,
        step=0.1,
        key="model_frequency_penalty",
        help=t(
            "Above 0, the AI repeats the same words less often. Some "
            "models ignore this setting."
        ),
    )
    st.slider(
        t("Presence penalty"),
        0.0,
        MAX_PENALTY,
        step=0.1,
        key="model_presence_penalty",
        help=t(
            "Above 0, the AI moves on to new topics more readily. Some "
            "models ignore this setting."
        ),
    )


def render_developer_page() -> None:
    st.title(t("Developer settings"))
    if not is_developer():
        # The page is not in the menu for others; this covers a direct call.
        st.error(
            t(
                "Only a developer of this app may open this page. Developers "
                "are named in `{variable}` in `.env`.",
                variable=DEVELOPER_VARIABLE,
            )
        )
        return
    st.caption(
        t(
            "The AI model, its instructions, and how it writes. What you save "
            "here applies to every account from the next request on. People "
            "who use the app do not see this page."
        )
    )
    saved = load_settings()
    # Widgets start at what is saved; changes wait for the Save button.
    for key, value in _state_of(saved).items():
        st.session_state.setdefault(key, value)
    if notice := st.session_state.pop(NOTICE_KEY, None):
        kind, text = notice
        (st.success if kind == "success" else st.error)(text)

    st.subheader(t("AI model"))
    st.selectbox(
        t("AI model"),
        model_ids(configured_chat_model()),
        format_func=model_label,
        key="developer_model",
        help=t(
            "The model that summarizes documents and answers questions. All "
            "models are reached through OpenRouter and receive only masked "
            "text. The default comes from OPENROUTER_MODEL in `.env`."
        ),
    )

    st.subheader(t("System prompt"))
    st.selectbox(
        t("Answer style"),
        list(ANSWER_STYLES),
        format_func=lambda style: t(ANSWER_STYLES[style].label),
        key="developer_style",
        help=t(
            "A style changes how the chat writes its answers. The rules of "
            "the assistant stay the same in every style."
        ),
    )
    st.caption(t(ANSWER_STYLES[st.session_state.developer_style].description))
    st.text_area(
        t("Additional instructions"),
        key="developer_extra",
        max_chars=MAX_EXTRA_INSTRUCTIONS,
        placeholder=t("For example: Address the user formally and name the sender of a letter first."),
        help=t(
            "Added to the chat's instructions after the fixed rules, as "
            "guidance on how to write. Text that tries to replace the rules "
            "is not saved."
        ),
    )
    with st.expander(t("Fixed rules (cannot be changed here)"), icon=":material/lock:"):
        st.caption(
            t(
                "The instructions every chat answer starts from, in the code "
                "(`chat_prompt.py`): tools, deadlines, sources, personal "
                "data, what the assistant declines, and the protection "
                "against prompt injection. The style and your additions are "
                "placed after them and cannot override them."
            )
        )
        st.code(
            chat_instructions(
                date.today(),
                "the user's saved documents",
                "(a random marker)",
                current_language(),
                memory=True,
            ),
            language=None,
            wrap_lines=True,
        )

    st.subheader(t("Search"))
    st.toggle(
        t("Check the passages before answering"),
        key="developer_grading",
        help=t(
            "On: before it answers, the AI checks the passages the search "
            "found, uses only those that help, and searches once more if a "
            "saved letter is missing. Off: every passage found is used, "
            "which saves one model call per question and makes answers "
            "less exact."
        ),
    )

    st.subheader(t("Model settings"))
    _render_model_settings()

    if _chosen() != saved:
        st.caption(":material/edit: " + t("You have changes that are not saved yet."))
    save_column, reset_column = st.columns(2)
    save_column.button(
        t("Save for all accounts"),
        on_click=_save,
        type="primary",
        icon=":material/save:",
        width="stretch",
    )
    reset_column.button(
        t("Reset to defaults"),
        on_click=_reset,
        icon=":material/restart_alt:",
        width="stretch",
    )

    st.subheader(t("Observability"))
    if tracing_configured():
        st.success(
            t(
                "Tracing is on. Every call to the AI model is recorded in "
                "Langfuse at {url}: the prompt and the reply as the model sees "
                "them (masked text), tokens, cost, and time. Accounts are named "
                "by a hash.",
                url=tracing_base_url(),
            ),
            icon=":material/monitoring:",
        )
    else:
        st.info(
            t(
                "Tracing is off. To record every call to the AI model in "
                "Langfuse, set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` "
                "in `.env` and restart the app."
            ),
            icon=":material/monitoring:",
        )
