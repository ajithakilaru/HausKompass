"""Chat models the user can choose from, all reached through OpenRouter.

Every model listed supports tool calling and strict JSON-schema output on
OpenRouter, which the chat and the document extraction need.
"""

from dataclasses import dataclass

DEFAULT_CHAT_MODEL = "openai/gpt-4o-mini"


@dataclass(frozen=True)
class ModelOption:
    model_id: str
    name: str
    provider: str

    @property
    def label(self) -> str:
        return f"{self.name} ({self.provider})"


MODEL_OPTIONS = [
    ModelOption("openai/gpt-4.1-mini", "GPT-4.1 mini", "OpenAI"),
    ModelOption("openai/gpt-4o-mini", "GPT-4o mini", "OpenAI"),
    ModelOption("anthropic/claude-haiku-5.5", "Claude Haiku 5.5", "Anthropic"),
    ModelOption("anthropic/claude-sonnet-5.5", "Claude Sonnet 5.5", "Anthropic"),
    ModelOption("google/gemini-2.5-flash", "Gemini 2.5 Flash", "Google"),
]
_OPTIONS_BY_ID = {option.model_id: option for option in MODEL_OPTIONS}


def model_ids(configured_model: str) -> list[str]:
    """The selectable model IDs, including the one set in .env."""
    ids = [option.model_id for option in MODEL_OPTIONS]
    if configured_model not in _OPTIONS_BY_ID:
        ids.append(configured_model)
    return ids


def model_label(model_id: str) -> str:
    """A readable name such as "Claude Haiku 5.5 (Anthropic)"."""
    if option := _OPTIONS_BY_ID.get(model_id):
        return option.label
    provider, _, name = model_id.partition("/")
    return f"{name or provider} ({provider})" if name else model_id
