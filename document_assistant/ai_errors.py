"""What a user is told when the AI service fails.

The raw error ("Error code: 401 - User not found") means nothing to someone
reading a letter, and "please try again" is wrong advice when only whoever
runs the app can fix the cause. Each kind of failure gets one sentence on
what happened and what to do. The technical detail goes to the error log,
and developer mode shows it too.
"""

import streamlit as st
from langchain_openai.chat_models.base import OpenAIRefusalError
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    OpenAIError,
    PermissionDeniedError,
    RateLimitError,
)

from document_assistant.developer_access import developer_mode
from document_assistant.i18n import t

ACCESS = (
    "The AI service did not accept this app's access key, so nothing could be "
    "sent. Trying again will not help: please tell whoever runs the app."
)
CREDIT = (
    "The AI service has no credit left for this app. Please tell whoever "
    "runs the app."
)
BUSY = (
    "The AI service is busy right now. Please wait a minute and try again."
)
OFFLINE = (
    "The AI service could not be reached. Check your internet connection "
    "and try again."
)
UNAVAILABLE = (
    "The AI service has a problem right now. Please try again in a few "
    "minutes."
)
REJECTED = (
    "The AI service did not accept the request. If this happens again, "
    "please tell whoever runs the app."
)
FAILED = "The AI service could not answer. Please try again."
REFUSED = (
    "The AI model declined to read this document, so nothing was taken "
    "from it. You can still read the document yourself."
)
MESSAGES = (ACCESS, CREDIT, BUSY, OFFLINE, UNAVAILABLE, REJECTED, FAILED, REFUSED)

# What a call of the AI service can fail with, besides a broken reply. A
# refusal is not an OpenAIError: langchain_openai raises it as a plain
# Exception when the model declines to give structured output.
MODEL_ERRORS: tuple[type[Exception], ...] = (OpenAIError, OpenAIRefusalError)
# And a reply that does not fit what was asked for (OutputParserException
# and pydantic's ValidationError are ValueErrors).
READ_ERRORS: tuple[type[Exception], ...] = (*MODEL_ERRORS, ValueError)


def ai_error_text(error: Exception) -> str:
    """The sentence for a failure of the AI service, untranslated."""
    if isinstance(error, OpenAIRefusalError):
        return REFUSED
    if isinstance(error, (AuthenticationError, PermissionDeniedError)):
        return ACCESS
    if isinstance(error, APIStatusError) and error.status_code == 402:
        return CREDIT
    if isinstance(error, RateLimitError):
        return BUSY
    if isinstance(error, (APITimeoutError, APIConnectionError)):
        return OFFLINE
    if isinstance(error, APIStatusError) and error.status_code >= 500:
        return UNAVAILABLE
    if isinstance(error, APIStatusError):
        return REJECTED
    return FAILED


def ai_error_message(error: Exception) -> str:
    """What to show: the sentence in the user's language, in developer mode
    followed by the technical detail."""
    message = t(ai_error_text(error))
    if developer_mode():
        message += f" ({type(error).__name__}: {error})"
    return message


def show_ai_error(error: Exception) -> None:
    """Show a failure of the AI service on the page."""
    st.error(ai_error_message(error), icon=":material/cloud_off:")
