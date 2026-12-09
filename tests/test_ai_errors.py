"""A failure of the AI service is told in a sentence a user can act on."""

import unittest
from unittest import mock

import httpx
from langchain_core.exceptions import OutputParserException
from langchain_openai.chat_models.base import OpenAIRefusalError
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    OpenAIError,
    RateLimitError,
)

from document_assistant import ai_errors
from document_assistant.ai_errors import (
    ACCESS,
    BUSY,
    CREDIT,
    FAILED,
    MODEL_ERRORS,
    OFFLINE,
    READ_ERRORS,
    REFUSED,
    REJECTED,
    UNAVAILABLE,
    ai_error_message,
    ai_error_text,
)

REQUEST = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")


def _status(error_class, code: int, message: str = "error"):
    return error_class(message, response=httpx.Response(code, request=REQUEST), body=None)


class AiErrorTests(unittest.TestCase):
    def test_each_kind_of_failure_gets_its_own_advice(self) -> None:
        cases = [
            (_status(AuthenticationError, 401, "User not found."), ACCESS),
            (_status(APIStatusError, 402, "Insufficient credits"), CREDIT),
            (_status(RateLimitError, 429), BUSY),
            (APITimeoutError(REQUEST), OFFLINE),
            (APIConnectionError(request=REQUEST), OFFLINE),
            (_status(InternalServerError, 502), UNAVAILABLE),
            (_status(BadRequestError, 400, "model not found"), REJECTED),
            (OpenAIError("something else"), FAILED),
            (OpenAIRefusalError("I can't help with that."), REFUSED),
        ]
        for error, expected in cases:
            with self.subTest(type(error).__name__):
                self.assertEqual(ai_error_text(error), expected)

    def test_a_refusal_and_a_broken_reply_are_caught_like_a_failure_of_the_service(self) -> None:
        # A refusal is a plain Exception in langchain_openai, so the pages catch these tuples, not OpenAIError.
        self.assertFalse(issubclass(OpenAIRefusalError, OpenAIError))
        for error in (OpenAIRefusalError("no"), _status(RateLimitError, 429)):
            self.assertIsInstance(error, MODEL_ERRORS)
        for error in (OpenAIRefusalError("no"), OutputParserException("not JSON"), ValueError("bad")):
            self.assertIsInstance(error, READ_ERRORS)

    def test_a_user_sees_no_technical_detail_and_a_developer_does(self) -> None:
        error = _status(AuthenticationError, 401, "User not found.")

        with mock.patch.object(ai_errors, "developer_mode", return_value=False):
            for_user = ai_error_message(error)
        with mock.patch.object(ai_errors, "developer_mode", return_value=True):
            for_developer = ai_error_message(error)

        self.assertEqual(for_user, ACCESS)
        self.assertNotIn("401", for_user)
        self.assertNotIn("OpenRouter", for_user)
        self.assertIn("AuthenticationError", for_developer)
        self.assertIn("User not found", for_developer)


if __name__ == "__main__":
    unittest.main()
