"""A failure of the AI service is told in a sentence a user can act on."""

import unittest
from unittest import mock

import httpx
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
    OFFLINE,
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
        ]
        for error, expected in cases:
            with self.subTest(type(error).__name__):
                self.assertEqual(ai_error_text(error), expected)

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
