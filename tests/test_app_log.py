import logging
import tempfile
import unittest
from logging.handlers import RotatingFileHandler
from pathlib import Path
from unittest import mock

import httpx
from openai import APIConnectionError

from document_assistant import database
from document_assistant.app_log import (
    LOG_FILE_NAME,
    LOG_VARIABLE,
    configure_logging,
    error_summary,
    log_error,
    logger,
)


def _raised(error: Exception) -> Exception:
    try:
        raise error
    except Exception as caught:  # noqa: BLE001
        return caught


class ErrorSummaryTests(unittest.TestCase):
    def test_service_and_database_errors_keep_their_message(self) -> None:
        connection_error = APIConnectionError(
            request=httpx.Request("POST", "https://openrouter.ai/api/v1")
        )

        self.assertIn("Connection error", error_summary("chat answer", connection_error))
        self.assertIn(
            "database is locked",
            error_summary("save", database.OperationalError("database is locked")),
        )

    def test_other_errors_are_logged_without_their_message(self) -> None:
        error = _raised(ValueError("Brief an Laura Beispiel, Blumenweg 4"))

        summary = error_summary("chat answer", error)

        self.assertTrue(summary.startswith("chat answer: ValueError"))
        # The message may quote a letter; the code location does not.
        self.assertNotIn("Laura", summary)
        self.assertIn("test_app_log.py", summary)
        self.assertIn("in _raised", summary)


class LogFileTests(unittest.TestCase):
    def test_errors_are_written_to_the_log_file(self) -> None:
        # Another test may have started the app, which logs to the data folder.
        earlier = [
            handler
            for handler in logger.handlers
            if isinstance(handler, RotatingFileHandler)
        ]
        for handler in earlier:
            logger.removeHandler(handler)
            self.addCleanup(logger.addHandler, handler)
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.dict("os.environ", {LOG_VARIABLE: "1"}),
        ):
            configure_logging(Path(directory))
            # Calling it again adds no second file.
            configure_logging(Path(directory))
            handlers = [
                handler
                for handler in logger.handlers
                if isinstance(handler, RotatingFileHandler)
            ]
            try:
                log_error("chat answer", _raised(KeyError("choices")))
                for handler in handlers:
                    handler.flush()
                text = (Path(directory) / LOG_FILE_NAME).read_text(encoding="utf-8")
            finally:
                for handler in handlers:
                    logger.removeHandler(handler)
                    handler.close()
                logger.setLevel(logging.INFO if earlier else logging.NOTSET)

        self.assertEqual(len(handlers), 1)
        with mock.patch.dict("os.environ", {LOG_VARIABLE: "0"}):
            configure_logging(Path("unused"))
        self.assertFalse(
            any(isinstance(handler, RotatingFileHandler) for handler in logger.handlers)
        )
        self.assertIn("ERROR chat answer: KeyError", text)
        self.assertNotIn("choices", text)


if __name__ == "__main__":
    unittest.main()
