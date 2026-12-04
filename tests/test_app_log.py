import json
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
    error_fields,
    log_account,
    log_error,
    log_event,
    logger,
    set_trace_id_provider,
)


def _raised(error: Exception) -> Exception:
    try:
        raise error
    except Exception as caught:  # noqa: BLE001
        return caught


class ErrorSummaryTests(unittest.TestCase):
    def test_service_and_database_errors_keep_their_message(self) -> None:
        connection_error = APIConnectionError(request=httpx.Request("POST", "https://openrouter.ai/api/v1"))

        self.assertIn("Connection error", error_fields("chat answer", connection_error)["message"])
        self.assertEqual(
            error_fields("save", database.OperationalError("database is locked"))["message"],
            "database is locked",
        )

    def test_other_errors_are_logged_without_their_message(self) -> None:
        error = _raised(ValueError("Brief an Laura Beispiel, Blumenweg 4"))

        fields = error_fields("chat answer", error)

        self.assertEqual((fields["where"], fields["error_type"]), ("chat answer", "ValueError"))
        # The message may quote a letter; the code location does not.
        self.assertNotIn("Laura", json.dumps(fields))
        self.assertIn("test_app_log.py", fields["code"][0])
        self.assertIn("in _raised", fields["code"][0])


class LogFileTests(unittest.TestCase):
    def test_errors_are_written_to_the_log_file(self) -> None:
        # Another test may have started the app, which logs to the data folder.
        earlier = [handler for handler in logger.handlers if isinstance(handler, RotatingFileHandler)]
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
            handlers = [handler for handler in logger.handlers if isinstance(handler, RotatingFileHandler)]
            try:
                log_error("chat answer", _raised(KeyError("choices")))
                set_trace_id_provider(lambda: "trace-1")
                self.addCleanup(set_trace_id_provider, None)
                with log_account("0123456789abcdef"):
                    log_event("tool_failed", node="tools", tool="calculate_date")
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
        self.assertFalse(any(isinstance(handler, RotatingFileHandler) for handler in logger.handlers))
        self.assertNotIn("choices", text)
        # Every entry is one line of JSON that a monitoring tool can read.
        error, event = (json.loads(line) for line in text.splitlines())
        self.assertEqual(
            (error["level"], error["event"], error["where"], error["error_type"]),
            ("ERROR", "error", "chat answer", "KeyError"),
        )
        self.assertNotIn("account_hash", error)
        self.assertEqual(
            {key: event[key] for key in ("event", "node", "account_hash", "trace_id", "tool")},
            {
                "event": "tool_failed",
                "node": "tools",
                "account_hash": "0123456789abcdef",
                "trace_id": "trace-1",
                "tool": "calculate_date",
            },
        )
        self.assertIn("time", event)


if __name__ == "__main__":
    unittest.main()
