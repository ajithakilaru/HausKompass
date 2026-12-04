"""A local log, so a failure can be traced after it was shown on screen.

Every entry is one line of JSON, so a monitoring tool can read, filter, and
count it: when, how serious, which event, where, and for which account and
trace. The account is named by a hash, never by its e-mail address.

The log holds no document or question text: an error is recorded with where
it happened, its type, and the code lines involved. The message is added
only for errors from the AI service and the database, whose messages
describe the request or the file, not the user's letters.
"""

import json
import logging
import os
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

from openai import OpenAIError

from document_assistant import database

LOG_FILE_NAME = "hauskompass.log"
# Set to 0 in `.env` to keep no log file.
LOG_VARIABLE = "HAUSKOMPASS_ERROR_LOG"
_LOG_BYTES = 1_000_000
_LOG_BACKUPS = 3

logger = logging.getLogger("hauskompass")
# Nothing is written until configure_logging() is called, as in tests.
logger.addHandler(logging.NullHandler())
logger.propagate = False

# The account the current work is done for, as a hash.
_account_hash: ContextVar[str | None] = ContextVar("account_hash", default=None)
# Tells the ID of the open Langfuse trace; set by observability.py.
_trace_id_provider: Callable[[], str | None] | None = None


def set_trace_id_provider(provider: Callable[[], str | None] | None) -> None:
    global _trace_id_provider
    _trace_id_provider = provider


@contextmanager
def log_account(account_hash: str | None) -> Iterator[None]:
    """Name the account in every entry written inside the block."""
    token = _account_hash.set(account_hash)
    try:
        yield
    finally:
        _account_hash.reset(token)


class JsonFormatter(logging.Formatter):
    """One entry as one line of JSON."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="seconds"),
            "level": record.levelname,
            **getattr(record, "fields", {"event": "message", "message": record.getMessage()}),
        }
        return json.dumps(entry, ensure_ascii=False, default=str)


def configure_logging(directory: Path) -> None:
    """Write the log to a rotating file in directory; safe to call again.

    Does nothing when HAUSKOMPASS_ERROR_LOG is 0, as in the tests.
    """
    if os.getenv(LOG_VARIABLE, "").strip().lower() in ("0", "false", "no", "off"):
        return
    if any(isinstance(handler, RotatingFileHandler) for handler in logger.handlers):
        return
    directory.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        directory / LOG_FILE_NAME,
        maxBytes=_LOG_BYTES,
        backupCount=_LOG_BACKUPS,
        encoding="utf-8",
        # The file is created with the first entry, not at every start.
        delay=True,
    )
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def _trace_id() -> str | None:
    if _trace_id_provider is None:
        return None
    try:
        return _trace_id_provider()
    except Exception:  # noqa: BLE001
        # A log entry is written with or without its trace.
        return None


def log_event(event: str, *, node: str | None = None, level: int = logging.INFO, **fields: object) -> None:
    """Write one entry. fields must hold no text from documents or questions."""
    if not logger.isEnabledFor(level):
        return
    entry = {
        "event": event,
        "node": node,
        "account_hash": _account_hash.get(),
        "trace_id": _trace_id(),
        **fields,
    }
    logger.log(
        level,
        event,
        extra={"fields": {key: value for key, value in entry.items() if value is not None}},
    )


def error_fields(where: str, error: Exception) -> dict[str, object]:
    """What is logged about an error, without any text from documents."""
    fields: dict[str, object] = {"where": where, "error_type": type(error).__name__}
    if isinstance(error, (OpenAIError, database.Error)):
        fields["message"] = str(error)
    frames = [
        f"{Path(frame.filename).name}:{frame.lineno} in {frame.name}"
        for frame in traceback.extract_tb(error.__traceback__)[-4:]
    ]
    if frames:
        fields["code"] = list(reversed(frames))
    return fields


def log_error(where: str, error: Exception, *, node: str | None = None) -> None:
    log_event("error", node=node, level=logging.ERROR, **error_fields(where, error))
