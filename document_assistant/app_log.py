"""A local error log, so a failure can be traced after it was shown on screen.

The log holds no document or question text: it records where an error
happened, its type, and the code lines involved. The message is added only
for errors from the AI service and the database, whose messages describe the
request or the file, not the user's letters.
"""

import logging
import os
import traceback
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
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def error_summary(where: str, error: Exception) -> str:
    """One log entry for an error, without any text from documents."""
    summary = f"{where}: {type(error).__name__}"
    if isinstance(error, (OpenAIError, database.Error)):
        summary += f": {error}"
    frames = [
        f"{Path(frame.filename).name}:{frame.lineno} in {frame.name}"
        for frame in traceback.extract_tb(error.__traceback__)[-4:]
    ]
    return summary + (" | " + " < ".join(reversed(frames)) if frames else "")


def log_error(where: str, error: Exception) -> None:
    logger.error(error_summary(where, error))
