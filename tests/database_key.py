"""Give the tests a database key; the databases they create are temporary.

Imported by every test module that opens a database, so a single module can
also be run on its own.
"""

import os

from document_assistant.app_log import LOG_VARIABLE
from document_assistant.database import KEY_VARIABLE, generate_key

os.environ.setdefault(KEY_VARIABLE, generate_key())
# Errors that tests cause on purpose stay out of the app's own log file.
os.environ[LOG_VARIABLE] = "0"
