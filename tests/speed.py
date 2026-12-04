"""Mark the tests that take long, so they can be left out while working.

Tests that open a page of the app, read a scan with the text recognition,
or run an evaluation case through the whole pipeline take seconds each;
together they are most of the suite's time. They are marked with @slow.

    uv run python -m unittest discover -s tests              everything (CI)
    HAUSKOMPASS_FAST_TESTS=1 uv run python -m unittest discover -s tests
                                                             without the slow ones

The fast tier is for the minutes between two edits. Run everything before
a commit; CI always does.
"""

import os
import unittest

FAST_VARIABLE = "HAUSKOMPASS_FAST_TESTS"


def fast_tier() -> bool:
    return os.getenv(FAST_VARIABLE, "").strip().lower() in ("1", "true", "yes", "on")


def slow(test):
    """Mark a test or a test class that the fast tier leaves out."""
    return unittest.skipIf(fast_tier(), f"slow; left out because {FAST_VARIABLE} is set")(test)
