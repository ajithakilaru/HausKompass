"""Developer mode for tests that look at the technical parts of the app."""

import unittest
from unittest import mock

MODULES = (
    "document_assistant.chat_message_ui",
    "document_assistant.chat_ui",
    "document_assistant.graph_ui",
    "document_assistant.documents_ui",
)


def switch_on(test: unittest.TestCase, on: bool = True) -> None:
    """Show (or hide) what only developer mode shows, for the rest of a test."""
    for module in MODULES:
        patcher = mock.patch(f"{module}.developer_mode", return_value=on)
        patcher.start()
        test.addCleanup(patcher.stop)
