"""The tool that asks an external API for public holidays. No test uses the network."""

import io
import json
import tempfile
import unittest
import urllib.error
from datetime import date
from pathlib import Path
from unittest import mock

import database_key  # noqa: F401  (a key for the temporary test databases)
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from test_chat_tools import ScriptedChatModel
from test_document_search import RecordingEmbeddings

from document_assistant import holiday_api
from document_assistant.chat_graph import ChatContext, Retrieved, answer_question
from document_assistant.chat_prompt import chat_instructions
from document_assistant.chat_tools import TOOL_LABELS, build_chat_tools
from document_assistant.holiday_api import (
    API_URL,
    Holiday,
    HolidayLookupError,
    build_working_day_tool,
    fetch_holidays,
    holidays_of,
    parse_holidays,
    state_code,
    working_day_report,
)
from document_assistant.pii_masking import PiiMasker

TODAY = date(2026, 11, 22)
# As the API sends them.
PAYLOAD = [
    {
        "date": "2026-12-25",
        "localName": "Erster Weihnachtstag",
        "name": "Christmas Day",
        "global": True,
        "counties": None,
        "types": ["Public"],
    },
    {
        "date": "2026-12-26",
        "localName": "Zweiter Weihnachtstag",
        "name": "St. Stephen's Day",
        "global": True,
        "counties": None,
        "types": ["Public"],
    },
    {
        "date": "2026-11-18",
        "localName": "Buß- und Bettag",
        "name": "Repentance and Prayer Day",
        "global": False,
        "counties": ["DE-SN"],
        "types": ["Public"],
    },
    {
        "date": "2026-12-24",
        "localName": "Heiligabend",
        "name": "Christmas Eve",
        "global": True,
        "counties": None,
        "types": ["Bank"],
    },
]
NEXT_YEAR = [
    {
        "date": "2027-01-01",
        "localName": "Neujahr",
        "name": "New Year's Day",
        "global": True,
        "counties": None,
        "types": ["Public"],
    },
    {
        "date": "2027-01-06",
        "localName": "Heilige Drei Könige",
        "name": "Epiphany",
        "global": False,
        "counties": ["DE-BW", "DE-BY", "DE-ST"],
        "types": ["Public"],
    },
]


def fake_fetch(year: int) -> list[Holiday]:
    return parse_holidays({2026: PAYLOAD, 2027: NEXT_YEAR}.get(year, []))


class ParsingTests(unittest.TestCase):
    def test_holidays_are_read_with_the_states_they_apply_in(self) -> None:
        holidays = parse_holidays(PAYLOAD)

        # A bank holiday is no public holiday.
        self.assertEqual(len(holidays), 3)
        self.assertIsNone(holidays[0].states)
        self.assertEqual(holidays[2].states, frozenset({"SN"}))
        self.assertTrue(holidays[2].applies_in("SN"))
        self.assertFalse(holidays[2].applies_in("BW"))
        self.assertFalse(holidays[2].applies_in(None))

    def test_an_answer_of_another_shape_is_an_error_the_model_can_read(self) -> None:
        for payload in [{"error": "nope"}, [{"date": "not a date"}], [None]]:
            with self.subTest(payload), self.assertRaises(HolidayLookupError):
                parse_holidays(payload)

    def test_states_are_known_by_code_and_name(self) -> None:
        self.assertEqual(state_code("BW"), "BW")
        self.assertEqual(state_code("de-by"), "BY")
        self.assertEqual(state_code(" Nordrhein-Westfalen "), "NW")
        self.assertEqual(state_code("Bavaria"), "BY")
        self.assertIsNone(state_code(""))
        with self.assertRaises(ValueError):
            state_code("[ADDRESS_1]")


class RequestTests(unittest.TestCase):
    """What is sent to the API, and what happens when it does not answer."""

    def setUp(self) -> None:
        holiday_api._cache.clear()
        self.addCleanup(holiday_api._cache.clear)

    def test_only_the_year_is_sent_and_each_year_is_asked_once(self) -> None:
        requests = []

        def urlopen(request, timeout):
            requests.append((request.full_url, request.data, timeout))
            return io.BytesIO(json.dumps(PAYLOAD).encode())

        with mock.patch.object(holiday_api.urllib.request, "urlopen", urlopen):
            first = holidays_of(2026)
            second = holidays_of(2026)

        self.assertEqual(
            requests,
            [(API_URL.format(year=2026), None, holiday_api.API_TIMEOUT_SECONDS)],
        )
        self.assertEqual(requests[0][0], "https://date.nager.at/api/v3/PublicHolidays/2026/DE")
        self.assertIs(first, second)
        self.assertEqual(len(first), 3)

    def test_a_service_that_cannot_be_reached_is_reported_not_raised_raw(self) -> None:
        def urlopen(request, timeout):
            raise urllib.error.URLError("no route to host")

        with (
            mock.patch.object(holiday_api.urllib.request, "urlopen", urlopen),
            self.assertRaises(HolidayLookupError) as raised,
        ):
            fetch_holidays(2026)

        self.assertIn("could not be reached", str(raised.exception))
        # A failure is not remembered: the next question asks again.
        self.assertEqual(holiday_api._cache, {})


class WorkingDayTests(unittest.TestCase):
    def test_a_working_day(self) -> None:
        report = working_day_report(date(2026, 12, 23), None, fake_fetch)

        self.assertEqual(report["weekday"], "Wednesday")
        self.assertIs(report["is_working_day"], True)
        self.assertNotIn("next_working_day", report)

    def test_a_weekend_moves_to_monday(self) -> None:
        report = working_day_report(date(2026, 11, 28), None, fake_fetch)

        self.assertIs(report["is_working_day"], False)
        self.assertEqual(report["next_working_day"], "2026-11-30")
        self.assertIn("§ 193 BGB", report["rule"])

    def test_holidays_and_a_weekend_in_a_row_are_skipped_together(self) -> None:
        # Friday 25.12. and Saturday 26.12. are holidays, then Sunday.
        report = working_day_report(date(2026, 12, 25), None, fake_fetch)

        self.assertEqual(report["public_holiday"], "Erster Weihnachtstag (Christmas Day)")
        self.assertEqual(report["next_working_day"], "2026-12-28")
        self.assertEqual(report["next_working_day_weekday"], "Monday")

    def test_the_next_working_day_can_lie_in_the_next_year(self) -> None:
        # 1.1.2027 is a Friday.
        report = working_day_report(date(2027, 1, 1), None, fake_fetch)

        self.assertEqual(report["next_working_day"], "2027-01-04")

    def test_a_holiday_of_some_states_counts_only_there(self) -> None:
        in_saxony = working_day_report(date(2026, 11, 18), "SN", fake_fetch)
        self.assertIs(in_saxony["is_working_day"], False)
        self.assertEqual(in_saxony["next_working_day"], "2026-11-19")
        self.assertEqual(in_saxony["federal_state"], "Sachsen")

        in_hesse = working_day_report(date(2026, 11, 18), "HE", fake_fetch)
        self.assertIs(in_hesse["is_working_day"], True)
        self.assertEqual(
            in_hesse["public_holiday_only_in"],
            {"Buß- und Bettag (Repentance and Prayer Day)": ["Sachsen"]},
        )

    def test_without_a_state_a_regional_holiday_is_left_open(self) -> None:
        report = working_day_report(date(2027, 1, 6), None, fake_fetch)

        self.assertEqual(report["is_working_day"], "depends on the federal state")
        self.assertEqual(
            report["public_holiday_only_in"]["Heilige Drei Könige (Epiphany)"],
            ["Baden-Württemberg", "Bayern", "Sachsen-Anhalt"],
        )
        self.assertIn("which state", report["note"])


class ToolTests(unittest.TestCase):
    def test_the_tool_answers_in_json(self) -> None:
        tool = build_working_day_tool(TODAY, fake_fetch)

        report = json.loads(tool.invoke({"day": "2026-12-26", "state": "BW"}))

        self.assertEqual(report["next_working_day"], "2026-12-28")
        self.assertEqual(report["source"], "Public holidays from date.nager.at")

    def test_bad_arguments_are_errors_the_model_can_correct(self) -> None:
        tool = build_working_day_tool(TODAY, fake_fetch)

        for args in [
            {"day": "26.12.2026"},
            {"day": "2026-12-26", "state": "Atlantis"},
            {"day": "2040-01-01"},
        ]:
            with self.subTest(args), self.assertRaises(ValueError):
                tool.invoke(args)

    def test_the_chat_has_the_tool_and_is_told_when_to_use_it(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tools = build_chat_tools(
                RecordingEmbeddings(),
                "test-model",
                PiiMasker(),
                None,
                TODAY,
                Path(directory) / "documents.db",
                fetch_holidays=fake_fetch,
            )
        names = [tool.name for tool in tools]

        self.assertIn("check_working_day", names)
        # Every tool has a label for the chat.
        self.assertEqual(set(names) - set(TOOL_LABELS), set())
        self.assertIn("check_working_day", chat_instructions("x", "c", None))

    def _answer(self, fetch):
        model = ScriptedChatModel(
            AIMessage(
                content="",
                tool_calls=[{"name": "check_working_day", "args": {"day": "2026-12-26"}, "id": "call_1"}],
            ),
            AIMessage(content="The period ends on 28.12.2026, the next working day."),
        )
        with tempfile.TemporaryDirectory() as directory:
            tools = build_chat_tools(
                RecordingEmbeddings(),
                "test-model",
                PiiMasker(),
                None,
                TODAY,
                Path(directory) / "documents.db",
                fetch_holidays=fetch,
            )
            answer = answer_question(
                ChatContext(model, tools, lambda: Retrieved([]), TODAY),
                [HumanMessage(content="Does my deadline on 26.12.2026 move?")],
            )
        return model, answer

    def test_the_graph_runs_the_tool_and_accepts_its_date(self) -> None:
        model, answer = self._answer(fake_fetch)

        tool_message = model.received[1][-1]
        self.assertIsInstance(tool_message, ToolMessage)
        self.assertEqual(json.loads(tool_message.content)["next_working_day"], "2026-12-28")
        self.assertEqual([call.name for call in answer.tool_calls], ["check_working_day"])
        # The moved date comes from the tool, so it is not flagged.
        self.assertEqual(answer.unverified_dates, [])

    def test_an_api_that_is_down_does_not_break_the_answer(self) -> None:
        def down(year: int):
            raise HolidayLookupError("The public-holiday service could not be reached.")

        model, answer = self._answer(down)

        self.assertIn("The tool failed", model.received[1][-1].content)
        self.assertTrue(answer.tool_calls[0].failed)
        self.assertTrue(answer.text)


if __name__ == "__main__":
    unittest.main()
