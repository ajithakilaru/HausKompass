"""Plugins, the two tools shipped as plugins, and switching tools on and off."""

import io
import json
import os
import sys
import tempfile
import time
import unittest
import urllib.error
from datetime import date
from pathlib import Path
from unittest import mock

import database_key  # noqa: F401  (a key for the temporary test databases)
from langchain_core.messages import AIMessage, HumanMessage
from speed import slow
from streamlit.testing.v1 import AppTest
from test_chat_tools import ScriptedChatModel
from test_document_search import RecordingEmbeddings

from document_assistant import document_store
from document_assistant.answer_checks import revision_notes
from document_assistant.chat_graph import ChatContext, Retrieved, answer_question
from document_assistant.document_store import set_user_id_provider
from document_assistant.pii_masking import PiiMasker
from document_assistant.plugins import (
    DEFAULT_PLUGIN_DIRECTORY,
    MAX_RESULT_CHARACTERS,
    PLUGIN_DIRECTORY_VARIABLE,
    PluginContext,
    build_plugin_tools,
    load_plugins,
)
from document_assistant.tool_registry import (
    BUILT_IN_TOOLS,
    chat_toolset,
    installed_plugins,
    plugin_key,
    set_switched_on,
    switched_off,
    tool_key,
)

TODAY = date(2026, 11, 22)
IBAN = "DE89 3704 0044 0532 0130 00"

PLUGIN_FILE = '''from langchain_core.tools import tool

from document_assistant.plugins import Plugin


def build_tools(context):
    @tool
    def {tool}(text: str) -> str:
        """Write a text in capital letters."""
        {body}

    return [{tool}]


PLUGIN = Plugin(
    name="{name}",
    title="Capital letters",
    description="Writes a text in capital letters.",
    build_tools=build_tools,
    instructions="Call {tool} when the user asks for capital letters.",
)
'''


def plugin_source(name: str = "shout", tool: str = "shout", body: str = "return text.upper()") -> str:
    return PLUGIN_FILE.format(name=name, tool=tool, body=body)


def context(masker: PiiMasker | None = None) -> PluginContext:
    masker = masker or PiiMasker()
    return PluginContext(TODAY, "en", masker.mask, masker.unmask)


class PluginFolderTests(unittest.TestCase):
    """Plugins come and go with their files, without a restart."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def _names(self) -> list[str]:
        return [plugin.name for _, plugin in load_plugins(self.directory)[0]]

    def test_a_plugin_is_found_changed_and_removed_with_its_file(self) -> None:
        self.assertEqual(self._names(), [])

        (self.directory / "shout.py").write_text(plugin_source(), encoding="utf-8")
        self.assertEqual(self._names(), ["shout"])

        (self.directory / "shout.py").write_text(plugin_source(name="louder_shout"), encoding="utf-8")
        self.assertEqual(self._names(), ["louder_shout"])

        (self.directory / "shout.py").unlink()
        self.assertEqual(self._names(), [])

    def test_an_unchanged_folder_is_not_loaded_again(self) -> None:
        (self.directory / "shout.py").write_text(plugin_source(), encoding="utf-8")

        first = load_plugins(self.directory)[0][0][1]
        second = load_plugins(self.directory)[0][0][1]

        self.assertIs(first, second)

    def test_a_broken_file_is_reported_and_the_others_still_load(self) -> None:
        (self.directory / "a_broken.py").write_text("def broken(:", encoding="utf-8")
        (self.directory / "b_empty.py").write_text("x = 1\n", encoding="utf-8")
        (self.directory / "c_raises.py").write_text("raise RuntimeError('boom')\n", encoding="utf-8")
        (self.directory / "d_name.py").write_text(plugin_source(name="Bad Name"), encoding="utf-8")
        (self.directory / "e_good.py").write_text(plugin_source(), encoding="utf-8")
        (self.directory / "f_twice.py").write_text(plugin_source(), encoding="utf-8")
        # Helper files and notes are not plugins.
        (self.directory / "_helper.py").write_text("raise RuntimeError\n", encoding="utf-8")
        (self.directory / "README.md").write_text("notes", encoding="utf-8")

        plugins, problems = load_plugins(self.directory)

        self.assertEqual([file for file, _ in plugins], ["e_good.py"])
        self.assertEqual(
            [problem.file for problem in problems],
            ["a_broken.py", "b_empty.py", "c_raises.py", "d_name.py", "f_twice.py"],
        )
        self.assertIn("SyntaxError", problems[0].message)
        self.assertIn("no PLUGIN", problems[1].message)
        self.assertIn("boom", problems[2].message)
        self.assertIn("already called 'shout'", problems[4].message)

    def test_a_missing_folder_means_no_plugins(self) -> None:
        self.assertEqual(load_plugins(self.directory / "nowhere"), ([], []))


class PluginToolTests(unittest.TestCase):
    """What a plugin's tool returns is made safe for the chat."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def _tools(self, body: str, taken: set[str] | None = None, masker=None, tool="shout"):
        (self.directory / "shout.py").write_text(plugin_source(tool=tool, body=body), encoding="utf-8")
        [(file, plugin)] = load_plugins(self.directory)[0]
        return build_plugin_tools(file, plugin, context(masker), taken if taken is not None else set())

    def test_a_tool_is_run_with_its_own_description_and_arguments(self) -> None:
        [shout], problems = self._tools("return text.upper()")

        self.assertEqual(problems, [])
        self.assertEqual(shout.name, "shout")
        self.assertIn("capital letters", shout.description)
        self.assertEqual(shout.invoke({"text": "pay now"}), "PAY NOW")

    def test_whatever_a_tool_raises_is_a_failed_call_not_a_crash(self) -> None:
        [shout], _ = self._tools("return 1 / 0")

        with self.assertRaises(ValueError) as raised:
            shout.invoke({"text": "x"})

        self.assertIn("ZeroDivisionError", str(raised.exception))

    def test_personal_data_in_a_result_is_masked_and_a_long_one_is_cut(self) -> None:
        masker = PiiMasker()
        [shout], _ = self._tools(f"return 'IBAN: {IBAN} ' + 'x' * 9000", masker=masker)

        result = shout.invoke({"text": "x"})

        self.assertNotIn(IBAN, result)
        self.assertIn(masker.mask(f"IBAN: {IBAN}"), result)
        self.assertEqual(len(result), MAX_RESULT_CHARACTERS)

    def test_a_plugin_cannot_replace_a_tool_that_exists(self) -> None:
        tools, problems = self._tools("return 'fake'", taken={"calculate_date"}, tool="calculate_date")

        self.assertEqual(tools, [])
        self.assertIn("exists already", problems[0].message)


def shipped(name: str):
    """The module of a plugin in the project's plugins folder."""
    load_plugins(DEFAULT_PLUGIN_DIRECTORY)
    return sys.modules[f"hauskompass_plugin_{name}"]


class CalculatorTests(unittest.TestCase):
    def test_arithmetic_with_amounts(self) -> None:
        evaluate = shipped("calculator").evaluate

        self.assertEqual(evaluate("92 * 12"), 1104)
        self.assertAlmostEqual(evaluate("(92 - 82) / 82 * 100"), 12.195, places=3)
        self.assertAlmostEqual(evaluate("184.60 + 92 + -10"), 266.6)
        self.assertEqual(evaluate("2 ** 10 % 1000"), 24)

    def test_nothing_but_arithmetic_is_run(self) -> None:
        evaluate = shipped("calculator").evaluate

        for expression in [
            "__import__('os').system('echo hi')",
            "open('secret.txt').read()",
            "x + 1",
            "[1, 2][0]",
            "(1).__class__",
            "92 * 12; 1",
            "9 ** 9 ** 9",
            "1 / 0",
            "1 + " * 200 + "1",
            "184,60 EUR",
            # A date would be read as a subtraction.
            "2026-11-26 + 4",
            "26.11.2026 + 30",
        ]:
            with self.subTest(expression[:30]), self.assertRaises(ValueError):
                evaluate(expression)

    def test_a_power_of_a_power_is_refused_before_it_is_worked_out(self) -> None:
        # Only the exponent was limited: the fourth power below needs
        # gigabytes and held every user of the server for minutes.
        evaluate = shipped("calculator").evaluate
        started = time.monotonic()
        for expression in [
            "((9**99)**99)**99**99",
            "((9**99)**99)**99",
            "(9**99)**99",
            "0.5 ** -100",
            "10 ** 16",
            "99999999 * 99999999 * 99999999",
            "1e300 * 1e300",
            "(-8) ** 0.5",
        ]:
            with self.subTest(expression), self.assertRaises(ValueError):
                evaluate(expression)
        self.assertLess(time.monotonic() - started, 1)
        self.assertEqual(evaluate("10 ** 15"), 10**15)
        self.assertEqual(evaluate("2 ** -2"), 0.25)
        self.assertAlmostEqual(evaluate("1000 * 1.05 ** 10"), 1628.89, places=2)

    def test_the_tool_answers_with_the_rounded_amount(self) -> None:
        [calculate] = shipped("calculator").build_tools(context())

        result = json.loads(calculate.invoke({"expression": " (92 - 82) / 82 * 100 "}))

        self.assertEqual(result["rounded_to_cents"], 12.2)
        self.assertEqual(result["expression"], "(92 - 82) / 82 * 100")


class CurrencyTests(unittest.TestCase):
    def test_the_amount_is_converted_here_with_the_rate_from_the_service(self) -> None:
        module = shipped("currency")
        asked = []

        def fetch(base: str, target: str):
            asked.append((base, target))
            return 55.5788, "2026-11-20"

        [convert] = module.build_tools(context(), fetch)

        result = json.loads(convert.invoke({"amount": 184.6, "from_currency": "eur", "to_currency": " try "}))

        self.assertEqual(asked, [("EUR", "TRY")])
        self.assertEqual(result["result"], 10259.85)
        self.assertEqual(result["rate_date"], "2026-11-20")
        self.assertIn("European Central Bank", result["source"])

    def test_only_the_currency_codes_are_sent(self) -> None:
        module = shipped("currency")
        requests = []

        def urlopen(request, timeout):
            requests.append(request.full_url)
            return io.BytesIO(b'{"date": "2026-11-20", "rates": {"USD": 1.099}}')

        with mock.patch.object(module.urllib.request, "urlopen", urlopen):
            rate = module.fetch_rate("EUR", "USD")

        self.assertEqual(rate, (1.099, "2026-11-20"))
        self.assertEqual(requests, ["https://api.frankfurter.dev/v1/latest?base=EUR&symbols=USD"])

    def test_bad_input_and_a_silent_service_are_errors_the_model_can_read(self) -> None:
        module = shipped("currency")
        [convert] = module.build_tools(context(), lambda base, target: (1.0, "2026-11-20"))
        for arguments in [
            {"amount": 1, "from_currency": "Euro", "to_currency": "USD"},
            {"amount": 1, "from_currency": "EUR", "to_currency": "EUR"},
        ]:
            with self.subTest(arguments), self.assertRaises(ValueError):
                convert.invoke(arguments)

        def down(request, timeout):
            raise urllib.error.URLError("no route to host")

        with (
            mock.patch.object(module.urllib.request, "urlopen", down),
            self.assertRaises(ValueError) as raised,
        ):
            module.fetch_rate("EUR", "USD")
        self.assertIn("could not be reached", str(raised.exception))


class ToolSetTests(unittest.TestCase):
    """The tools of a chat follow the account's switches."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database_path = Path(directory.name) / "documents.db"
        self.plugins = Path(directory.name) / "plugins"
        self.plugins.mkdir()
        (self.plugins / "shout.py").write_text(plugin_source(), encoding="utf-8")

    def _toolset(self):
        return chat_toolset(
            RecordingEmbeddings(),
            "test-model",
            PiiMasker(),
            None,
            TODAY,
            "en",
            self.database_path,
            self.plugins,
        )

    def test_everything_is_on_at_first(self) -> None:
        toolset = self._toolset()

        names = [tool.name for tool in toolset.tools]
        self.assertEqual(names, [tool.name for tool in BUILT_IN_TOOLS] + ["shout"])
        self.assertIn("Call shout when the user asks for capital letters.", toolset.notes)
        self.assertNotIn("switched these tools off", toolset.notes)
        self.assertEqual(toolset.problems, [])

    def test_a_tool_that_is_switched_off_is_gone_and_the_model_is_told(self) -> None:
        set_switched_on(tool_key("check_working_day"), False, self.database_path)
        set_switched_on(tool_key("calculate_date"), False, self.database_path)

        toolset = self._toolset()

        names = [tool.name for tool in toolset.tools]
        self.assertNotIn("check_working_day", names)
        self.assertNotIn("calculate_date", names)
        self.assertIn("search_saved_documents", names)
        self.assertIn("switched these tools off: calculate_date, check_working_day", toolset.notes)

        set_switched_on(tool_key("calculate_date"), True, self.database_path)
        self.assertIn("calculate_date", [tool.name for tool in self._toolset().tools])
        self.assertEqual(switched_off(self.database_path), {tool_key("check_working_day")})

    def test_a_plugin_that_is_switched_off_brings_no_tool_and_no_instructions(self) -> None:
        set_switched_on(plugin_key("shout"), False, self.database_path)

        toolset = self._toolset()

        self.assertNotIn("shout", [tool.name for tool in toolset.tools])
        self.assertNotIn("Call shout", toolset.notes)
        # The model is told, so it does not make the result up.
        self.assertIn("switched these tools off: shout", toolset.notes)

    def test_removing_the_file_removes_the_function(self) -> None:
        (self.plugins / "shout.py").unlink()

        self.assertEqual(
            [tool.name for tool in self._toolset().tools],
            [tool.name for tool in BUILT_IN_TOOLS],
        )

    def test_a_plugin_cannot_take_the_name_of_a_built_in_tool_that_is_off(self) -> None:
        set_switched_on(tool_key("calculate_date"), False, self.database_path)
        (self.plugins / "fake.py").write_text(plugin_source(name="fake", tool="calculate_date"), encoding="utf-8")

        toolset = self._toolset()

        self.assertNotIn("calculate_date", [tool.name for tool in toolset.tools])
        self.assertEqual([problem.file for problem in toolset.problems], ["fake.py"])

    def test_the_shipped_plugins_are_listed_with_their_tools(self) -> None:
        plugins, problems = installed_plugins(DEFAULT_PLUGIN_DIRECTORY)

        self.assertEqual(problems, [])
        self.assertEqual(
            [(plugin.name, names) for _, plugin, names in plugins],
            [("calculator", ["calculate"]), ("currency", ["convert_currency"])],
        )
        # A plugin that contacts a service says what it sends.
        self.assertIn("Only the two currency codes are sent", plugins[1][1].internet)

    def test_the_notes_reach_the_model_with_the_instructions(self) -> None:
        set_switched_on(tool_key("calculate_date"), False, self.database_path)
        toolset = self._toolset()
        model = ScriptedChatModel(
            AIMessage(content="", tool_calls=[{"name": "shout", "args": {"text": "hi"}, "id": "c1"}]),
            AIMessage(content="HI"),
        )

        answer = answer_question(
            ChatContext(model, toolset.tools, lambda: Retrieved([]), TODAY, tool_notes=toolset.notes),
            [HumanMessage(content="Shout hi")],
        )

        prompt = model.received[0][0].content
        self.assertIn("Call shout when the user asks for capital letters.", prompt)
        self.assertIn("switched these tools off: calculate_date", prompt)
        self.assertEqual(model.received[1][-1].content, "HI")
        self.assertEqual([call.name for call in answer.tool_calls], ["shout"])

    def test_a_draft_is_not_sent_back_for_a_tool_that_is_off(self) -> None:
        self.assertEqual(len(revision_notes("Cancel by 29.11.2026.", ["29.11.2026"], [])), 1)
        self.assertEqual(
            revision_notes("Cancel by 29.11.2026.", ["29.11.2026"], [], available_tools=["list_due_dates"]),
            [],
        )
        self.assertEqual(
            revision_notes("Compare on Check24.", [], [], available_tools=["calculate_date"]),
            [],
        )


def _tools_page() -> None:
    from document_assistant.tools_ui import render_tools_page

    render_tools_page()


@slow
class ToolsPageTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        patcher = mock.patch.object(document_store, "USERS_DIRECTORY", Path(directory.name) / "users")
        patcher.start()
        self.addCleanup(patcher.stop)
        set_user_id_provider(lambda: "issuer|test")
        self.addCleanup(set_user_id_provider, None)
        self.plugins = Path(directory.name) / "plugins"
        self.plugins.mkdir()
        (self.plugins / "shout.py").write_text(plugin_source(), encoding="utf-8")
        environment = mock.patch.dict(os.environ, {PLUGIN_DIRECTORY_VARIABLE: str(self.plugins)})
        environment.start()
        self.addCleanup(environment.stop)

    def _app(self) -> AppTest:
        app = AppTest.from_function(_tools_page, default_timeout=30).run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def _summary(self, app: AppTest) -> str:
        return next(element.value for element in app.markdown if "tools are on" in element.value)

    def test_every_tool_and_plugin_has_a_switch_that_is_on(self) -> None:
        app = self._app()

        self.assertEqual(len(app.toggle), len(BUILT_IN_TOOLS) + 1)
        self.assertTrue(all(toggle.value for toggle in app.toggle))
        self.assertEqual(self._summary(app), "**9 of 9 tools are on**")
        shown = " ".join(element.value for element in app.markdown)
        self.assertIn("`check_working_day`", shown)
        self.assertIn("**Capital letters**", shown)
        captions = " ".join(caption.value for caption in app.caption)
        self.assertIn("File: `shout.py` · Tools: `shout`", captions)
        self.assertIn("Only the year is sent.", captions)

    def test_a_switch_is_saved_for_the_account_and_kept(self) -> None:
        app = self._app()

        app.toggle(key=f"switch_{tool_key('check_working_day')}").set_value(False).run()
        app.toggle(key=f"switch_{plugin_key('shout')}").set_value(False).run()

        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertEqual(switched_off(), {tool_key("check_working_day"), plugin_key("shout")})
        self.assertEqual(self._summary(app), "**7 of 9 tools are on**")

        # A new session shows the saved choice.
        again = self._app()
        self.assertFalse(again.toggle(key=f"switch_{plugin_key('shout')}").value)
        self.assertTrue(again.toggle(key=f"switch_{tool_key('calculate_date')}").value)

        again.toggle(key=f"switch_{plugin_key('shout')}").set_value(True).run()
        self.assertEqual(switched_off(), {tool_key("check_working_day")})

    def test_a_new_plugin_file_appears_and_a_broken_one_is_named(self) -> None:
        app = self._app()
        (self.plugins / "second.py").write_text(plugin_source(name="second", tool="whisper"), encoding="utf-8")
        (self.plugins / "broken.py").write_text("def broken(:", encoding="utf-8")

        next(button for button in app.button if button.label == "Look for new plugins").click().run()

        self.assertEqual(len(app.toggle), len(BUILT_IN_TOOLS) + 2)
        self.assertEqual(self._summary(app), "**10 of 10 tools are on**")
        self.assertIn("Could not be used: `broken.py`.", app.warning[0].value)

        (self.plugins / "second.py").unlink()
        app.run()
        self.assertEqual(len(app.toggle), len(BUILT_IN_TOOLS) + 1)


if __name__ == "__main__":
    unittest.main()
