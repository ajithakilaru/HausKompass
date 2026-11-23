import json
import unittest

import database_key  # noqa: F401  (a key for the temporary test databases)
from streamlit.testing.v1 import AppTest

from document_assistant.model_choice import (
    MODEL_OPTIONS,
    model_ids,
    model_label,
)
from document_assistant.tool_visuals import (
    due_dates_chart,
    search_results_chart,
    tool_result_view,
)

DUE_DATES = [
    {
        "date": "2026-11-15",
        "description": "Electricity bill",
        "document": "strom.pdf",
        "page": 1,
        "in_calendar": True,
        "done": False,
        "days_from_today": 17,
    },
    {
        "date": "2026-11-29",
        "description": "Cancellation deadline",
        "document": "hausrat.pdf",
        "page": 2,
        "in_calendar": False,
        "done": False,
        "days_from_today": 31,
    },
]
SEARCH_RESULTS = [
    {"document": "hausrat.pdf", "category": "Insurance", "relevance": 0.42, "passages": ["a"]},
    {"document": "strom.pdf", "category": "Utilities", "relevance": 0.18, "passages": []},
]


def _views_app(due_dates: str, search_results: str) -> None:
    import json

    from document_assistant.tool_visuals import tool_result_view

    tool_result_view(
        "list_due_dates", {"from_date": "2026-11-01", "to_date": "2026-11-30"}, due_dates
    )()
    tool_result_view("search_saved_documents", {"query": "insurance"}, search_results)()
    tool_result_view(
        "look_up_household_rules",
        {"query": "premium increase"},
        json.dumps(
            {
                "notice": "General information, not legal advice.",
                "notes": [
                    {
                        "note": "Insurance - Premium increase",
                        "text": "You may cancel.\nSources: § 40 VVG",
                    }
                ],
            }
        ),
    )()


class ToolResultViewTests(unittest.TestCase):
    def test_results_without_a_visual_view_return_none(self) -> None:
        self.assertIsNone(
            tool_result_view("list_due_dates", {}, "No due dates between a and b.")
        )
        self.assertIsNone(tool_result_view("search_saved_documents", {}, "[]"))
        self.assertIsNone(tool_result_view("unknown_tool", {}, "{}"))

    def test_due_dates_chart_marks_today_and_status(self) -> None:
        spec = due_dates_chart(DUE_DATES).to_dict()

        today_layer, _, points_layer = spec["layer"]
        self.assertIn("2026-10-29", json.dumps(spec["datasets"]))
        self.assertEqual(today_layer["mark"]["type"], "rule")
        self.assertEqual(
            points_layer["encoding"]["color"]["scale"]["domain"],
            ["In calendar", "Not in calendar", "Done"],
        )

    def test_search_chart_has_one_bar_per_document(self) -> None:
        spec = search_results_chart(SEARCH_RESULTS).to_dict()
        [data] = spec["datasets"].values()
        self.assertEqual([row["Document"] for row in data], ["hausrat.pdf", "strom.pdf"])

    def test_views_render_charts_and_notes(self) -> None:
        app = AppTest.from_function(
            _views_app,
            args=(json.dumps(DUE_DATES), json.dumps(SEARCH_RESULTS)),
            default_timeout=30,
        ).run()

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.get("vega_lite_chart")), 2)
        captions = [caption.value for caption in app.caption]
        self.assertIn("2 due date(s) between 01.11.2026 and 30.11.2026", captions)
        self.assertIn("General information, not legal advice.", captions)
        self.assertIn(
            "- **Insurance - Premium increase** – § 40 VVG",
            [element.value for element in app.markdown],
        )


def _newer_views_app() -> None:
    import json

    from document_assistant.tool_visuals import tool_result_view

    calls = [
        (
            "check_working_day",
            {"day": "2027-05-01"},
            {
                "date": "2027-05-01",
                "weekday": "Saturday",
                "federal_state": "not given",
                "public_holiday": "Tag der Arbeit (Labour Day)",
                "is_working_day": False,
                "next_working_day": "2027-05-03",
                "next_working_day_weekday": "Monday",
                "rule": "It ends on the next working day (§ 193 BGB).",
            },
        ),
        (
            "check_working_day",
            {"day": "2027-01-06"},
            {
                "date": "2027-01-06",
                "weekday": "Wednesday",
                "federal_state": "not given",
                "is_working_day": "depends on the federal state",
            },
        ),
        (
            "calculate",
            {"expression": "(92-82)*12"},
            {"expression": "(92-82)*12", "result": 120, "rounded_to_cents": 120},
        ),
        (
            "convert_currency",
            {"amount": 184.6, "from_currency": "EUR", "to_currency": "TRY"},
            {
                "amount": 184.6,
                "from": "EUR",
                "to": "TRY",
                "rate": 55.5788,
                "rate_date": "2026-11-20",
                "result": 10259.85,
                "source": "Reference rate of the European Central Bank.",
                "note": "A bank charges its own rate.",
            },
        ),
        (
            "remember_about_user",
            {"memory": "The user rents their flat."},
            {"status": "remembered", "memory": "The user rents their flat."},
        ),
    ]
    for name, args, result in calls:
        tool_result_view(name, args, json.dumps(result))()


class NewerToolViewTests(unittest.TestCase):
    def test_the_newer_tools_have_a_view_of_their_own(self) -> None:
        app = AppTest.from_function(_newer_views_app, default_timeout=30).run()

        self.assertEqual(len(app.exception), 0, app.exception)
        metrics = {(metric.label, metric.value) for metric in app.metric}
        for expected in [
            ("Date", "01.05.2027"),
            ("Working day", "No"),
            ("Next working day", "03.05.2027"),
            ("Working day", "Depends"),
            ("Calculation", "(92-82)*12"),
            ("Result", "120.00"),
            ("Amount", "184.60 EUR"),
            ("Exchange rate", "55.5788"),
            ("Result", "10,259.85 TRY"),
        ]:
            self.assertIn(expected, metrics)
        captions = " | ".join(caption.value for caption in app.caption)
        self.assertIn("Tag der Arbeit (Labour Day)", captions)
        self.assertIn("depends on the federal state", captions)
        self.assertIn("A bank charges its own rate.", captions)
        self.assertIn("Saved in the memory", captions)
        self.assertIn("The user rents their flat.", " ".join(m.value for m in app.markdown))

    def test_no_view_is_shown_for_a_result_that_does_not_fit(self) -> None:
        self.assertIsNone(tool_result_view("calculate", {}, "The tool failed: no"))


class ModelChoiceTests(unittest.TestCase):
    def test_several_providers_are_offered(self) -> None:
        providers = {option.provider for option in MODEL_OPTIONS}
        self.assertTrue({"OpenAI", "Anthropic", "Google"} <= providers)

    def test_the_configured_model_is_always_selectable(self) -> None:
        self.assertEqual(
            model_ids("openai/gpt-4o-mini"), [option.model_id for option in MODEL_OPTIONS]
        )
        self.assertEqual(model_ids("qwen/qwen3.8-flash")[-1], "qwen/qwen3.8-flash")

    def test_labels(self) -> None:
        self.assertEqual(
            model_label("anthropic/claude-haiku-5.5"), "Claude Haiku 5.5 (Anthropic)"
        )
        self.assertEqual(model_label("qwen/qwen3.8-flash"), "qwen3.8-flash (qwen)")


if __name__ == "__main__":
    unittest.main()
