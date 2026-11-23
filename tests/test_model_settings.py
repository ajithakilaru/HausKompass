"""The model settings, and what they do not reach.

The page that sets them is tested in test_developer_settings.py.
"""

import unittest

from document_assistant.document_ai import (
    CHAT_TEMPERATURE,
    ModelSettings,
    create_chat_model,
    exact,
)


class ModelSettingsTests(unittest.TestCase):
    def test_settings_left_at_their_default_are_not_sent(self) -> None:
        self.assertEqual(
            ModelSettings().request_options(), {"temperature": CHAT_TEMPERATURE}
        )

    def test_changed_settings_reach_the_model(self) -> None:
        settings = ModelSettings(
            temperature=0.7,
            max_tokens=500,
            top_p=0.9,
            frequency_penalty=0.3,
            presence_penalty=0.2,
        )

        model = create_chat_model("key", "openai/gpt-4o-mini", settings=settings)

        self.assertEqual(model.temperature, 0.7)
        self.assertEqual(model.max_tokens, 500)
        self.assertEqual(model.top_p, 0.9)
        self.assertEqual(model.frequency_penalty, 0.3)
        self.assertEqual(model.presence_penalty, 0.2)

    def test_without_settings_the_temperature_argument_is_used(self) -> None:
        model = create_chat_model("key", "openai/gpt-4o-mini", 0.4)

        self.assertEqual(model.temperature, 0.4)
        self.assertIsNone(model.max_tokens)

    def test_reading_values_always_uses_the_fixed_settings(self) -> None:
        tuned = create_chat_model(
            "key",
            "openai/gpt-4o-mini",
            settings=ModelSettings(1.2, 200, 0.5, 1.0, 1.0),
        )

        fixed = exact(tuned)

        self.assertEqual(fixed.temperature, CHAT_TEMPERATURE)
        self.assertIsNone(fixed.max_tokens)
        self.assertIsNone(fixed.top_p)
        self.assertIsNone(fixed.frequency_penalty)
        self.assertIsNone(fixed.presence_penalty)
        self.assertEqual(fixed.model_name, "openai/gpt-4o-mini")
        # The tuned model itself is unchanged.
        self.assertEqual(tuned.temperature, 1.2)
        self.assertEqual(tuned.max_tokens, 200)
        # A scripted model in a test is passed through.
        scripted = object()
        self.assertIs(exact(scripted), scripted)


if __name__ == "__main__":
    unittest.main()
