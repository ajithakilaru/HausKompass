import unittest
from unittest import mock

from document_assistant import name_recognition
from document_assistant.name_recognition import find_person_names, load_models


def _names(text: str) -> list[str]:
    return [span.text for span in find_person_names(text)]


class FindPersonNamesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        load_models()

    def test_a_text_read_before_is_not_put_through_the_models_again(self) -> None:
        text = "Der Mietvertrag wurde von Thomas Krüger gekündigt."
        first = find_person_names(text)

        with mock.patch.object(name_recognition, "_name_positions") as models:
            again = find_person_names(text)
            models.return_value = ()
            find_person_names(text + " Neu.")

        self.assertEqual(again, first)
        self.assertEqual([span.text for span in again], ["Thomas Krüger"])
        # Only the text that was new went to the models.
        models.assert_called_once_with(text + " Neu.")

    def test_only_the_texts_read_last_are_remembered_and_never_their_words(self) -> None:
        with mock.patch.object(name_recognition, "REMEMBERED_TEXTS", 3):
            for number in range(6):
                find_person_names(f"Brief {number} von Thomas Krüger.")

            self.assertLessEqual(len(name_recognition._remembered), 3)
        self.assertNotIn("Krüger", repr(name_recognition._remembered))

    def test_names_without_a_label_are_found(self) -> None:
        self.assertEqual(
            _names("Der Vertrag wurde von Thomas Krüger unterschrieben."),
            ["Thomas Krüger"],
        )

    def test_spans_point_at_the_name_in_the_text(self) -> None:
        text = "Sehr geehrte Frau Laura Beispiel,\nvielen Dank für Ihre Nachricht."

        [span] = find_person_names(text)

        # The greeting and the title stay readable; only the name is masked.
        self.assertEqual(span.text, "Laura Beispiel")
        self.assertEqual(text[span.start : span.end], "Laura Beispiel")

    def test_name_particles_stay_part_of_the_name(self) -> None:
        self.assertEqual(
            _names("Ursula von der Leyen hat den Brief erhalten."),
            ["Ursula von der Leyen"],
        )

    def test_names_in_other_languages_are_found_without_their_context(self) -> None:
        self.assertEqual(
            _names("Mi marido Pedro Sánchez no ha pagado la factura."),
            ["Pedro Sánchez"],
        )
        self.assertEqual(_names("Mehmet Demir faturayı ödemedi."), ["Mehmet Demir"])

    def test_german_nouns_and_companies_are_not_names(self) -> None:
        for text in [
            "Der Schadenfall wurde durch einen Sturm verursacht.",
            "Die Stadtwerke München GmbH hat eine Rechnung geschickt.",
            "Bitte wenden Sie sich an thomas.krueger@example.de.",
            "",
        ]:
            with self.subTest(text):
                self.assertEqual(_names(text), [])

    def test_words_that_open_a_chat_message_are_not_names(self) -> None:
        for text in [
            "Please add that deadline to my calendar.",
            "Sorry, I meant the electricity bill.",
            "Remember that I rent my flat.",
            "Lütfen bu tarihi takvimime ekle.",
            "Teşekkürler. Peki ne zamana kadar iptal edebilirim?",
            "Bonjour, que dois-je payer en novembre ?",
            "Grazie. Aggiungi la scadenza al mio calendario, per favore.",
            "Proszę dodać ten termin do mojego kalendarza.",
        ]:
            with self.subTest(text):
                self.assertEqual(_names(text), [])
        # A name in the same sentence is still found.
        self.assertEqual(_names("Please check the letter to Daniel Testmann."), ["Daniel Testmann"])

    def test_existing_placeholders_are_left_alone(self) -> None:
        self.assertEqual(_names("Der Brief ging an [NAME_1] und Thomas Krüger."), ["Thomas Krüger"])

    def test_a_name_does_not_span_a_line_break(self) -> None:
        self.assertEqual(_names("Thomas\nKrüger"), ["Thomas", "Krüger"])


if __name__ == "__main__":
    unittest.main()
