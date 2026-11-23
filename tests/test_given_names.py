"""Single given names are masked, also where they open a sentence."""

import json
import re
import unittest

from document_assistant.given_names import AMBIGUOUS, GIVEN_NAMES, given_name_spans
from document_assistant.i18n import LOCALE_DIRECTORY
from document_assistant.pii_masking import PiiMasker

# A given name opening a sentence, in each of the app's nine languages. The
# two NER models missed all of these: "Emre" they did not find at all.
OPENING_NAMES = [
    ("Laura hat die Rechnung bezahlt.", "Laura"),
    ("Daniel wants to cancel the car insurance.", "Daniel"),
    ("Emre elektrik faturasını ödedi.", "Emre"),
    ("Ayşe sigortayı iptal etmek istiyor.", "Ayşe"),
    ("Lucía quiere cancelar el contrato.", "Lucía"),
    ("Giulia ha ricevuto la bolletta.", "Giulia"),
    ("Camille a reçu la facture d'électricité.", "Camille"),
    ("Agnieszka dostała list z urzędu skarbowego.", "Agnieszka"),
    ("Дмитрий хочет расторгнуть договор.", "Дмитрий"),
    ("Наталья получила письмо из налоговой.", "Наталья"),
    ("أحمد استلم رسالة من مكتب الضرائب.", "أحمد"),
    ("فاطمة تريد إلغاء التأمين.", "فاطمة"),
]


class GivenNameListTests(unittest.TestCase):
    def test_a_given_name_opening_a_sentence_is_masked(self) -> None:
        for text, name in OPENING_NAMES:
            with self.subTest(text):
                masked = PiiMasker().mask(text)
                self.assertNotIn(name, masked)
                self.assertIn("[NAME_1]", masked)

    def test_a_surname_after_a_listed_name_goes_with_it(self) -> None:
        masker = PiiMasker()

        masked = masker.mask("Emre Yılmaz elektrik faturasını ödedi.")

        self.assertEqual(masked, "[NAME_1] elektrik faturasını ödedi.")
        self.assertEqual(masker.unmask(masked), "Emre Yılmaz elektrik faturasını ödedi.")

    def test_words_that_are_also_names_are_left_alone(self) -> None:
        for text in [
            "Ben faturayı ödedim.",  # Turkish "I"
            "Ella quiere cancelar el contrato.",  # Spanish "she"
            "Mia madre ha ricevuto la lettera.",  # Italian "my"
            "Can I cancel my contract?",
            "Deniz kenarında bir ev kiraladım.",  # Turkish "sea"
        ]:
            with self.subTest(text):
                self.assertEqual(PiiMasker().mask(text), text)
        for word in ("ben", "ella", "mia", "can", "deniz", "rosa", "pierre", "will", "max", "jan"):
            self.assertNotIn(word, GIVEN_NAMES, word)
        self.assertTrue(AMBIGUOUS.isdisjoint(GIVEN_NAMES))

    def test_a_name_in_a_hyphenated_street_or_in_lower_case_is_not_a_person(self) -> None:
        self.assertEqual(given_name_spans("Paul-Ehrlich-Straße 5"), [])
        self.assertEqual(given_name_spans("Hans-Böckler-Platz"), [])
        self.assertEqual(given_name_spans("laura"), [])
        self.assertEqual(given_name_spans("Laura"), [(0, 5)])

    def test_the_list_finds_nothing_in_text_without_person_names(self) -> None:
        # The app's own texts in nine languages hold no person names.
        texts = []
        for path in LOCALE_DIRECTORY.glob("*.json"):
            catalog = json.loads(path.read_text(encoding="utf-8"))
            texts += [*catalog, *catalog.values()]
        found = sorted({text[start:end] for text in texts for start, end in given_name_spans(text)})

        self.assertGreater(sum(len(re.findall(r"\w+", text)) for text in texts), 40_000)
        self.assertEqual(found, [])


class KnownGivenNameTests(unittest.TestCase):
    def test_the_given_name_of_a_known_person_is_masked_as_that_person(self) -> None:
        masker = PiiMasker()
        masker.mask("Vertragspartnerin: Hiltrud Mustermann")

        masked = masker.mask("Hat Hiltrud schon bezahlt?")

        # "Hiltrud" is not in the list; she is known from the letter.
        self.assertNotIn("hiltrud", GIVEN_NAMES)
        self.assertEqual(masked, "Hat [NAME_1] schon bezahlt?")
        self.assertEqual(masker.unmask(masked), "Hat Hiltrud Mustermann schon bezahlt?")

    def test_another_person_with_the_same_given_name_keeps_their_own_name(self) -> None:
        masker = PiiMasker()
        masker.mask("Mieterin: Hiltrud Beispiel")

        masked = masker.mask("Mitmieterin: Hiltrud Schmidt")

        # Not "Hiltrud Beispiel Schmidt": the full name is a person of its own.
        self.assertEqual(masker.unmask(masked), "Mitmieterin: Hiltrud Schmidt")
        self.assertNotIn("Hiltrud", masked)

    def test_a_given_name_shared_by_two_known_people_is_not_guessed(self) -> None:
        masker = PiiMasker()
        masker.mask("Mieterin Laura Beispiel und Mieterin Laura Schmidt wohnen hier.")

        masked = masker.mask("Laura hat bezahlt.")

        # Masked, as a common given name, but as nobody in particular.
        self.assertNotIn("Laura", masked)
        self.assertNotIn(masker.unmask(masked), ("Laura Beispiel hat bezahlt.", "Laura Schmidt hat bezahlt."))


if __name__ == "__main__":
    unittest.main()
