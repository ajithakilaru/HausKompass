"""The demo offers made-up letters to download, for the workspace that is open."""

import io
import unittest
import zipfile

from streamlit.testing.v1 import AppTest

from document_assistant.demo_samples import PREFIX, sample_files, samples_zip


class SampleLetterTests(unittest.TestCase):
    def test_only_made_up_letters_are_offered_for_each_kind_of_workspace(self) -> None:
        personal, business = sample_files(False), sample_files(True)

        self.assertEqual((len(personal), len(business)), (18, 15))
        self.assertTrue(all(path.name.startswith(PREFIX) for path in [*personal, *business]))
        # A letter in the folder that is not marked as made up is not offered.
        self.assertNotIn("Kindergeld.pdf", [path.name for path in personal])
        # The e-invoice of the business dataset is an XML file.
        self.assertIn("SYNTHETISCH_07-xrechnung-atelierbedarf.xml", [path.name for path in business])

    def test_the_zip_holds_the_letters(self) -> None:
        archive = zipfile.ZipFile(io.BytesIO(samples_zip(False)))

        self.assertEqual(archive.namelist(), [path.name for path in sample_files(False)])
        first = sample_files(False)[0]
        self.assertEqual(archive.read(first.name), first.read_bytes())


def _sidebar_app(business: bool) -> None:
    from document_assistant.demo_samples import render_sample_letters

    render_sample_letters(business)


class SampleLetterSidebarTests(unittest.TestCase):
    def test_the_sidebar_offers_the_letters_of_the_open_workspace_and_says_where_to_upload_them(self) -> None:
        for business, count, page in ((False, 18, "Documents"), (True, 15, "Profile & inbox")):
            with self.subTest(business=business):
                app = AppTest.from_function(_sidebar_app, args=(business,), default_timeout=30).run()
                self.assertEqual(len(app.exception), 0, app.exception)
                [button] = app.sidebar.get("download_button")
                self.assertEqual(button.proto.label, f"Download sample letters ({count})")
                self.assertIn(f"on the {page} page", app.sidebar.caption[0].value)


if __name__ == "__main__":
    unittest.main()
