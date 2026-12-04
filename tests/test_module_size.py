import unittest
from pathlib import Path

PROJECT_DIRECTORY = Path(__file__).resolve().parent.parent
# A file past this length usually does several jobs. rag_evaluation.py had
# grown to 980 lines of scoring, judging, storage, and a command line before
# it was split.
MOST_LINES = 750


class ModuleSizeTests(unittest.TestCase):
    def test_no_file_of_the_app_does_too_much(self) -> None:
        files = [
            PROJECT_DIRECTORY / "app.py",
            *(PROJECT_DIRECTORY / "document_assistant").glob("*.py"),
            *(PROJECT_DIRECTORY / "plugins").glob("*.py"),
        ]
        self.assertGreater(len(files), 50)
        too_long = {
            path.name: lines
            for path in files
            if (lines := len(path.read_text(encoding="utf-8").splitlines())) > MOST_LINES
        }
        self.assertEqual(too_long, {}, f"Split these files: more than {MOST_LINES} lines")


if __name__ == "__main__":
    unittest.main()
