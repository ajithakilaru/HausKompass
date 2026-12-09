"""A possible overlap of two policies that a person marked as verified is no longer shown."""

import unittest

import business_samples as samples
import contract_samples as contracts_of
import database_key  # noqa: F401  (a key for the temporary test databases)
from speed import slow
from streamlit.testing.v1 import AppTest
from test_contracts import _ContractTestCase

from document_assistant.business_chat_tools import contract_overview
from document_assistant.business_profile import save_profile
from document_assistant.coverage_checks import POSSIBLE_OVERLAP
from document_assistant.overlap_reviews import (
    mark_verified,
    overlap_id,
    show_again,
    split_verified,
    verified_overlaps,
)


class _TwoPoliciesTestCase(_ContractTestCase):
    def setUp(self) -> None:
        super().setUp()
        save_profile(samples.PROFILE)
        self._put("versicherungsschein.pdf", contracts_of.policy())
        self._put("zweite-police.pdf", contracts_of.policy("AS-99-12", insurer=contracts_of.OTHER_INSURER))


class OverlapReviewTests(_TwoPoliciesTestCase):
    def test_a_verified_overlap_is_left_out_until_it_is_shown_again(self) -> None:
        [overlap] = self._findings()
        self.assertEqual(overlap.status, POSSIBLE_OVERLAP)
        self.assertEqual(len(overlap.contracts), 2)

        mark_verified(overlap)

        self.assertEqual(verified_overlaps(), {overlap_id(overlap)})
        # Read again, as the page does on its next run.
        self.assertEqual(split_verified(self._findings()), ([], [overlap]))

        show_again(overlap_id(overlap))

        self.assertEqual(verified_overlaps(), set())
        self.assertEqual(split_verified(self._findings()), ([overlap], []))

    def test_a_third_policy_of_the_kind_is_a_new_overlap(self) -> None:
        [overlap] = self._findings()
        mark_verified(overlap)

        self._put("dritte-police.pdf", contracts_of.policy("DR-33-77", insurer=contracts_of.OTHER_INSURER))

        shown, verified = split_verified(self._findings())
        self.assertEqual(verified, [overlap])
        self.assertEqual(len(shown), 2)
        self.assertTrue(all(finding.status == POSSIBLE_OVERLAP for finding in shown))

    def test_only_a_possible_overlap_can_be_marked(self) -> None:
        self._put("gewerbemietvertrag.pdf", contracts_of.lease())
        other = next(finding for finding in self._findings() if finding.status != POSSIBLE_OVERLAP)

        with self.assertRaises(ValueError):
            mark_verified(other)
        self.assertEqual(verified_overlaps(), set())

    def test_the_assistant_hears_that_the_overlap_was_verified(self) -> None:
        [overlap] = self._findings()
        mark_verified(overlap)

        overview = contract_overview()

        self.assertEqual(overview["findings"], [])
        self.assertEqual(
            overview["overlaps_verified_by_the_user"],
            ["Two policies with different numbers are both: Business liability insurance (Betriebshaftpflicht)."],
        )


def _contracts_app() -> None:
    from document_assistant.contracts_ui import render_contracts_page

    render_contracts_page()


@slow
class OverlapPageTests(_TwoPoliciesTestCase):
    def _run(self, app: AppTest) -> AppTest:
        app.run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def _text(self, app: AppTest) -> str:
        return " | ".join(element.value for element in app.markdown)

    def _to_check(self, app: AppTest) -> str:
        return next(metric.value for metric in app.metric if metric.label == "Findings to check")

    def test_mark_as_verified_removes_the_overlap_and_show_again_brings_it_back(self) -> None:
        [overlap] = self._findings()
        app = self._run(AppTest.from_function(_contracts_app, default_timeout=60))
        self.assertIn(":violet[**Possible overlap**]", self._text(app))
        self.assertEqual(self._to_check(app), "1")

        app.button(key=f"overlap_verified_{overlap_id(overlap)}").click()
        app = self._run(app)

        self.assertNotIn(":violet[**Possible overlap**]", self._text(app))
        self.assertEqual(self._to_check(app), "0")
        self.assertEqual(
            [found.value for found in app.success],
            ["Marked as verified. The overlap is no longer shown among the findings."],
        )
        self.assertIn(
            "No finding is left to check: you marked the possible overlaps as verified.",
            [caption.value for caption in app.caption],
        )
        self.assertIn("Verified overlaps (1)", [expander.label for expander in app.expander])

        # Still verified when the page is opened again.
        app = self._run(AppTest.from_function(_contracts_app, default_timeout=60))
        self.assertNotIn(":violet[**Possible overlap**]", self._text(app))

        app.button(key=f"overlap_show_again_{overlap_id(overlap)}").click()
        app = self._run(app)

        self.assertIn(":violet[**Possible overlap**]", self._text(app))
        self.assertEqual(self._to_check(app), "1")
        self.assertNotIn("Verified overlaps (1)", [expander.label for expander in app.expander])


if __name__ == "__main__":
    unittest.main()
