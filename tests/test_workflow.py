"""The Workflow page shows the steps the app really runs."""

import importlib
import unittest

from streamlit.testing.v1 import AppTest

from document_assistant.chat_graph import CHAT_GRAPH
from document_assistant.workflow_ui import (
    DOCUMENT_STEPS,
    FORM_STEPS,
    GRAPH_STEPS,
    steps_code,
    steps_mermaid,
    steps_table,
)


def _workflow_page() -> None:
    from document_assistant.workflow_ui import render_workflow_page

    render_workflow_page()


class WorkflowStepsTests(unittest.TestCase):
    def test_every_step_names_code_that_exists(self) -> None:
        for step in (*DOCUMENT_STEPS, *FORM_STEPS, *GRAPH_STEPS.values()):
            with self.subTest(step.code):
                module_name, name = step.code.split(".")
                module = importlib.import_module(f"document_assistant.{module_name}")
                self.assertTrue(hasattr(module, name))

    def test_every_node_of_the_answer_graph_is_explained(self) -> None:
        nodes = set(CHAT_GRAPH.get_graph().nodes) - {"__start__", "__end__"}

        self.assertEqual(set(GRAPH_STEPS), nodes)

    def test_the_model_never_gets_text_before_it_is_masked(self) -> None:
        for steps in (DOCUMENT_STEPS, FORM_STEPS):
            labels = [step.label for step in steps]
            first_model_step = next(
                number for number, step in enumerate(steps) if step.langchain
            )
            self.assertLess(labels.index("Mask personal data"), first_model_step)

    def test_the_diagram_links_the_steps_and_marks_the_langchain_ones(self) -> None:
        diagram = steps_mermaid(DOCUMENT_STEPS)

        self.assertTrue(diagram.startswith("flowchart TD"))
        self.assertEqual(diagram.count("-->"), len(DOCUMENT_STEPS) - 1)
        self.assertIn('s1["Mask personal data"]', diagram)
        # Embeddings, summary, details, and category go through LangChain.
        self.assertIn("class s3,s4,s5,s7 langchain", diagram)

    def test_the_table_has_a_row_for_every_step(self) -> None:
        table = steps_table(FORM_STEPS).splitlines()

        self.assertEqual(len(table), len(FORM_STEPS) + 2)
        self.assertIn("`with_structured_output`", table[5])
        self.assertIn(
            "4. Name the fields: `form_filling.read_form_fields`",
            steps_code(FORM_STEPS),
        )


class WorkflowPageTests(unittest.TestCase):
    def test_the_page_shows_three_workflows_and_the_building_blocks(self) -> None:
        app = AppTest.from_function(_workflow_page, default_timeout=30).run()

        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertEqual(len(app.tabs), 3)
        self.assertEqual(app.subheader[0].value, "LangChain building blocks")
        self.assertTrue(any("`ChatOpenAI`" in block.value for block in app.markdown))


if __name__ == "__main__":
    unittest.main()
