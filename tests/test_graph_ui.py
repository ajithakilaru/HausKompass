import unittest

from document_assistant.chat_graph import CHAT_GRAPH
from document_assistant.graph_ui import graph_mermaid, traversed_edges


def _links(diagram: str) -> list[str]:
    """The diagram's edges, in the order Mermaid numbers them for linkStyle."""
    return [line.strip() for line in diagram.splitlines() if "->" in line]


class TraversedEdgesTests(unittest.TestCase):
    def test_a_finished_answer_runs_from_the_question_to_the_answer(self) -> None:
        self.assertEqual(
            traversed_edges(["retrieve", "model", "check"]),
            [
                ("__start__", "retrieve"),
                ("retrieve", "model"),
                ("model", "check"),
                ("check", "__end__"),
            ],
        )

    def test_a_running_or_paused_answer_has_not_reached_the_end(self) -> None:
        self.assertEqual(traversed_edges([]), [])
        self.assertNotIn(("check", "__end__"), traversed_edges(["retrieve", "model"]))
        self.assertEqual(
            traversed_edges(["retrieve", "model", "tools"], waiting="confirm")[-1],
            ("tools", "confirm"),
        )


class GraphMermaidTests(unittest.TestCase):
    def test_the_diagram_shows_every_node_and_edge_of_the_real_graph(self) -> None:
        diagram = graph_mermaid()
        graph = CHAT_GRAPH.get_graph()

        self.assertTrue(diagram.startswith("flowchart TD"))
        for node in graph.nodes:
            with self.subTest(node):
                self.assertIn(f"    {node}[", diagram.replace("([", "["))
        self.assertEqual(len(_links(diagram)), len(graph.edges))
        # Choices made while the graph runs are dotted.
        self.assertIn("model -.-> tools", diagram)
        self.assertIn("retrieve -.-> model", diagram)
        self.assertIn("retrieve -.-> grade", diagram)
        self.assertIn("search_again --> grade", diagram)
        # Nothing is highlighted before a question was asked.
        self.assertNotIn("class ", diagram.replace("classDef", ""))
        self.assertNotIn("linkStyle", diagram)

    def test_the_path_of_an_answer_is_highlighted(self) -> None:
        path = ["retrieve", "model", "tools", "model", "check"]

        diagram = graph_mermaid(path)

        self.assertIn("class __start__,__end__,retrieve,model,tools,check visited", diagram)
        self.assertIn('model["model ×2"]', diagram)
        links = _links(diagram)
        style = next(line for line in diagram.splitlines() if "linkStyle" in line)
        highlighted = {
            links[int(number)] for number in style.split()[1].split(",")
        }
        self.assertEqual(
            highlighted,
            {
                "__start__ --> retrieve",
                "retrieve -.-> model",
                "model -.-> tools",
                "tools -.-> model",
                "model -.-> check",
                "check -.-> __end__",
            },
        )
        # Steps the answer did not take stay plain.
        self.assertNotIn("revise", diagram.split("class __start__")[1].split("\n")[0])

    def test_a_paused_answer_marks_the_node_it_waits_at(self) -> None:
        diagram = graph_mermaid(["retrieve", "model", "tools"], waiting="confirm")

        self.assertIn("class confirm waiting", diagram)
        self.assertIn("class __start__,retrieve,model,tools visited", diagram)
        links = _links(diagram)
        style = next(line for line in diagram.splitlines() if "linkStyle" in line)
        self.assertIn(
            "tools -.-> confirm",
            {links[int(number)] for number in style.split()[1].split(",")},
        )


if __name__ == "__main__":
    unittest.main()
