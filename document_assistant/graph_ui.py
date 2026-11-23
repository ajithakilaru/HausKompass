"""The answer graph, drawn at the top right of the Documents page.

The diagram is built from the compiled LangGraph graph, so it always shows
the graph that actually runs. The nodes and edges an answer passed through
are highlighted, live while the answer is being made.
"""

from collections import Counter
from collections.abc import Sequence
from itertools import pairwise

import streamlit as st

from document_assistant.chat_graph import CHAT_GRAPH
from document_assistant.developer_access import developer_mode
from document_assistant.i18n import t

START, END = "__start__", "__end__"
# The accent colour of the theme in `.streamlit/config.toml`.
VISITED_COLOR = "#1f5fae"
WAITING_COLOR = "#eda100"


def traversed_edges(
    path: Sequence[str], waiting: str | None = None
) -> list[tuple[str, str]]:
    """The edges an answer took: from the question along path to the answer.

    waiting is the node the graph has stopped at for the user's decision;
    the edge into it counts as taken.
    """
    if not path:
        return []
    steps = [START, *path]
    edges = list(pairwise(steps))
    if waiting:
        edges.append((path[-1], waiting))
    elif path[-1] == "check":
        edges.append(("check", END))
    return edges


def graph_mermaid(path: Sequence[str] = (), waiting: str | None = None) -> str:
    """The answer graph as a Mermaid flowchart with the taken path highlighted."""
    graph = CHAT_GRAPH.get_graph()
    visits = Counter(path)
    lines = ["flowchart TD"]
    for node in graph.nodes:
        if node == START:
            lines.append(f"    {node}([{t('Question')}])")
        elif node == END:
            lines.append(f"    {node}([{t('Answer')}])")
        else:
            label = node.replace("_", " ")
            if visits[node] > 1:
                # A node in a loop can be passed several times.
                label += f" ×{visits[node]}"
            lines.append(f'    {node}["{label}"]')
    taken = set(traversed_edges(path, waiting))
    taken_links = []
    for number, edge in enumerate(graph.edges):
        # Dotted arrows are choices the graph makes while it runs.
        arrow = "-.->" if edge.conditional else "-->"
        lines.append(f"    {edge.source} {arrow} {edge.target}")
        if (edge.source, edge.target) in taken:
            taken_links.append(str(number))
    lines.append(
        f"    classDef visited fill:{VISITED_COLOR},stroke:{VISITED_COLOR},color:#ffffff"
    )
    lines.append(
        f"    classDef waiting fill:{WAITING_COLOR},stroke:{WAITING_COLOR},color:#000000"
    )
    visited = [node for node in graph.nodes if node in visits]
    if visited:
        ends = [START] + ([END] if (("check", END) in taken) else [])
        lines.append(f"    class {','.join([*ends, *visited])} visited")
    if waiting:
        lines.append(f"    class {waiting} waiting")
    if taken_links:
        lines.append(
            f"    linkStyle {','.join(taken_links)} stroke:{VISITED_COLOR},stroke-width:3px"
        )
    return "\n".join(lines)


def render_graph_panel(path: Sequence[str] = (), waiting: str | None = None) -> None:
    """Show the answer graph with the path of one answer, in developer mode."""
    if not developer_mode():
        return
    with st.container(border=True):
        st.subheader(t("Answer graph"), anchor=False)
        if waiting:
            st.warning(
                t("The answer is paused until you decide about the calendar entry."),
                icon=":material/pause_circle:",
            )
        st.mermaid_chart(
            graph_mermaid(path, waiting), alt=t("Graph of the steps behind an answer")
        )
        if path:
            st.caption(" → ".join(node.replace("_", " ") for node in path))
            st.caption(
                t(
                    "The highlighted steps show the path of the last answer "
                    "through the LangGraph graph. Dotted arrows are choices the "
                    "graph makes while it runs."
                )
            )
        else:
            st.caption(t("Ask a question to see which steps its answer takes."))
