"""The Workflow page: what the app does with a document, a question, a form.

Each workflow is drawn as a diagram next to a table of its steps. A step
names the code that runs it and the LangChain or LangGraph part it uses, so
the page shows where LangChain sits in the app. The answer workflow is drawn
from the compiled LangGraph graph itself.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import streamlit as st

from document_assistant.chat_graph import CHAT_GRAPH
from document_assistant.graph_ui import VISITED_COLOR, graph_mermaid
from document_assistant.i18n import t


@dataclass(frozen=True)
class Step:
    label: str
    detail: str
    # The function or class in the document_assistant package that runs it.
    code: str
    # The LangChain or LangGraph part it uses; None for plain local code.
    langchain: str | None = None


_READ = Step(
    "Read the text",
    "The text is read from the PDF, or from a photo by text recognition.",
    "pdf_reader.extract_pdf_text",
)
_MASK = Step(
    "Mask personal data",
    "Names, addresses, and ID numbers are replaced by placeholders such as [NAME_1].",
    "pii_masking.PiiMasker",
)
_CLEAN = Step(
    "Remove hidden instructions",
    "Passages that try to give the AI instructions are removed.",
    "prompt_injection.neutralize_injection",
)
_INDEX = Step(
    "Index for questions",
    "The masked text is split into passages and each one is turned into a vector.",
    "document_embeddings.build_document_index",
    "OpenAIEmbeddings",
)

DOCUMENT_STEPS = (
    _READ,
    _MASK,
    _CLEAN,
    _INDEX,
    Step(
        "Summarize",
        "The model writes a summary in your language.",
        "document_ai.summarize_document",
        "ChatOpenAI",
    ),
    Step(
        "Extract the details",
        "The model names the document type and fills in the fixed list of "
        "fields for that type.",
        "document_extraction.extract_document_details",
        "with_structured_output",
    ),
    Step(
        "Check the evidence",
        "Quotes that are not word for word in the document are removed.",
        "document_extraction.verify_extraction",
    ),
    Step(
        "Suggest a category",
        "The model proposes a category for your library.",
        "document_ai.suggest_document_category",
        "ChatOpenAI",
    ),
    Step(
        "Restore personal data",
        "The placeholders are replaced by the real values again.",
        "document_extraction.unmask_extraction",
    ),
    Step(
        "Save encrypted",
        "If you choose to keep the document, it is stored in your encrypted database.",
        "document_store.save_document",
    ),
)

FORM_STEPS = (
    _READ,
    _MASK,
    _CLEAN,
    Step(
        "Name the fields",
        "The model lists the fields of the form and what each one asks for, "
        "never a value.",
        "form_filling.read_form_fields",
        "with_structured_output",
    ),
    Step(
        "Fill in the values",
        "The values come from the key data of your saved documents.",
        "form_filling.known_values",
    ),
    Step(
        "Write the PDF",
        "The values are written into a copy of a fillable PDF.",
        "form_filling.fill_pdf_form",
    ),
    _INDEX,
)

# The nodes of the answer graph: what each one does and what it is built on.
GRAPH_STEPS = {
    "retrieve": Step(
        "retrieve",
        "The masked question is compared with your documents; the best "
        "passages become the context. What you asked the assistant to "
        "remember is added from its memory.",
        "chat_retrieval.retrieve",
        "OpenAIEmbeddings",
    ),
    "grade": Step(
        "grade",
        "The model checks the passages against your question. Passages that "
        "do not help are left out, and if a letter that should hold the "
        "answer is missing, the model writes a new search query.",
        "chat_retrieval.grade",
        "with_structured_output",
    ),
    "search_again": Step(
        # Written as the diagram writes it.
        "search again",
        "The search runs once more with the new query. What it finds is "
        "graded as well.",
        "chat_retrieval.search_again",
        "OpenAIEmbeddings",
    ),
    "model": Step(
        "model",
        "The model answers, or asks for a tool.",
        "chat_graph._call_model",
        "ChatOpenAI.bind_tools",
    ),
    "tools": Step(
        "tools",
        "The tools the model asked for are run, such as the document search "
        "or the date calculation.",
        "chat_graph._run_tools",
        "@tool",
    ),
    "confirm": Step(
        "confirm",
        "The answer waits until you decide about a suggested calendar entry "
        "or something to remember.",
        "chat_graph._confirm",
        "interrupt",
    ),
    "final_answer": Step(
        # Written as the diagram writes it.
        "final answer",
        "After several rounds of tools, the model has to answer with what it has.",
        "chat_graph._final_answer",
        "ChatOpenAI.bind_tools",
    ),
    "check": Step(
        "check",
        "The dates and sources of the answer are checked against the evidence.",
        "chat_graph._check_answer",
        "StateGraph",
    ),
    "revise": Step(
        "revise",
        "A draft that fails the check goes back to the model.",
        "chat_graph._revise",
        "StateGraph",
    ),
}

# The parts of LangChain and LangGraph the app is built on.
BUILDING_BLOCKS = {
    "ChatOpenAI": "Every call to the AI model, through OpenRouter.",
    "with_structured_output": "Document details, form fields, and the grading "
    "of search results in a fixed schema.",
    "OpenAIEmbeddings": "Vectors for searching your documents and the reference notes.",
    "@tool": "The tools the chat can call.",
    "StateGraph": "The steps of an answer, with their loops and choices.",
    "interrupt, InMemorySaver": "Pausing an answer until you have decided.",
    "BaseStore": "The memory across conversations: what you asked the "
    "assistant to remember.",
}


def steps_mermaid(steps: Sequence[Step]) -> str:
    """The steps as a Mermaid flowchart; steps that use LangChain are filled."""
    lines = ["flowchart TD"]
    lines += [f'    s{number}["{t(step.label)}"]' for number, step in enumerate(steps)]
    lines += [f"    s{number} --> s{number + 1}" for number in range(len(steps) - 1)]
    lines.append(
        f"    classDef langchain fill:{VISITED_COLOR},stroke:{VISITED_COLOR},color:#ffffff"
    )
    uses_langchain = [
        f"s{number}" for number, step in enumerate(steps) if step.langchain
    ]
    if uses_langchain:
        lines.append(f"    class {','.join(uses_langchain)} langchain")
    return "\n".join(lines)


def steps_table(steps: Sequence[Step], translate_labels: bool = True) -> str:
    """The steps as a Markdown table."""
    header = [t("Step"), t("What happens"), t("LangChain part")]
    rows = [
        [
            f"{number}. {t(step.label) if translate_labels else step.label}",
            t(step.detail),
            f"`{step.langchain}`" if step.langchain else "–",
        ]
        for number, step in enumerate(steps, start=1)
    ]
    return "\n".join(
        "| " + " | ".join(cells) + " |"
        for cells in [header, ["---"] * len(header), *rows]
    )


def steps_code(steps: Sequence[Step], translate_labels: bool = True) -> str:
    """Where each step is in the code, as a Markdown list."""
    return "\n".join(
        f"{number}. {t(step.label) if translate_labels else step.label}: "
        f"`{step.code}`"
        for number, step in enumerate(steps, start=1)
    )


def _render_code(steps: Sequence[Step], translate_labels: bool = True) -> None:
    with st.expander(t("Code"), icon=":material/code:"):
        st.markdown(steps_code(steps, translate_labels))


def _render_steps(steps: Sequence[Step], alt: str) -> None:
    diagram_column, table_column = st.columns([2, 5], gap="large")
    with diagram_column:
        st.mermaid_chart(steps_mermaid(steps), alt=alt)
    with table_column:
        st.markdown(steps_table(steps))
        st.caption(
            t(
                "Blue steps use LangChain and send only masked text to the AI "
                "model. The other steps are plain Python on this device."
            )
        )
        _render_code(steps)


def _render_answer_graph() -> None:
    diagram_column, table_column = st.columns([2, 5], gap="large")
    with diagram_column:
        st.mermaid_chart(
            graph_mermaid(), alt=t("Graph of the steps behind an answer")
        )
    with table_column:
        nodes = [
            GRAPH_STEPS[node] for node in CHAT_GRAPH.get_graph().nodes if node in GRAPH_STEPS
        ]
        st.markdown(steps_table(nodes, translate_labels=False))
        st.caption(
            t(
                "This diagram is drawn from the LangGraph graph that runs. "
                "Dotted arrows are choices the graph makes while it runs. The "
                "path of your last answer is shown at the top right of the "
                "Documents page."
            )
        )
        _render_code(nodes, translate_labels=False)


def render_workflow_page() -> None:
    st.set_page_config(layout="wide")
    st.title(t("Workflow"), anchor=False)
    st.caption(
        t(
            "How HausKompass works through a document, a question, and a form, "
            "and where it uses LangChain and LangGraph."
        )
    )
    document_tab, answer_tab, form_tab = st.tabs(
        [
            ":material/upload_file: " + t("Upload a document"),
            ":material/chat: " + t("Ask a question"),
            ":material/edit_document: " + t("Fill in a form"),
        ]
    )
    with document_tab:
        _render_steps(DOCUMENT_STEPS, t("Steps after a document is uploaded"))
    with answer_tab:
        _render_answer_graph()
    with form_tab:
        _render_steps(FORM_STEPS, t("Steps after a form is uploaded"))

    st.subheader(t("LangChain building blocks"), anchor=False)
    st.markdown(
        "\n".join(
            [
                f"| {t('Building block')} | {t('Used for')} |",
                "| --- | --- |",
                *(
                    f"| `{name}` | {t(use)} |"
                    for name, use in BUILDING_BLOCKS.items()
                ),
            ]
        )
    )
