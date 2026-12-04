"""Chat conversations, kept in the local database for history and export.

Messages are stored as shown on screen, with personal data restored. Only
the question that was embedded (RetrievalTrace.masked_query) stays masked,
because it records what left the device.
"""

import csv
import html
import io
import json
import re
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import pymupdf

from document_assistant.chat_records import ToolCallRecord
from document_assistant.chat_tools import TOOL_LABELS
from document_assistant.document_store import (
    DATABASE_PATH,
    _connect,
    initialize_database,
)
from document_assistant.model_choice import model_label
from document_assistant.rag_trace import RetrievalTrace, RetrievedPassage

TITLE_CHARACTERS = 80
# Long tool results and sources are shortened in the PDF, which is for reading.
PDF_DETAIL_CHARACTERS = 1200
CONVERSATION_KINDS = {
    "document": "Uploaded document",
    "library": "Saved documents",
}


@dataclass(frozen=True)
class Conversation:
    conversation_id: str
    kind: str
    title: str
    # What the conversation was about, e.g. the uploaded file's name.
    context: str
    created_at: str
    updated_at: str
    # Chat messages as used by chat_ui, with personal data restored.
    messages: list[dict]


def conversation_title(messages: list[dict]) -> str:
    question = next(
        (message["content"] for message in messages if message["role"] == "user"),
        "Conversation",
    )
    question = " ".join(question.split())
    if len(question) <= TITLE_CHARACTERS:
        return question
    return question[: TITLE_CHARACTERS - 1].rstrip() + "…"


def _message_record(message: dict) -> dict:
    record = dict(message)
    if "tool_calls" in message:
        record["tool_calls"] = [asdict(call) for call in message["tool_calls"]]
    if (retrieval := message.get("retrieval")) is not None:
        record["retrieval"] = asdict(retrieval)
    return record


def _message_from_record(record: dict) -> dict:
    message = dict(record)
    if "tool_calls" in record:
        message["tool_calls"] = [ToolCallRecord(**call) for call in record["tool_calls"]]
    if (retrieval := record.get("retrieval")) is not None:
        message["retrieval"] = RetrievalTrace(
            **(
                retrieval
                | {
                    "passages": [
                        RetrievedPassage(**passage)
                        for passage in retrieval["passages"]
                    ]
                }
            )
        )
    return message


def save_conversation(
    conversation_id: str,
    kind: str,
    context: str,
    messages: list[dict],
    database_path: Path = DATABASE_PATH,
) -> None:
    """Create or update a conversation with its current messages."""
    initialize_database(database_path)
    now = datetime.now(UTC).isoformat()
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO conversations (
                conversation_id, kind, title, context, created_at, updated_at,
                messages_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (conversation_id) DO UPDATE SET
                title = excluded.title,
                updated_at = excluded.updated_at,
                messages_json = excluded.messages_json
            """,
            (
                conversation_id,
                kind,
                conversation_title(messages),
                context,
                now,
                now,
                json.dumps(
                    [_message_record(message) for message in messages],
                    ensure_ascii=False,
                ),
            ),
        )


def _conversation(row) -> Conversation:
    return Conversation(
        conversation_id=row["conversation_id"],
        kind=row["kind"],
        title=row["title"],
        context=row["context"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        messages=[
            _message_from_record(record) for record in json.loads(row["messages_json"])
        ],
    )


def list_conversations(database_path: Path = DATABASE_PATH) -> list[Conversation]:
    """Return all conversations, most recently updated first."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            "SELECT * FROM conversations ORDER BY updated_at DESC"
        ).fetchall()
    return [_conversation(row) for row in rows]


def get_conversation(
    conversation_id: str, database_path: Path = DATABASE_PATH
) -> Conversation | None:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        row = connection.execute(
            "SELECT * FROM conversations WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()
    return _conversation(row) if row is not None else None


def delete_conversation(
    conversation_id: str, database_path: Path = DATABASE_PATH
) -> bool:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        cursor = connection.execute(
            "DELETE FROM conversations WHERE conversation_id = ?",
            (conversation_id,),
        )
    return cursor.rowcount == 1


def local_time(timestamp: str) -> str:
    return datetime.fromisoformat(timestamp).astimezone().strftime("%d.%m.%Y %H:%M")


def _quote(text: str) -> str:
    return "\n".join(f"> {line}" if line else ">" for line in text.splitlines())


def conversation_markdown(conversation: Conversation) -> str:
    """Export a conversation as Markdown, with sources and tool calls."""
    lines = [
        f"# {conversation.title}",
        "",
        (
            f"{CONVERSATION_KINDS.get(conversation.kind, conversation.kind)}: "
            f"{conversation.context}  "
        ),
        (
            f"Started {local_time(conversation.created_at)}, last message "
            f"{local_time(conversation.updated_at)}"
        ),
    ]
    for message in conversation.messages:
        if message["role"] == "user":
            lines += ["", "## Question", "", message["content"]]
            continue
        lines += ["", "## Answer", "", message["content"]]
        if model := message.get("model"):
            lines += ["", f"*Answered by {model_label(model)}*"]
        if note := _injection_note(message):
            lines += ["", f"> **Security:** {note}"]
        if dates := message.get("unverified_dates"):
            lines += ["", f"> **Check these dates:** {', '.join(dates)}"]
        if message.get("missing_citation"):
            lines += ["", "> **Note:** this answer cites no page, document, or rule."]
        if tool_calls := message.get("tool_calls"):
            lines += ["", "### Tool calls", ""]
            for call in tool_calls:
                lines.append(
                    f"- **{TOOL_LABELS.get(call.name, call.name)}** "
                    f"`{json.dumps(call.args, ensure_ascii=False)}`"
                    + (" (failed)" if call.failed else "")
                )
                lines += ["", "  ```", f"  {call.result}", "  ```"]
        if sources := message.get("sources"):
            lines += ["", "### Sources", ""]
            for number, source in enumerate(sources, start=1):
                lines += [f"{number}.", "", _quote(source), ""]
    return "\n".join(lines).rstrip() + "\n"


def _injection_note(message: dict) -> str:
    notes = []
    if message.get("declined"):
        notes.append("the request was outside what the assistant is for and was declined")
    if message.get("withheld"):
        notes.append("the answer repeated the app's instructions and was withheld")
    if removed := message.get("removed_instructions"):
        notes.append(
            f"{removed} instruction-like passage(s) were removed from the sources"
        )
    return "; ".join(notes)


def conversation_json(conversation: Conversation) -> str:
    return json.dumps(
        asdict(conversation)
        | {"messages": [_message_record(message) for message in conversation.messages]},
        ensure_ascii=False,
        indent=2,
    )


CSV_COLUMNS = [
    "conversation_id",
    "conversation_title",
    "context",
    "turn",
    "role",
    "content",
    "model",
    "tool_calls",
    "source_count",
    "unverified_dates",
    "missing_citation",
    "security_note",
]


def conversation_csv(conversation: Conversation) -> str:
    """Export a conversation as CSV, one row per message, for spreadsheets."""
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    turn = 0
    for message in conversation.messages:
        if message["role"] == "user":
            turn += 1
        writer.writerow(
            {
                "conversation_id": conversation.conversation_id,
                "conversation_title": conversation.title,
                "context": conversation.context,
                "turn": turn,
                "role": message["role"],
                "content": message["content"],
                "model": message.get("model", ""),
                "tool_calls": "; ".join(
                    TOOL_LABELS.get(call.name, call.name)
                    + (" (failed)" if call.failed else "")
                    for call in message.get("tool_calls", [])
                ),
                "source_count": len(message.get("sources", [])),
                "unverified_dates": ", ".join(message.get("unverified_dates") or []),
                "missing_citation": (
                    "yes" if message.get("missing_citation") else ""
                ),
                "security_note": _injection_note(message),
            }
        )
    # The byte order mark lets Excel detect UTF-8, so umlauts display correctly.
    return "\ufeff" + output.getvalue()


_PDF_CSS = """
body { font-family: sans-serif; font-size: 10pt; line-height: 1.35; }
h1 { font-size: 16pt; margin-bottom: 4pt; }
h2 { font-size: 12pt; margin-top: 14pt; margin-bottom: 4pt; }
h3 { font-size: 10pt; margin-top: 8pt; margin-bottom: 2pt; color: #555555; }
p { margin-top: 0; margin-bottom: 5pt; }
.meta { color: #555555; font-size: 9pt; }
.note { color: #8a5300; }
.detail { font-family: monospace; font-size: 8pt; color: #333333; }
"""


def _pdf_text(text: str) -> str:
    """Escape text for the PDF and keep its paragraphs and bold markers."""
    paragraphs = []
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        escaped = html.escape(paragraph)
        escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
        paragraphs.append("<p>" + escaped.replace("\n", "<br/>") + "</p>")
    return "".join(paragraphs)


def _pdf_detail(text: str) -> str:
    if len(text) > PDF_DETAIL_CHARACTERS:
        text = text[:PDF_DETAIL_CHARACTERS].rstrip() + " …"
    return '<p class="detail">' + html.escape(text).replace("\n", "<br/>") + "</p>"


def _conversation_html(conversation: Conversation) -> str:
    parts = [
        f"<h1>{html.escape(conversation.title)}</h1>",
        '<p class="meta">'
        + html.escape(
            f"{CONVERSATION_KINDS.get(conversation.kind, conversation.kind)}: "
            f"{conversation.context} · started {local_time(conversation.created_at)}"
            f" · last message {local_time(conversation.updated_at)}"
        )
        + "</p>",
    ]
    for message in conversation.messages:
        if message["role"] == "user":
            parts += ["<h2>Question</h2>", _pdf_text(message["content"])]
            continue
        parts += ["<h2>Answer</h2>", _pdf_text(message["content"])]
        if model := message.get("model"):
            parts.append(
                f'<p class="meta">Answered by {html.escape(model_label(model))}</p>'
            )
        notes = []
        if note := _injection_note(message):
            notes.append(f"Security: {note}.")
        if dates := message.get("unverified_dates"):
            notes.append(f"Check these dates: {', '.join(dates)}.")
        if message.get("missing_citation"):
            notes.append("This answer cites no page, document, or rule.")
        parts += [f'<p class="note">{html.escape(note)}</p>' for note in notes]
        if tool_calls := message.get("tool_calls"):
            parts.append("<h3>Tool calls</h3>")
            for call in tool_calls:
                parts.append(
                    f"<p><b>{html.escape(TOOL_LABELS.get(call.name, call.name))}</b>"
                    + (" (failed)" if call.failed else "")
                    + "</p>"
                )
                parts.append(
                    _pdf_detail(
                        json.dumps(call.args, ensure_ascii=False) + "\n→ " + call.result
                    )
                )
        if sources := message.get("sources"):
            parts.append("<h3>Sources</h3>")
            parts += [_pdf_detail(source) for source in sources]
    return "".join(parts)


def conversation_pdf(conversation: Conversation) -> bytes:
    """Export a conversation as an A4 PDF, with sources and tool calls."""
    story = pymupdf.Story(html=_conversation_html(conversation), user_css=_PDF_CSS)
    output = io.BytesIO()
    writer = pymupdf.DocumentWriter(output)
    page = pymupdf.paper_rect("a4")
    content = page + (50, 50, -50, -50)
    more = True
    while more:
        device = writer.begin_page(page)
        more, _ = story.place(content)
        story.draw(device)
        writer.end_page()
    writer.close()
    return output.getvalue()


@dataclass(frozen=True)
class ExportFormat:
    label: str
    extension: str
    mime: str
    export: Callable[[Conversation], str | bytes]


EXPORT_FORMATS = [
    ExportFormat("PDF", "pdf", "application/pdf", conversation_pdf),
    ExportFormat("Markdown", "md", "text/markdown", conversation_markdown),
    ExportFormat("CSV", "csv", "text/csv", conversation_csv),
    ExportFormat("JSON", "json", "application/json", conversation_json),
]


def export_file_name(conversation: Conversation, export_format: ExportFormat) -> str:
    return f"conversation-{conversation.created_at[:10]}.{export_format.extension}"
