import re

_PAGE_MARKER = re.compile(r"^\[Page (\d+)\]\n", re.MULTILINE)
_BREAK_POINTS = ("\n\n", "\n", " ")


def _pages(document_text: str) -> list[tuple[str, str]]:
    parts = _PAGE_MARKER.split(document_text)
    if len(parts) == 1:
        return [("", document_text)]
    # re.split with one group yields [before, number, text, number, text, ...].
    return [
        (f"[Page {number}]\n", text)
        for number, text in zip(parts[1::2], parts[2::2], strict=True)
    ]


def split_into_chunks(
    document_text: str, max_characters: int, overlap: int = 0
) -> list[str]:
    """Split text into chunks that each start with their [Page N] label.

    Chunks never span pages, so every chunk can be cited by page. Long pages
    are cut at a paragraph, line, or word break where possible.
    """
    chunks = []
    for page_label, page_text in _pages(document_text):
        page_text = page_text.strip()
        body_limit = max_characters - len(page_label)
        start = 0
        while start < len(page_text):
            end = min(start + body_limit, len(page_text))
            if end < len(page_text):
                for break_point in _BREAK_POINTS:
                    position = page_text.rfind(break_point, start + body_limit // 2, end)
                    if position != -1:
                        end = position
                        break
            if chunk_text := page_text[start:end].strip():
                chunks.append(page_label + chunk_text)
            if end >= len(page_text):
                break
            start = max(end - overlap, start + 1)
    return chunks


def split_into_sections(document_text: str, max_characters: int) -> list[str]:
    """Group consecutive pages into sections of at most max_characters."""
    sections: list[str] = []
    for chunk in split_into_chunks(document_text, max_characters):
        if sections and len(sections[-1]) + len(chunk) + 2 <= max_characters:
            sections[-1] += "\n\n" + chunk
        else:
            sections.append(chunk)
    return sections
