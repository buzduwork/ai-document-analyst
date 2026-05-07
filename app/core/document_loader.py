import os
import re
from pathlib import Path

import tiktoken

CHUNK_SIZE_TOKENS = 500
CHUNK_OVERLAP_TOKENS = 50
CHARS_PER_TOKEN = 4  # approximate

_encoder = None


def _get_encoder():
    global _encoder
    if _encoder is None:
        _encoder = tiktoken.get_encoding("cl100k_base")
    return _encoder


def count_tokens(text: str) -> int:
    """Count tokens in text using tiktoken."""
    return len(_get_encoder().encode(text))


def _chunk_text(text: str, source: str, page: int | None = None) -> list[dict]:
    """Split text into chunks of ~CHUNK_SIZE_TOKENS with overlap."""
    encoder = _get_encoder()
    tokens = encoder.encode(text)

    if len(tokens) == 0:
        return []

    chunks = []
    start = 0
    chunk_index = 0

    while start < len(tokens):
        end = min(start + CHUNK_SIZE_TOKENS, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = encoder.decode(chunk_tokens)

        chunks.append({
            "text": chunk_text,
            "metadata": {
                "source": source,
                "page": page,
                "chunk": chunk_index,
            },
        })

        chunk_index += 1
        if end >= len(tokens):
            break
        start = end - CHUNK_OVERLAP_TOKENS

    return chunks


def _load_pdf(file_path: str) -> list[dict]:
    """Load PDF using pdfplumber, chunk by page."""
    import pdfplumber

    filename = os.path.basename(file_path)
    all_chunks = []

    with pdfplumber.open(file_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                page_chunks = _chunk_text(text, source=filename, page=page_num)
                all_chunks.extend(page_chunks)

    return all_chunks


def _load_markdown(file_path: str) -> list[dict]:
    """Load Markdown, split by ## headers first, then chunk."""
    filename = os.path.basename(file_path)
    text = Path(file_path).read_text(encoding="utf-8")

    # Split by ## headers
    sections = re.split(r"(?=^## )", text, flags=re.MULTILINE)

    all_chunks = []
    for section in sections:
        section = section.strip()
        if not section:
            continue
        section_chunks = _chunk_text(section, source=filename, page=None)
        all_chunks.extend(section_chunks)

    return all_chunks


def _load_txt(file_path: str) -> list[dict]:
    """Load plain text, split by paragraphs, then chunk."""
    filename = os.path.basename(file_path)
    text = Path(file_path).read_text(encoding="utf-8")

    # Split by double newlines (paragraphs)
    paragraphs = re.split(r"\n\s*\n", text)
    combined = "\n\n".join(p.strip() for p in paragraphs if p.strip())

    return _chunk_text(combined, source=filename, page=None)


def load_document(file_path: str) -> list[dict]:
    """Parse a document into chunks with metadata.

    Supports PDF (.pdf), Markdown (.md), and plain text (.txt) files.

    Returns:
        List of dicts with keys: text, metadata
        metadata contains: source (filename), page (int or None), chunk (index)
    """
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        return _load_pdf(file_path)
    elif ext == ".md":
        return _load_markdown(file_path)
    elif ext == ".txt":
        return _load_txt(file_path)
    else:
        raise ValueError(f"Unsupported file format: {ext}. Supported: .pdf, .md, .txt")
