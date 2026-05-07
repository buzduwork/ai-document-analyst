import os
import tempfile

import pytest

from app.core.document_loader import load_document, count_tokens, CHUNK_SIZE_TOKENS, CHUNK_OVERLAP_TOKENS


@pytest.fixture
def sample_markdown(tmp_path):
    """Create a sample markdown file."""
    content = """# Main Title

Some introductory text about the document.

## Section One

This is the first section with enough text to test chunking behavior.
It contains multiple sentences and paragraphs to ensure proper splitting.
The document loader should handle markdown headers correctly.

Lorem ipsum dolor sit amet, consectetur adipiscing elit. Sed do eiusmod
tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim
veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea
commodo consequat.

## Section Two

This is the second section. It covers different topics and should be
split separately from section one. The chunking strategy should respect
section boundaries when possible.

Duis aute irure dolor in reprehenderit in voluptate velit esse cillum
dolore eu fugiat nulla pariatur. Excepteur sint occaecat cupidatat non
proident, sunt in culpa qui officia deserunt mollit anim id est laborum.
"""
    file_path = tmp_path / "test.md"
    file_path.write_text(content, encoding="utf-8")
    return str(file_path)


@pytest.fixture
def sample_txt(tmp_path):
    """Create a sample text file."""
    content = """This is the first paragraph of the test document. It contains
several sentences to provide enough content for testing the chunking
mechanism of the document loader.

This is the second paragraph. It should be combined with the first
paragraph and then chunked according to the token limits defined in
the configuration.

This is the third paragraph with additional content to ensure we have
enough text to test overlap between consecutive chunks properly."""
    file_path = tmp_path / "test.txt"
    file_path.write_text(content, encoding="utf-8")
    return str(file_path)


@pytest.fixture
def long_txt(tmp_path):
    """Create a text file long enough to produce multiple chunks."""
    # Generate ~2000 tokens of text (each word is roughly 1 token)
    paragraph = "The quick brown fox jumps over the lazy dog. " * 50
    content = "\n\n".join([paragraph] * 10)
    file_path = tmp_path / "long.txt"
    file_path.write_text(content, encoding="utf-8")
    return str(file_path)


def test_load_markdown(sample_markdown):
    """Loading a markdown file produces chunks with correct source metadata."""
    chunks = load_document(sample_markdown)

    assert len(chunks) > 0
    assert all("text" in c for c in chunks)
    assert all("metadata" in c for c in chunks)
    assert chunks[0]["metadata"]["source"] == "test.md"
    assert chunks[0]["metadata"]["page"] is None  # MD files have no page numbers


def test_load_txt(sample_txt):
    """Loading a plain text file produces chunks with metadata."""
    chunks = load_document(sample_txt)

    assert len(chunks) > 0
    assert chunks[0]["metadata"]["source"] == "test.txt"
    assert chunks[0]["metadata"]["chunk"] == 0
    # Text content should be present
    assert len(chunks[0]["text"]) > 0


def test_chunk_size(long_txt):
    """All chunks should be within the target token size (with tolerance)."""
    chunks = load_document(long_txt)

    assert len(chunks) > 1, "Long text should produce multiple chunks"
    for chunk in chunks[:-1]:  # Last chunk can be shorter
        token_count = count_tokens(chunk["text"])
        # Allow some tolerance due to token boundary alignment
        assert token_count <= CHUNK_SIZE_TOKENS + 10, (
            f"Chunk has {token_count} tokens, exceeding limit of {CHUNK_SIZE_TOKENS}"
        )


def test_chunk_overlap(long_txt):
    """Consecutive chunks should have overlapping text."""
    chunks = load_document(long_txt)

    if len(chunks) < 2:
        pytest.skip("Need at least 2 chunks to test overlap")

    # Check that the end of chunk N overlaps with the start of chunk N+1
    chunk_0_text = chunks[0]["text"]
    chunk_1_text = chunks[1]["text"]

    # The overlap region: last ~200 chars of chunk 0 should appear at start of chunk 1
    overlap_region = chunk_0_text[-100:]  # Take last 100 chars as sample
    assert overlap_region in chunk_1_text, "Consecutive chunks should have overlapping content"


def test_metadata(sample_markdown):
    """Each chunk should carry proper metadata fields."""
    chunks = load_document(sample_markdown)

    for i, chunk in enumerate(chunks):
        meta = chunk["metadata"]
        assert "source" in meta, "Metadata must include source filename"
        assert "page" in meta, "Metadata must include page number"
        assert "chunk" in meta, "Metadata must include chunk index"
        assert isinstance(meta["source"], str)
