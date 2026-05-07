import tempfile

import pytest

from app.core.vector_store import VectorStore


@pytest.fixture
def vector_store(tmp_path):
    """Create a VectorStore with a temporary directory."""
    return VectorStore(persist_dir=str(tmp_path / "chroma"))


@pytest.fixture
def sample_chunks():
    """Sample document chunks for testing."""
    return [
        {
            "text": "Revenue increased by 14% year over year to $847 million.",
            "metadata": {"source": "report.md", "page": None, "chunk": 0},
        },
        {
            "text": "The company's EBITDA margin reached 25.4% in Q3 2025.",
            "metadata": {"source": "report.md", "page": None, "chunk": 1},
        },
        {
            "text": "Cloud Services grew by 17.6% to $136.7 million.",
            "metadata": {"source": "report.md", "page": None, "chunk": 2},
        },
    ]


@pytest.fixture
def sample_embeddings():
    """Simple mock embeddings (384-dimensional vectors)."""
    import random

    random.seed(42)
    return [[random.random() for _ in range(384)] for _ in range(3)]


def test_add_and_search(vector_store, sample_chunks, sample_embeddings):
    """Adding documents and searching returns relevant results."""
    vector_store.add_documents("doc_1", sample_chunks, sample_embeddings)

    # Search with the first embedding (should find a match)
    results = vector_store.search(sample_embeddings[0], top_k=2)

    assert len(results) > 0
    assert "text" in results[0]
    assert "metadata" in results[0]
    assert results[0]["metadata"]["doc_id"] == "doc_1"


def test_delete_document(vector_store, sample_chunks, sample_embeddings):
    """Deleting a document removes all its chunks."""
    vector_store.add_documents("doc_1", sample_chunks, sample_embeddings)

    stats_before = vector_store.get_stats()
    assert stats_before["total_chunks"] == 3

    vector_store.delete_document("doc_1")

    stats_after = vector_store.get_stats()
    assert stats_after["total_chunks"] == 0


def test_search_empty(vector_store):
    """Searching an empty collection returns an empty list."""
    dummy_embedding = [0.0] * 384
    results = vector_store.search(dummy_embedding, top_k=5)
    assert results == []


def test_stats(vector_store, sample_chunks, sample_embeddings):
    """Stats return correct document and chunk counts."""
    stats = vector_store.get_stats()
    assert stats["total_chunks"] == 0
    assert stats["total_documents"] == 0

    vector_store.add_documents("doc_1", sample_chunks, sample_embeddings)

    stats = vector_store.get_stats()
    assert stats["total_chunks"] == 3
    assert stats["total_documents"] == 1
