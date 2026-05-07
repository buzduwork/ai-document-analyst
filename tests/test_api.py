import io
import os
import tempfile
from unittest.mock import patch, MagicMock

import pytest

# Patch settings BEFORE importing app modules so SQLite uses a temp file
_tmp_dir = tempfile.mkdtemp()
_test_db_path = os.path.join(_tmp_dir, "test.db")

os.environ["DATABASE_URL"] = f"sqlite:///{_test_db_path}"
os.environ["CHROMA_PERSIST_DIR"] = os.path.join(_tmp_dir, "chroma")

from fastapi.testclient import TestClient

from app.main import app
from app.api import routes


@pytest.fixture(autouse=True)
def reset_singletons():
    """Reset shared service instances between tests."""
    routes._embedding_service = None
    routes._vector_store = None
    routes._qa_chain = None
    yield
    routes._embedding_service = None
    routes._vector_store = None
    routes._qa_chain = None


@pytest.fixture
def client():
    """Create a test client with mocked vector store."""
    mock_vs = MagicMock()
    mock_vs.get_stats.return_value = {"total_documents": 2, "total_chunks": 15}
    mock_vs.search.return_value = [
        {
            "text": "Revenue reached $847.3 million.",
            "metadata": {"source": "report.md", "page": None, "chunk": 0, "doc_id": "doc_1"},
            "distance": 0.1,
        }
    ]
    routes._vector_store = mock_vs
    return TestClient(app)


def test_health(client):
    """GET /api/health returns 200 with stats."""
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "total_documents" in data
    assert "total_chunks" in data


def test_upload(client):
    """POST /api/upload accepts a file and returns doc info."""
    mock_embedding_service = MagicMock()
    mock_embedding_service.embed_texts.return_value = [[0.1] * 384]
    routes._embedding_service = mock_embedding_service

    file_content = b"# Test Document\n\nThis is test content for the upload endpoint."
    files = {"file": ("test.md", io.BytesIO(file_content), "text/markdown")}

    response = client.post("/api/upload", files=files)
    assert response.status_code == 200

    data = response.json()
    assert "doc_id" in data
    assert data["filename"] == "test.md"
    assert data["status"] == "indexed"
    assert data["chunk_count"] > 0


def test_query(client):
    """POST /api/query returns an answer with sources."""
    mock_embedding_service = MagicMock()
    mock_embedding_service.embed_query.return_value = [0.1] * 384
    routes._embedding_service = mock_embedding_service

    mock_qa = MagicMock()
    mock_qa.answer.return_value = {
        "answer": "Revenue was $847.3 million [Source: report.md].",
        "sources": [
            {"filename": "report.md", "page": None, "chunk_text": "Revenue reached $847.3 million."}
        ],
        "model": "gpt-4o-mini",
        "chunks_used": 1,
    }
    routes._qa_chain = mock_qa

    response = client.post("/api/query", json={"question": "What was the revenue?"})
    assert response.status_code == 200

    data = response.json()
    assert "answer" in data
    assert "sources" in data
    assert data["chunks_used"] >= 1
    assert data["model"] == "gpt-4o-mini"


def test_list_documents(client):
    """GET /api/documents returns a list of indexed documents."""
    response = client.get("/api/documents")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
