from unittest.mock import patch, MagicMock

import pytest

from app.core.qa_chain import QAChain, SYSTEM_PROMPT


@pytest.fixture
def qa_chain():
    """Create a QAChain instance with OpenAI provider."""
    return QAChain(llm_provider="openai")


@pytest.fixture
def sample_context():
    """Sample context chunks for testing."""
    return [
        {
            "text": "Revenue reached $847.3 million in Q3 2025.",
            "metadata": {"source": "report.md", "page": None, "chunk": 0, "doc_id": "doc_1"},
        },
        {
            "text": "EBITDA margin was 25.4%, up from 24.1% in Q3 2024.",
            "metadata": {"source": "report.md", "page": None, "chunk": 1, "doc_id": "doc_1"},
        },
    ]


def test_prompt_construction(qa_chain, sample_context):
    """Context chunks are properly included in the system prompt."""
    context_str = qa_chain._build_context(sample_context)
    prompt = qa_chain._build_prompt("What was the revenue?", context_str)

    assert "[Source: report.md]" in prompt
    assert "Revenue reached $847.3 million" in prompt
    assert "EBITDA margin was 25.4%" in prompt
    assert "ONLY on the provided context" in prompt


def test_answer_with_citations(qa_chain, sample_context):
    """Answer includes source citations from context chunks."""
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = (
        "Revenue was $847.3 million in Q3 2025 [Source: report.md]. "
        "EBITDA margin improved to 25.4% [Source: report.md]."
    )

    with patch("openai.OpenAI") as mock_openai:
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        mock_client.chat.completions.create.return_value = mock_response

        result = qa_chain.answer("What was the revenue?", sample_context)

    assert "answer" in result
    assert "sources" in result
    assert result["chunks_used"] == 2
    assert len(result["sources"]) == 2
    assert result["sources"][0]["filename"] == "report.md"
    assert "$847.3 million" in result["answer"]


def test_no_context_answer(qa_chain):
    """With empty context, the LLM should indicate insufficient information."""
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = (
        "I don't have enough information to answer this question."
    )

    with patch("openai.OpenAI") as mock_openai:
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        mock_client.chat.completions.create.return_value = mock_response

        result = qa_chain.answer("What is the meaning of life?", [])

    assert "don't have enough information" in result["answer"]
    assert result["chunks_used"] == 0
    assert result["sources"] == []
