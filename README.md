# AI Document Analyst

Upload PDFs, Markdown, or text files. Ask questions in natural language. Get answers with source citations.

## Features

- **Multi-format document ingestion** -- PDF, Markdown, and TXT with intelligent chunking
- **Semantic search** -- ChromaDB vector store with cosine similarity
- **Cited answers** -- every claim references the source document and page
- **Multiple LLM support** -- OpenAI (GPT-4o-mini) and Anthropic (Claude) as backends
- **FastAPI REST backend** -- clean API with upload, query, list, and delete endpoints
- **Streamlit web UI** -- chat-style Q&A with document management sidebar
- **Docker Compose deployment** -- one-command setup for API + UI
- **16 pytest tests** -- document loader, vector store, QA chain, and API endpoints

## Architecture

```
                        +------------------+
                        |   Streamlit UI   |
                        |   (port 8501)    |
                        +--------+---------+
                                 |  httpx
                                 v
+----------+    +----------------+----------------+
|  Upload  |--->|         FastAPI Backend          |
|  PDF/MD/ |    |          (port 8000)             |
|   TXT    |    +--+----------+----------+--------+
+----------+       |          |          |
                   v          v          v
            +-----------+ +--------+ +--------+
            | Document  | | Vector | |   QA   |
            |  Loader   | | Store  | | Chain  |
            | (chunk +  | |(Chroma)| |(OpenAI/|
            | tiktoken) | |        | |Claude) |
            +-----------+ +--------+ +--------+
                   |          |          |
                   v          v          v
            +-----------+ +--------+ +--------+
            |  SQLite   | | Chroma | |  LLM   |
            | metadata  | |  files | |  API   |
            +-----------+ +--------+ +--------+
```

**Upload flow:** File -> parse & chunk (tiktoken) -> embed (OpenAI) -> store in ChromaDB + SQLite metadata

**Query flow:** Question -> embed -> similarity search in ChromaDB -> build prompt with context -> LLM generates cited answer

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/buzduwork/ai-document-analyst.git
cd ai-document-analyst
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your API key:
#   OPENAI_API_KEY=sk-...
```

### 3. Run with Docker Compose

```bash
docker compose up --build
```

- **API:** http://localhost:8000
- **UI:** http://localhost:8501
- **API docs:** http://localhost:8000/docs

### Alternative: Run locally

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Start the API
uvicorn app.main:app --reload --port 8000

# In a second terminal, start the UI
streamlit run ui/streamlit_app.py --server.port 8501
```

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Health check with vector store statistics |
| `POST` | `/api/upload` | Upload and index a document (multipart form) |
| `POST` | `/api/query` | Ask a question about indexed documents |
| `GET` | `/api/documents` | List all indexed documents |
| `DELETE` | `/api/documents/{id}` | Delete a document and its chunks |

### Upload a document

```bash
curl -X POST http://localhost:8000/api/upload \
  -F "file=@sample_docs/sample_report.md"
```

### Ask a question

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What was the Q3 2025 revenue?", "top_k": 5}'
```

### List documents

```bash
curl http://localhost:8000/api/documents
```

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `openai` | LLM backend: `openai` or `anthropic` |
| `OPENAI_API_KEY` | -- | OpenAI API key (required for default provider) |
| `ANTHROPIC_API_KEY` | -- | Anthropic API key (required if using Claude) |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model |
| `CHAT_MODEL` | `gpt-4o-mini` | Chat completion model |
| `CHROMA_PERSIST_DIR` | `./storage/chroma` | ChromaDB storage path |
| `DATABASE_URL` | `sqlite:///./storage/documents.db` | SQLite database path |
| `HOST` | `0.0.0.0` | Server bind address |
| `PORT` | `8000` | Server port |
| `LOG_LEVEL` | `INFO` | Logging level |

## Running Tests

```bash
pip install -r requirements.txt
pytest tests/ -v
```

All 16 tests use mocks for external API calls (OpenAI, Anthropic) and require no API keys.

## Tech Stack

- **Python 3.11+**
- **FastAPI** + Uvicorn
- **ChromaDB** -- file-based vector store
- **OpenAI API** -- embeddings and chat completions
- **Anthropic API** -- alternative LLM backend
- **Streamlit** -- web interface
- **SQLAlchemy + SQLite** -- document metadata
- **pdfplumber** -- PDF text extraction
- **tiktoken** -- token counting for chunking
- **Docker Compose** -- containerized deployment

## License

MIT License. See [LICENSE](LICENSE) for details.
