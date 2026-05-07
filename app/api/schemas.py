from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    chunk_count: int
    status: str = "indexed"


class QueryRequest(BaseModel):
    question: str
    top_k: int = Field(default=5, ge=1, le=20)


class Source(BaseModel):
    filename: str
    page: int | None = None
    chunk_text: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]
    model: str
    chunks_used: int


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    chunk_count: int
    uploaded_at: str


class HealthResponse(BaseModel):
    status: str = "healthy"
    total_documents: int = 0
    total_chunks: int = 0


class DeleteResponse(BaseModel):
    doc_id: str
    status: str = "deleted"
