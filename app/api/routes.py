import os
import uuid
import tempfile
import shutil

from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from sqlalchemy.orm import Session
from loguru import logger

from app.api.schemas import (
    UploadResponse,
    QueryRequest,
    QueryResponse,
    DocumentInfo,
    HealthResponse,
    DeleteResponse,
    Source,
)
from app.core.document_loader import load_document
from app.core.embeddings import EmbeddingService
from app.core.vector_store import VectorStore
from app.core.qa_chain import QAChain
from app.models.document import Document, get_db

router = APIRouter(prefix="/api")

# Shared instances (initialized lazily)
_embedding_service: EmbeddingService | None = None
_vector_store: VectorStore | None = None
_qa_chain: QAChain | None = None


def get_embedding_service() -> EmbeddingService:
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service


def get_vector_store() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store


def get_qa_chain() -> QAChain:
    global _qa_chain
    if _qa_chain is None:
        _qa_chain = QAChain()
    return _qa_chain


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint with vector store statistics."""
    try:
        vs = get_vector_store()
        stats = vs.get_stats()
        return HealthResponse(
            status="healthy",
            total_documents=stats["total_documents"],
            total_chunks=stats["total_chunks"],
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return HealthResponse(status="healthy", total_documents=0, total_chunks=0)


@router.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """Upload and index a document (PDF, Markdown, or TXT)."""
    allowed_extensions = {".pdf", ".md", ".txt"}
    ext = os.path.splitext(file.filename or "")[1].lower()

    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Allowed: {', '.join(allowed_extensions)}",
        )

    # Save uploaded file to temp location
    tmp_dir = tempfile.mkdtemp()
    tmp_path = os.path.join(tmp_dir, file.filename)

    try:
        with open(tmp_path, "wb") as f:
            content = await file.read()
            f.write(content)

        # Parse document into chunks
        chunks = load_document(tmp_path)
        if not chunks:
            raise HTTPException(status_code=400, detail="No content could be extracted from the file.")

        # Generate embeddings
        embedding_service = get_embedding_service()
        texts = [c["text"] for c in chunks]
        embeddings = embedding_service.embed_texts(texts)

        # Store in vector DB
        doc_id = str(uuid.uuid4())
        vs = get_vector_store()
        vs.add_documents(doc_id, chunks, embeddings)

        # Save metadata to SQLite
        doc = Document(id=doc_id, filename=file.filename, chunk_count=len(chunks))
        db.add(doc)
        db.commit()

        logger.info(f"Indexed document: {file.filename} ({len(chunks)} chunks)")

        return UploadResponse(
            doc_id=doc_id,
            filename=file.filename,
            chunk_count=len(chunks),
            status="indexed",
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to process document: {str(e)}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@router.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Ask a question about the indexed documents."""
    try:
        # Embed the question
        embedding_service = get_embedding_service()
        query_embedding = embedding_service.embed_query(request.question)

        # Search for relevant chunks
        vs = get_vector_store()
        results = vs.search(query_embedding, top_k=request.top_k)

        if not results:
            return QueryResponse(
                answer="No documents have been indexed yet. Please upload a document first.",
                sources=[],
                model="none",
                chunks_used=0,
            )

        # Get LLM answer
        qa = get_qa_chain()
        response = qa.answer(request.question, results)

        sources = [
            Source(
                filename=s["filename"],
                page=s["page"],
                chunk_text=s["chunk_text"],
            )
            for s in response["sources"]
        ]

        return QueryResponse(
            answer=response["answer"],
            sources=sources,
            model=response["model"],
            chunks_used=response["chunks_used"],
        )

    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@router.get("/documents", response_model=list[DocumentInfo])
async def list_documents(db: Session = Depends(get_db)):
    """List all indexed documents."""
    docs = db.query(Document).all()
    return [
        DocumentInfo(
            doc_id=doc.id,
            filename=doc.filename,
            chunk_count=doc.chunk_count,
            uploaded_at=doc.uploaded_at.isoformat() if doc.uploaded_at else "",
        )
        for doc in docs
    ]


@router.delete("/documents/{doc_id}", response_model=DeleteResponse)
async def delete_document(doc_id: str, db: Session = Depends(get_db)):
    """Delete a document and its chunks from the vector store."""
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    # Remove from vector store
    vs = get_vector_store()
    vs.delete_document(doc_id)

    # Remove from SQLite
    db.delete(doc)
    db.commit()

    logger.info(f"Deleted document: {doc.filename} ({doc_id})")

    return DeleteResponse(doc_id=doc_id, status="deleted")
