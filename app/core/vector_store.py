import chromadb

from app.config import settings


class VectorStore:
    """ChromaDB-backed vector store for document chunks."""

    def __init__(self, persist_dir: str | None = None):
        path = persist_dir or settings.chroma_persist_dir
        self.client = chromadb.PersistentClient(path=path)
        self.collection = self.client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(
        self,
        doc_id: str,
        chunks: list[dict],
        embeddings: list[list[float]],
    ) -> None:
        """Store document chunks with their embeddings.

        Args:
            doc_id: Unique document identifier.
            chunks: List of dicts with 'text' and 'metadata' keys.
            embeddings: Corresponding embedding vectors.
        """
        ids = [f"{doc_id}_{i}" for i in range(len(chunks))]
        documents = [c["text"] for c in chunks]
        metadatas = []
        for c in chunks:
            meta = dict(c["metadata"])
            meta["doc_id"] = doc_id
            # ChromaDB requires string/int/float values in metadata
            if meta.get("page") is None:
                meta["page"] = -1
            metadatas.append(meta)

        self.collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[dict]:
        """Search for the most similar chunks.

        Returns:
            List of dicts with keys: text, metadata, distance.
        """
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )

        items = []
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                meta = results["metadatas"][0][i] if results["metadatas"] else {}
                distance = results["distances"][0][i] if results["distances"] else 0.0
                items.append({
                    "text": doc,
                    "metadata": meta,
                    "distance": distance,
                })

        return items

    def delete_document(self, doc_id: str) -> None:
        """Remove all chunks belonging to a document."""
        results = self.collection.get(where={"doc_id": doc_id})
        if results["ids"]:
            self.collection.delete(ids=results["ids"])

    def get_stats(self) -> dict:
        """Return collection statistics."""
        count = self.collection.count()
        # Get unique doc_ids
        all_meta = self.collection.get()
        doc_ids = set()
        if all_meta["metadatas"]:
            for meta in all_meta["metadatas"]:
                if "doc_id" in meta:
                    doc_ids.add(meta["doc_id"])

        return {
            "total_chunks": count,
            "total_documents": len(doc_ids),
        }
