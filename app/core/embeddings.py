from openai import OpenAI

from app.config import settings


class EmbeddingService:
    """Generate embeddings using OpenAI's embedding models."""

    def __init__(self, model: str | None = None, api_key: str | None = None):
        self.model = model or settings.embedding_model
        self.client = OpenAI(api_key=api_key or settings.openai_api_key)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Batch embed a list of texts.

        Returns:
            List of embedding vectors, one per input text.
        """
        if not texts:
            return []

        response = self.client.embeddings.create(input=texts, model=self.model)
        return [item.embedding for item in response.data]

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query.

        Returns:
            Embedding vector for the query.
        """
        response = self.client.embeddings.create(input=[query], model=self.model)
        return response.data[0].embedding
