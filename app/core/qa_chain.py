from app.config import settings

SYSTEM_PROMPT = """You are a document analyst. Answer the user's question based ONLY on the provided context. If the answer is not in the context, say "I don't have enough information to answer this question."

For each claim, cite the source using [Source: filename, page X].

Context:
---
{context}
---"""


class QAChain:
    """Question-answering chain supporting OpenAI and Anthropic LLMs."""

    def __init__(self, llm_provider: str | None = None):
        self.provider = llm_provider or settings.llm_provider

    def _build_context(self, chunks: list[dict]) -> str:
        """Format context chunks with source labels."""
        parts = []
        for chunk in chunks:
            meta = chunk.get("metadata", {})
            source = meta.get("source", "unknown")
            page = meta.get("page")
            if page and page != -1:
                label = f"[Source: {source}, page {page}]"
            else:
                label = f"[Source: {source}]"
            parts.append(f"{label}\n{chunk['text']}")
        return "\n\n".join(parts)

    def _build_prompt(self, question: str, context: str) -> str:
        """Build the system prompt with context."""
        return SYSTEM_PROMPT.format(context=context)

    def _call_openai(self, question: str, system_prompt: str) -> str:
        """Call OpenAI chat completion API."""
        from openai import OpenAI

        client = OpenAI(api_key=settings.openai_api_key)
        response = client.chat.completions.create(
            model=settings.chat_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
            temperature=0.1,
            max_tokens=1024,
        )
        return response.choices[0].message.content

    def _call_anthropic(self, question: str, system_prompt: str) -> str:
        """Call Anthropic Claude API."""
        import anthropic

        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        response = client.messages.create(
            model=settings.chat_model,
            max_tokens=1024,
            system=system_prompt,
            messages=[{"role": "user", "content": question}],
        )
        return response.content[0].text

    def answer(self, question: str, context_chunks: list[dict]) -> dict:
        """Build prompt with context, call LLM, return answer with citations.

        Args:
            question: User's question.
            context_chunks: Retrieved document chunks with metadata.

        Returns:
            Dict with keys: answer, sources, model, chunks_used.
        """
        context = self._build_context(context_chunks)
        system_prompt = self._build_prompt(question, context)

        if self.provider == "anthropic":
            answer_text = self._call_anthropic(question, system_prompt)
            model = settings.chat_model
        else:
            answer_text = self._call_openai(question, system_prompt)
            model = settings.chat_model

        sources = []
        for chunk in context_chunks:
            meta = chunk.get("metadata", {})
            page = meta.get("page")
            if page == -1:
                page = None
            sources.append({
                "filename": meta.get("source", "unknown"),
                "page": page,
                "chunk_text": chunk["text"][:200],
            })

        return {
            "answer": answer_text,
            "sources": sources,
            "model": model,
            "chunks_used": len(context_chunks),
        }
