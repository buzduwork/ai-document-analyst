from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    llm_provider: str = Field(default="openai", description="LLM provider: openai or anthropic")
    openai_api_key: str = Field(default="", description="OpenAI API key")
    anthropic_api_key: str = Field(default="", description="Anthropic API key")
    embedding_model: str = Field(default="text-embedding-3-small", description="Embedding model name")
    chat_model: str = Field(default="gpt-4o-mini", description="Chat model name")
    chroma_persist_dir: str = Field(default="./storage/chroma", description="ChromaDB persistence directory")
    database_url: str = Field(default="sqlite:///./storage/documents.db", description="SQLite database URL")
    host: str = Field(default="0.0.0.0", description="Server host")
    port: int = Field(default=8000, description="Server port")
    log_level: str = Field(default="INFO", description="Logging level")

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
