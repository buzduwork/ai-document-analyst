import os
import uuid
from datetime import datetime, timezone

from sqlalchemy import Column, String, Integer, DateTime, create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.config import settings


class Base(DeclarativeBase):
    pass


class Document(Base):
    """Metadata record for an uploaded document."""

    __tablename__ = "documents"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    filename = Column(String, nullable=False)
    chunk_count = Column(Integer, default=0)
    uploaded_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


_engine = None
_SessionLocal = None


def _init_db():
    global _engine, _SessionLocal
    if _engine is not None:
        return
    db_url = settings.database_url
    # Ensure parent directory exists for SQLite
    if db_url.startswith("sqlite:///"):
        db_path = db_url.replace("sqlite:///", "")
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    _engine = create_engine(db_url, connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=_engine)
    _SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=_engine)


def get_db():
    """Yield a database session."""
    _init_db()
    db = _SessionLocal()
    try:
        yield db
    finally:
        db.close()
