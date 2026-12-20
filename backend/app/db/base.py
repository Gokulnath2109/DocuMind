"""SQLAlchemy 2.0 DeclarativeBase."""

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Shared declarative base for all ORM models."""
