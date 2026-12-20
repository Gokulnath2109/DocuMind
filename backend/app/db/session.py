"""Database engine, session factory, and FastAPI session dependency."""

import threading
from typing import Dict, Iterator

from fastapi import Depends, status
from sqlalchemy import Engine, create_engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.core.exceptions import AppError

_ENGINE_CACHE: Dict[str, Engine] = {}
_ENGINE_LOCK = threading.Lock()


def get_engine(database_url: str) -> Engine:
    """Return a cached SQLAlchemy Engine for the given database URL."""
    url = database_url.strip()
    if not url:
        raise AppError(
            code="DATABASE_CONFIG_ERROR",
            message="DATABASE_URL is not configured.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )

    engine = _ENGINE_CACHE.get(url)
    if engine is not None:
        return engine

    with _ENGINE_LOCK:
        engine = _ENGINE_CACHE.get(url)
        if engine is not None:
            return engine
        kwargs: dict = {"future": True}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
        else:
            kwargs["pool_pre_ping"] = True
            kwargs["pool_size"] = 5
            kwargs["max_overflow"] = 10
        engine = create_engine(url, **kwargs)
        _ENGINE_CACHE[url] = engine
        return engine


def get_session_factory(database_url: str) -> sessionmaker[Session]:
    """Build a sessionmaker bound to the cached engine."""
    engine = get_engine(database_url)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def get_db_session(
    settings: Settings = Depends(get_settings),
) -> Iterator[Session]:
    """FastAPI dependency providing a scoped SQLAlchemy Session per request."""
    factory = get_session_factory(settings.database_url)
    session = factory()
    try:
        yield session
    except SQLAlchemyError as exc:
        session.rollback()
        raise AppError(
            code="DATABASE_ERROR",
            message="A database error occurred while processing the request.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        ) from exc
    finally:
        session.close()


def close_cached_engines() -> None:
    """Dispose all cached SQLAlchemy engines on shutdown."""
    with _ENGINE_LOCK:
        for engine in _ENGINE_CACHE.values():
            try:
                engine.dispose()
            except Exception:
                pass
        _ENGINE_CACHE.clear()
