"""Shared test helpers for isolated DB + authenticated user fixtures in Modules 1-10 tests."""

from datetime import datetime, timezone
from pathlib import Path
import uuid

from fastapi import FastAPI
from sqlalchemy import select

from app.api.dependencies import get_current_user
from app.db.base import Base
from app.db.models import UserModel
from app.db.session import close_cached_engines, get_db_session, get_engine, get_session_factory


def apply_legacy_auth_and_db(app: FastAPI, tmp_path: Path) -> str:
    """Attach an isolated SQLite DB and authenticated test user to a legacy test app."""
    db_file = tmp_path / "legacy_test.db"
    db_url = f"sqlite+pysqlite:///{db_file.as_posix()}"
    engine = get_engine(db_url)
    Base.metadata.create_all(bind=engine)
    factory = get_session_factory(db_url)

    with factory() as sess:
        existing = sess.execute(select(UserModel)).scalar_one_or_none()
        if existing is None:
            user_id = str(uuid.uuid4())
            now = datetime.now(timezone.utc)
            user = UserModel(
                id=user_id,
                name="Legacy Test User",
                email="legacy@example.com",
                password_hash="not-used-in-override",
                is_active=True,
                created_at=now,
                updated_at=now,
            )
            sess.add(user)
            sess.commit()
            sess.refresh(user)
        else:
            user = existing

    def _override_db():
        sess = factory()
        try:
            yield sess
        finally:
            sess.close()

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_current_user] = lambda: user
    return db_url


def cleanup_legacy_engines() -> None:
    close_cached_engines()
