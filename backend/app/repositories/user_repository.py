"""SQLAlchemy repository for UserModel persistence."""

from typing import Optional

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import UserModel


class SqlAlchemyUserRepository:
    """Manages relational persistence of user accounts."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def get_by_id(self, user_id: str) -> Optional[UserModel]:
        return self._session.get(UserModel, user_id)

    def get_by_email(self, email: str) -> Optional[UserModel]:
        stmt = select(UserModel).where(UserModel.email == email.strip().lower())
        return self._session.execute(stmt).scalar_one_or_none()

    def create(self, user: UserModel) -> UserModel:
        self._session.add(user)
        try:
            self._session.commit()
        except IntegrityError:
            self._session.rollback()
            raise
        self._session.refresh(user)
        return user
