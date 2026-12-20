"""Authentication business logic for registration, login, and user lookup."""

import uuid
from datetime import datetime, timezone
from typing import Tuple

from fastapi import status
from sqlalchemy.exc import IntegrityError

from app.core.config import Settings
from app.core.exceptions import AppError
from app.core.security import create_access_token, hash_password, verify_password
from app.db.models import UserModel
from app.repositories.user_repository import SqlAlchemyUserRepository
from app.schemas.auth import (
    AuthTokenResponse,
    LoginRequest,
    RegisterRequest,
    UserResponse,
)


def to_user_response(user: UserModel) -> UserResponse:
    return UserResponse(
        id=user.id,
        name=user.name,
        email=user.email,
        is_active=user.is_active,
        created_at=user.created_at,
    )


class AuthService:
    """Handles user registration, credential verification, and JWT issuance."""

    def __init__(
        self,
        settings: Settings,
        user_repository: SqlAlchemyUserRepository,
    ) -> None:
        self._settings = settings
        self._users = user_repository

    def register(self, request: RegisterRequest) -> UserResponse:
        existing = self._users.get_by_email(request.email)
        if existing is not None:
            raise AppError(
                code="EMAIL_ALREADY_REGISTERED",
                message="An account with this email address already exists.",
                status_code=status.HTTP_409_CONFLICT,
            )

        now = datetime.now(timezone.utc)
        user = UserModel(
            id=str(uuid.uuid4()),
            name=request.name,
            email=request.email,
            password_hash=hash_password(request.password),
            is_active=True,
            created_at=now,
            updated_at=now,
        )
        try:
            created = self._users.create(user)
        except IntegrityError as exc:
            raise AppError(
                code="EMAIL_ALREADY_REGISTERED",
                message="An account with this email address already exists.",
                status_code=status.HTTP_409_CONFLICT,
            ) from exc
        return to_user_response(created)

    def login(self, request: LoginRequest) -> Tuple[AuthTokenResponse, str]:
        user = self._users.get_by_email(request.email)
        if user is None or not verify_password(request.password, user.password_hash):
            raise AppError(
                code="INVALID_CREDENTIALS",
                message="Invalid email or password.",
                status_code=status.HTTP_401_UNAUTHORIZED,
            )
        if not user.is_active:
            raise AppError(
                code="INACTIVE_USER",
                message="User account is inactive.",
                status_code=status.HTTP_403_FORBIDDEN,
            )

        token = create_access_token(user.id, self._settings)
        response = AuthTokenResponse(
            access_token=token,
            token_type="bearer",
            expires_in=self._settings.access_token_expire_minutes * 60,
            user=to_user_response(user),
        )
        return response, token

    def get_active_user(self, user_id: str) -> UserModel:
        user = self._users.get_by_id(user_id)
        if user is None or not user.is_active:
            raise AppError(
                code="INVALID_TOKEN",
                message="Authenticated user not found or inactive.",
                status_code=status.HTTP_401_UNAUTHORIZED,
            )
        return user
