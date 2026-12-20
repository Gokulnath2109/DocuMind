"""Reusable FastAPI authentication dependencies with Bearer + HttpOnly CSRF support."""

import secrets
from typing import Optional

from fastapi import Depends, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.exceptions import AppError
from app.core.security import decode_access_token
from app.db.models import UserModel
from app.db.session import get_db_session
from app.repositories.user_repository import SqlAlchemyUserRepository
from app.services.auth_service import AuthService

_BEARER_SCHEME = HTTPBearer(auto_error=False)
_MUTATING_METHODS = {"POST", "PUT", "PATCH", "DELETE"}


def get_auth_service(
    settings: Settings = Depends(get_settings),
    session: Session = Depends(get_db_session),
) -> AuthService:
    """Dependency provider for AuthService."""
    return AuthService(
        settings=settings,
        user_repository=SqlAlchemyUserRepository(session),
    )


def get_current_user(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_BEARER_SCHEME),
    settings: Settings = Depends(get_settings),
    auth_service: AuthService = Depends(get_auth_service),
) -> UserModel:
    """Extract and validate the authenticated user from Bearer token or HttpOnly cookie."""
    token: Optional[str] = None
    used_cookie = False

    if credentials is not None and credentials.scheme.lower() == "bearer":
        token = credentials.credentials
    else:
        cookie_token = request.cookies.get(settings.auth_cookie_name)
        if cookie_token:
            token = cookie_token
            used_cookie = True

    if not token:
        raise AppError(
            code="AUTHENTICATION_REQUIRED",
            message="Authentication credentials were not provided.",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    if used_cookie and request.method.upper() in _MUTATING_METHODS:
        csrf_cookie = request.cookies.get(settings.auth_csrf_cookie_name)
        csrf_header = request.headers.get("X-CSRF-Token")
        if (
            not csrf_cookie
            or not csrf_header
            or not secrets.compare_digest(csrf_cookie, csrf_header)
        ):
            raise AppError(
                code="CSRF_VALIDATION_FAILED",
                message="CSRF token validation failed.",
                status_code=status.HTTP_403_FORBIDDEN,
            )

    payload = decode_access_token(token, settings)
    return auth_service.get_active_user(str(payload["sub"]))
