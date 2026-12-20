"""Password hashing (Argon2id) and JWT token creation/verification."""

from datetime import datetime, timedelta, timezone
from typing import Any, Dict

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from fastapi import status

from app.core.config import Settings
from app.core.exceptions import AppError

_PASSWORD_HASHER = PasswordHasher()


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    return _PASSWORD_HASHER.hash(password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored Argon2 hash."""
    try:
        return _PASSWORD_HASHER.verify(password_hash, plain_password)
    except (VerifyMismatchError, InvalidHashError):
        return False


def _require_jwt_secret(settings: Settings) -> str:
    secret = (settings.jwt_secret_key or "").strip()
    if len(secret) < 32:
        raise AppError(
            code="AUTH_CONFIG_ERROR",
            message="JWT_SECRET_KEY must be configured with at least 32 characters.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )
    return secret


def create_access_token(user_id: str, settings: Settings) -> str:
    """Create a signed JWT access token for the given user ID."""
    secret = _require_jwt_secret(settings)
    now = datetime.now(timezone.utc)
    exp = now + timedelta(minutes=settings.access_token_expire_minutes)
    payload: Dict[str, Any] = {
        "sub": user_id,
        "type": "access",
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    return jwt.encode(payload, secret, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str, settings: Settings) -> Dict[str, Any]:
    """Verify JWT signature, expiration, algorithm, and required claims."""
    secret = _require_jwt_secret(settings)
    try:
        payload = jwt.decode(
            token,
            secret,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["sub", "exp", "iat", "type"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AppError(
            code="TOKEN_EXPIRED",
            message="Authentication token has expired.",
            status_code=status.HTTP_401_UNAUTHORIZED,
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise AppError(
            code="INVALID_TOKEN",
            message="Invalid authentication token.",
            status_code=status.HTTP_401_UNAUTHORIZED,
        ) from exc

    if payload.get("type") != "access" or not str(payload.get("sub") or "").strip():
        raise AppError(
            code="INVALID_TOKEN",
            message="Invalid authentication token claims.",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )
    return payload
