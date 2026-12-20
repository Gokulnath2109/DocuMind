"""Request and response schemas for user authentication and JWT sessions."""

from datetime import datetime
import re

from pydantic import BaseModel, EmailStr, Field, field_validator


class RegisterRequest(BaseModel):
    """Payload for POST /api/auth/register."""

    name: str = Field(..., min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=128)

    @field_validator("name")
    @classmethod
    def _clean_name(cls, value: str) -> str:
        stripped = " ".join(value.split())
        if len(stripped) < 2:
            raise ValueError("Name must contain at least 2 non-whitespace characters.")
        return stripped

    @field_validator("email")
    @classmethod
    def _normalize_email(cls, value: EmailStr) -> str:
        return str(value).strip().lower()

    @field_validator("password")
    @classmethod
    def _validate_password_strength(cls, value: str) -> str:
        if not re.search(r"[A-Za-z]", value) or not re.search(r"\d", value):
            raise ValueError(
                "Password must be at least 8 characters and include at least one letter and one digit."
            )
        return value


class LoginRequest(BaseModel):
    """Payload for POST /api/auth/login."""

    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def _normalize_email(cls, value: EmailStr) -> str:
        return str(value).strip().lower()


class UserResponse(BaseModel):
    """Public authenticated user profile (never exposes password_hash)."""

    id: str
    name: str
    email: str
    is_active: bool
    created_at: datetime


class AuthTokenResponse(BaseModel):
    """Response returned on successful login."""

    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserResponse
