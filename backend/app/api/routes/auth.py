"""Authentication API routes (register, login, logout, current user)."""

import secrets

from fastapi import APIRouter, Depends, Response, status

from app.api.dependencies import get_auth_service, get_current_user
from app.core.config import Settings, get_settings
from app.db.models import UserModel
from app.schemas.auth import (
    AuthTokenResponse,
    LoginRequest,
    RegisterRequest,
    UserResponse,
)
from app.services.auth_service import AuthService, to_user_response

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register User",
)
async def register(
    payload: RegisterRequest,
    service: AuthService = Depends(get_auth_service),
) -> UserResponse:
    """Register a new user account with Argon2-hashed password."""
    return service.register(payload)


@router.post(
    "/login",
    response_model=AuthTokenResponse,
    summary="Login User",
)
async def login(
    payload: LoginRequest,
    response: Response,
    settings: Settings = Depends(get_settings),
    service: AuthService = Depends(get_auth_service),
) -> AuthTokenResponse:
    """Authenticate user and issue JWT via JSON body and HttpOnly cookie + CSRF token."""
    auth_resp, token = service.login(payload)
    max_age = settings.access_token_expire_minutes * 60
    csrf_token = secrets.token_urlsafe(32)

    response.set_cookie(
        key=settings.auth_cookie_name,
        value=token,
        httponly=True,
        secure=settings.auth_cookie_secure,
        samesite=settings.auth_cookie_samesite,
        max_age=max_age,
        path="/",
    )
    response.set_cookie(
        key=settings.auth_csrf_cookie_name,
        value=csrf_token,
        httponly=False,
        secure=settings.auth_cookie_secure,
        samesite=settings.auth_cookie_samesite,
        max_age=max_age,
        path="/",
    )
    return auth_resp


@router.post(
    "/logout",
    summary="Logout User",
)
async def logout(
    response: Response,
    settings: Settings = Depends(get_settings),
) -> dict:
    """Clear authentication and CSRF cookies."""
    response.delete_cookie(
        key=settings.auth_cookie_name,
        path="/",
        httponly=True,
        secure=settings.auth_cookie_secure,
        samesite=settings.auth_cookie_samesite,
    )
    response.delete_cookie(
        key=settings.auth_csrf_cookie_name,
        path="/",
        httponly=False,
        secure=settings.auth_cookie_secure,
        samesite=settings.auth_cookie_samesite,
    )
    return {"message": "Logged out successfully."}


@router.get(
    "/me",
    response_model=UserResponse,
    summary="Get Current Authenticated User",
)
async def me(
    current_user: UserModel = Depends(get_current_user),
) -> UserResponse:
    """Return the authenticated user's profile."""
    return to_user_response(current_user)
