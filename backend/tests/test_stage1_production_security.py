"""Stage 1 tests: environment-aware production configuration, CORS, docs, and cookie hardening."""

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

from app.core.config import Settings, get_settings
from app.db.base import Base
from app.db.session import close_cached_engines, get_engine, get_session_factory
from app.main import create_app


def _valid_prod_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        environment="production",
        debug=False,
        auth_cookie_secure=True,
        jwt_secret_key="prod-strong-secret-" + ("x" * 48),
        cors_origins=["https://app.documind.example"],
        qdrant_url="https://qdrant.documind.example:6333",
        storage_dir=tmp_path / "storage",
        database_url=f"sqlite+pysqlite:///{(tmp_path / 'prod.db').as_posix()}",
    )


def test_development_configuration_defaults_work(tmp_path: Path) -> None:
    dev = Settings(
        _env_file=None,
        environment="development",
        debug=True,
        auth_cookie_secure=False,
        jwt_secret_key="dev-secret-" + ("y" * 32),
        cors_origins=["http://localhost:5173"],
        storage_dir=tmp_path / "storage",
    )
    assert dev.is_production is False
    assert dev.debug is True
    assert dev.auth_cookie_secure is False


def test_production_rejects_unsafe_configuration(tmp_path: Path) -> None:
    base_kwargs = dict(
        _env_file=None,
        environment="production",
        debug=False,
        auth_cookie_secure=True,
        jwt_secret_key="prod-strong-secret-" + ("x" * 48),
        cors_origins=["https://app.documind.example"],
        qdrant_url="https://qdrant.documind.example:6333",
        storage_dir=tmp_path / "storage",
    )

    with pytest.raises(ValidationError, match="DEBUG must be false"):
        Settings(**{**base_kwargs, "debug": True})

    with pytest.raises(ValidationError, match="AUTH_COOKIE_SECURE must be true"):
        Settings(**{**base_kwargs, "auth_cookie_secure": False})

    with pytest.raises(ValidationError, match="JWT_SECRET_KEY"):
        Settings(**{**base_kwargs, "jwt_secret_key": "too-short"})

    with pytest.raises(ValidationError, match="CORS_ORIGINS"):
        Settings(**{**base_kwargs, "cors_origins": ["*"]})

    with pytest.raises(ValidationError, match="CORS_ORIGINS"):
        Settings(**{**base_kwargs, "cors_origins": []})


def test_production_disables_docs_and_restricts_cors(tmp_path: Path) -> None:
    prod = _valid_prod_settings(tmp_path)
    with patch("app.main.get_settings", return_value=prod):
        app = create_app()
        with TestClient(app) as client:
            assert client.get("/api/docs").status_code == 404
            assert client.get("/api/redoc").status_code == 404
            assert client.get("/api/openapi.json").status_code == 404

            # Allowed origin preflight succeeds with restricted methods/headers
            ok_preflight = client.options(
                "/api/health",
                headers={
                    "Origin": "https://app.documind.example",
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "X-CSRF-Token, Content-Type",
                },
            )
            assert ok_preflight.status_code == 200
            assert ok_preflight.headers.get("access-control-allow-origin") == "https://app.documind.example"

            # Disallowed origin receives no allow-origin header
            bad_preflight = client.options(
                "/api/health",
                headers={
                    "Origin": "https://evil.example",
                    "Access-Control-Request-Method": "POST",
                },
            )
            assert bad_preflight.headers.get("access-control-allow-origin") is None


def test_development_preserves_docs_endpoints(tmp_path: Path) -> None:
    dev = Settings(
        _env_file=None,
        environment="development",
        debug=True,
        auth_cookie_secure=False,
        jwt_secret_key="dev-secret-" + ("y" * 32),
        cors_origins=["http://localhost:5173"],
        storage_dir=tmp_path / "storage",
    )
    with patch("app.main.get_settings", return_value=dev):
        app = create_app()
        with TestClient(app) as client:
            assert client.get("/api/docs").status_code == 200
            assert client.get("/api/redoc").status_code == 200
            assert client.get("/api/openapi.json").status_code == 200


def test_production_auth_cookies_set_secure_httponly_and_csrf(tmp_path: Path) -> None:
    prod = _valid_prod_settings(tmp_path)
    engine = get_engine(prod.database_url)
    Base.metadata.create_all(bind=engine)
    get_session_factory(prod.database_url)

    with patch("app.main.get_settings", return_value=prod):
        app = create_app()
    app.dependency_overrides[get_settings] = lambda: prod

    try:
        with TestClient(app, base_url="https://app.documind.example") as client:
            reg = client.post(
                "/api/auth/register",
                json={"name": "Prod User", "email": "prod@example.com", "password": "Password1"},
            )
            assert reg.status_code == 201

            login = client.post(
                "/api/auth/login",
                json={"email": "prod@example.com", "password": "Password1"},
            )
            assert login.status_code == 200
            set_cookies = login.headers.get_list("set-cookie")
            jwt_cookie = next(c for c in set_cookies if prod.auth_cookie_name in c)
            csrf_cookie = next(c for c in set_cookies if prod.auth_csrf_cookie_name in c)
            assert "Secure" in jwt_cookie
            assert "HttpOnly" in jwt_cookie
            assert "SameSite=lax" in jwt_cookie
            assert "Secure" in csrf_cookie
            assert "HttpOnly" not in csrf_cookie

            # CSRF still enforced on mutating endpoints
            assert client.post("/api/conversations", json={"title": "Test"}).status_code == 403
            csrf_val = client.cookies.get(prod.auth_csrf_cookie_name)
            assert (
                client.post(
                    "/api/conversations",
                    json={"title": "Test"},
                    headers={"X-CSRF-Token": csrf_val},
                ).status_code
                == 201
            )
    finally:
        app.dependency_overrides.clear()
        close_cached_engines()
