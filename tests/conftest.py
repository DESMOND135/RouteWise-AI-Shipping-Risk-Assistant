"""Shared pytest fixtures for RouteWise AI unit and integration tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from routewise.api.dependencies import AppContainer, build_container
from routewise.api.routes import create_app
from routewise.config import Settings


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        app_env="local",
        log_file_path=str(tmp_path / "logs" / "test_routewise.log"),
        storage_backend="sqlite",
        sqlite_db_path=str(tmp_path / "test_routewise.db"),
        vector_store_backend="local",
        local_vector_index_path=str(tmp_path / "test_vector_index.json"),
        cache_backend="memory",
        semantic_cache_enabled=True,
        semantic_cache_threshold=0.90,
        semantic_cache_ttl_seconds=600,
        llm_provider="demo",
        weather_provider="mock",
        web_search_provider="mock",
        langsmith_tracing=False,
        max_agent_steps=5,
        tool_timeout_seconds=5.0,
        reviewer_email="reviewer-test@example.invalid",
        email_provider="simulated",
        simulated_email_log_path=str(tmp_path / "simulated_emails.jsonl"),
        local_auth_required=True,
        local_creds_json_path=str(tmp_path / "local_dev_credentials.json"),
        local_creds_txt_path=str(tmp_path / "LOCAL_DEV_TEST_CREDENTIALS.txt"),
        local_jwt_secret_path=str(tmp_path / "jwt_dev_secret.key"),
    )


@pytest.fixture()
def container(test_settings: Settings) -> AppContainer:
    return build_container(settings=test_settings, auto_bootstrap=True)


@pytest.fixture()
def api_client(test_settings: Settings):
    """FastAPI TestClient with real local-dev session auth enabled and default `user1` session."""
    app = create_app(settings=test_settings, auto_bootstrap=True)
    with TestClient(app) as client:
        creds = json.loads(
            Path(test_settings.local_creds_json_path).read_text(encoding="utf-8")
        )
        login_resp = client.post(
            "/api/v1/auth/login",
            json={"username": "user1", "password": creds["user1"]},
        )
        assert login_resp.status_code == 200
        token = login_resp.json()["session_token"]

        admin_resp = client.post(
            "/api/v1/auth/login",
            json={"username": "admin", "password": creds["admin"]},
        )
        assert admin_resp.status_code == 200
        admin_token = admin_resp.json()["session_token"]

        # Attach default authenticated user1 session header (ordinary user) + admin_headers helper
        client.headers.update({"Authorization": f"Bearer {token}"})
        client.admin_headers = {"Authorization": f"Bearer {admin_token}"}  # type: ignore[attr-defined]
        client.dev_passwords = creds  # type: ignore[attr-defined]
        yield client
