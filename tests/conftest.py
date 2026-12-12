"""Shared pytest fixtures for RouteWise AI unit and integration tests."""

from __future__ import annotations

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
    )


@pytest.fixture()
def container(test_settings: Settings) -> AppContainer:
    return build_container(settings=test_settings, auto_bootstrap=True)


@pytest.fixture()
def api_client(test_settings: Settings):
    app = create_app(settings=test_settings, auto_bootstrap=True)
    with TestClient(app) as client:
        yield client
