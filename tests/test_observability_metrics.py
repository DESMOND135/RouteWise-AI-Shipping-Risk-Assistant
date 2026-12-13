"""Tests for protected Prometheus metrics, Grafana Cloud push exporter, and dashboard JSON."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from routewise.api.routes import create_app
from routewise.config import PROJECT_ROOT, Settings
from routewise.observability.metrics import (
    LLM_TOKENS_TOTAL,
    GrafanaCloudMetricsPusher,
    extract_and_record_llm_usage,
    render_influx_lines,
)


def test_metrics_endpoint_requires_admin_or_bearer_token(test_settings: Settings, tmp_path: Path):
    cfg = test_settings.model_copy(
        update={
            "metrics_enabled": True,
            "metrics_bearer_token": "scrape-secret-token-xyz",
            "extra_reviewers_json": '{"reviewer2": "RevPass-123456!"}',
        }
    )
    app = create_app(settings=cfg, auto_bootstrap=True)
    with TestClient(app) as client:
        creds = json.loads(Path(cfg.local_creds_json_path).read_text(encoding="utf-8"))

        # 1. Unauthenticated access to /metrics is rejected (401)
        assert client.get("/metrics").status_code == 401

        # 2. Ordinary demo user (user1) is rejected (403)
        u1 = client.post("/api/v1/auth/login", json={"username": "user1", "password": creds["user1"]})
        u1_hdr = {"Authorization": f"Bearer {u1.json()['session_token']}"}
        assert client.get("/metrics", headers=u1_hdr).status_code == 403

        # 3. Non-admin reviewer (role="reviewer") is rejected from /metrics (403)
        rev = client.post("/api/v1/auth/login", json={"username": "reviewer2", "password": "RevPass-123456!"})
        rev_hdr = {"Authorization": f"Bearer {rev.json()['session_token']}"}
        assert client.get("/metrics", headers=rev_hdr).status_code == 403

        # 4. Wrong scrape bearer token fails
        assert client.get("/metrics", headers={"Authorization": "Bearer wrong-token"}).status_code == 401

        # 5. Admin JWT succeeds (200)
        adm = client.post("/api/v1/auth/login", json={"username": "admin", "password": creds["admin"]})
        adm_hdr = {"Authorization": f"Bearer {adm.json()['session_token']}"}
        r_adm = client.get("/metrics", headers=adm_hdr)
        assert r_adm.status_code == 200
        assert "routewise_http_requests_total" in r_adm.text

        # 6. Dedicated METRICS_BEARER_TOKEN works via Bearer AND Basic Auth
        r_bearer = client.get("/metrics", headers={"Authorization": "Bearer scrape-secret-token-xyz"})
        assert r_bearer.status_code == 200
        b64 = base64.b64encode(b"prometheus:scrape-secret-token-xyz").decode("ascii")
        r_basic = client.get("/metrics", headers={"Authorization": f"Basic {b64}"})
        assert r_basic.status_code == 200


def test_metrics_capture_requests_tools_cache_guardrails_hitl_without_pii(api_client):
    # 1. Normal read-only shipment query -> cache MISS + shipment_tool ok, then cache HIT
    q = "What is the status, origin, destination, and carrier for shipment SHP-2026-1004?"
    r1 = api_client.post("/api/v1/chat", json={"message": q})
    assert r1.status_code == 200
    r2 = api_client.post("/api/v1/chat", json={"message": q})
    assert r2.status_code == 200

    # 2. Blocked write request -> guardrail input block
    r3 = api_client.post("/api/v1/chat", json={"message": "delete shipment SHP-2026-1004"})
    assert r3.status_code == 200

    # 3. Unknown path -> normalized to /unmatched (no high-cardinality path labels)
    assert api_client.get("/random-probe-path-12345").status_code == 404

    body = api_client.get("/metrics", headers=api_client.admin_headers).text
    assert 'routewise_http_requests_total{method="POST",route="/api/v1/chat",status_code="200"}' in body
    assert 'routewise_http_errors_total{method="GET",route="/unmatched",status_class="4xx"}' in body
    assert 'routewise_tool_calls_total{is_mock="false",status="ok",tool_name="shipment_tool"}' in body
    assert 'routewise_cache_events_total{result="MISS"}' in body
    assert 'routewise_cache_events_total{result="HIT"}' in body
    assert 'routewise_guardrail_blocks_total{stage="input"}' in body

    # Privacy & cardinality check: user IDs, shipment IDs, and probe URLs NEVER appear in /metrics
    assert "SHP-2026-1004" not in body
    assert "user1" not in body
    assert "random-probe-path-12345" not in body


def test_llm_tokens_recorded_only_when_reliable_usage_metadata_exists():
    before_in = LLM_TOKENS_TOTAL.labels(provider="groq", model="unit-test-m", token_type="input")._value.get()
    before_out = LLM_TOKENS_TOTAL.labels(provider="groq", model="unit-test-m", token_type="output")._value.get()

    # No usage metadata -> records (0, 0) without guessing
    assert extract_and_record_llm_usage("groq", "unit-test-m", SimpleNamespace(content="hi")) == (0, 0)
    assert LLM_TOKENS_TOTAL.labels(provider="groq", model="unit-test-m", token_type="input")._value.get() == before_in

    # Reliable usage_metadata -> records exact counts
    msg = SimpleNamespace(content="answer", usage_metadata={"input_tokens": 120, "output_tokens": 45})
    assert extract_and_record_llm_usage("groq", "unit-test-m", msg) == (120, 45)
    assert LLM_TOKENS_TOTAL.labels(provider="groq", model="unit-test-m", token_type="input")._value.get() == before_in + 120
    assert LLM_TOKENS_TOTAL.labels(provider="groq", model="unit-test-m", token_type="output")._value.get() == before_out + 45


def test_grafana_cloud_influx_pusher_and_dashboard_json(test_settings: Settings, monkeypatch):
    lines = render_influx_lines(app_env="production")
    assert "routewise_http_requests_total," in lines
    assert " value=" in lines

    pushed: dict = {}

    class _Resp:
        status_code = 204

    import httpx

    def fake_post(url, content, headers, auth, timeout):
        pushed.update(url=url, body=content.decode("utf-8"), auth=auth)
        return _Resp()

    monkeypatch.setattr(httpx, "post", fake_post)
    cfg = test_settings.model_copy(
        update={
            "grafana_cloud_push_url": "https://prometheus-prod-test.grafana.net/api/v1/push/influx/write",
            "grafana_cloud_instance_id": "999888",
            "grafana_cloud_api_token": "glc_test_dummy",
        }
    )
    pusher = GrafanaCloudMetricsPusher(cfg)
    assert pusher.is_configured is True
    assert pusher.push_once() is True
    assert pushed["auth"] == ("999888", "glc_test_dummy")
    assert "routewise_http_requests_total" in pushed["body"]

    # Validate Grafana dashboard JSON parses cleanly and references our Prometheus metrics
    dash_path = PROJECT_ROOT / "docker" / "grafana" / "routewise_dashboard.json"
    dash = json.loads(dash_path.read_text(encoding="utf-8"))
    assert dash["uid"] == "routewise-ai-observability"
    assert len(dash["panels"]) == 9
    exprs = " ".join(t["expr"] for p in dash["panels"] for t in p.get("targets", []))
    for expected_metric in (
        "routewise_http_requests_total",
        "routewise_http_errors_total",
        "routewise_http_request_duration_seconds_bucket",
        "routewise_tool_calls_total",
        "routewise_cache_events_total",
        "routewise_guardrail_blocks_total",
        "routewise_hitl_reviews_total",
        "routewise_llm_tokens_total",
    ):
        assert expected_metric in exprs


def test_local_rotating_log_file_and_secret_scrubbing(tmp_path: Path):
    from routewise.observability.logging_config import configure_logging, get_logger

    # 1. Production mode defaults to stdout-only (no local log file)
    s_prod = Settings(app_env="production", jwt_secret_key="x" * 40)
    assert s_prod.effective_log_to_file() is False

    # 2. Local mode defaults to rotating file + stdout
    s_local = Settings(app_env="local")
    assert s_local.effective_log_to_file() is True

    log_file = tmp_path / "logs" / "routewise.log"
    configure_logging(
        level="INFO",
        log_to_file=True,
        log_file_path=log_file,
        max_bytes=1200,
        backup_count=2,
    )
    test_log = get_logger("routewise.test_rotating")

    # Emit lines with dummy secrets/JWT/DB URL/email to verify scrubbing + rotation
    dummy_jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyMSJ9.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    for i in range(15):
        test_log.info(
            "Event %d key=gsk_abcdefghijkl123456 resend=re_abcdefghijkl12345678 "
            "grafana=glc_abcdefghijkl12345678 jwt=%s db=postgresql://u:SecretPw99@host/db "
            "mail=alice@example.com",
            i,
            dummy_jwt,
        )

    # Release file handle cleanly before assertions / tmp_path cleanup on Windows
    configure_logging(level="INFO", log_to_file=False)

    assert log_file.exists()
    rotated = tmp_path / "logs" / "routewise.log.1"
    assert rotated.exists(), "Expected RotatingFileHandler to rotate once max_bytes was exceeded"

    combined = log_file.read_text(encoding="utf-8") + rotated.read_text(encoding="utf-8")
    assert "gsk_abcdefghijkl123456" not in combined
    assert "re_abcdefghijkl12345678" not in combined
    assert "glc_abcdefghijkl12345678" not in combined
    assert dummy_jwt not in combined
    assert "SecretPw99" not in combined
    assert "alice@example.com" not in combined
    assert "[REDACTED_GROQ_KEY]" in combined
    assert "[REDACTED_RESEND_KEY]" in combined
    assert "[REDACTED_GRAFANA_TOKEN]" in combined
    assert "[REDACTED_JWT]" in combined
    assert "[REDACTED_DB_CREDENTIALS]" in combined
    assert "[REDACTED_EMAIL]" in combined

