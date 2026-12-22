"""Locust load and stress tests for RouteWise AI.

Two test modes:
1. Default mock/demo load test (zero paid API calls):
   Run against a local FastAPI instance started with `LLM_PROVIDER=demo`:
     uvicorn main:app --host 127.0.0.1 --port 8000
     locust -f tests/load/locustfile.py --headless -u 20 -r 5 -t 20s --host http://127.0.0.1:8000

2. Controlled real-model validation (low concurrency to respect Groq free-tier RPM/TPM):
     set ROUTEWISE_LOAD_USER=user1
     set ROUTEWISE_LOAD_PASSWORD=<your_local_password>
     locust -f tests/load/locustfile.py --headless -u 2 -r 1 -t 15s --host https://routewise-ai-backend.onrender.com

Credentials are read from environment variables or local gitignored
`.routewise_local/local_dev_credentials.json` — never hardcoded.
"""

from __future__ import annotations

import io
import json
import os
import random
from pathlib import Path

from locust import HttpUser, between, task
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

_SAMPLE_QUESTIONS = [
    "What is the cold-chain temperature status of shipment SHP-2026-1004?",
    "List all delayed dairy shipments.",
    "What storage temperature band is required for chilled pasteurized milk?",
    "How do operations teams resolve a HOLD_VET_CERT_MISSING customs hold?",
    "Check marine weather conditions at Rotterdam port.",
]


def _build_load_test_pdf() -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.drawString(60, 740, "1. What storage temperature band is required for chilled milk?")
    c.drawString(60, 715, "2. What is the status of shipment SHP-2026-1001?")
    c.save()
    return buf.getvalue()


_LOAD_TEST_PDF_BYTES = _build_load_test_pdf()
_INCLUDE_PDF_QA = os.getenv("ROUTEWISE_LOAD_INCLUDE_PDF_QA", "0").strip().lower() in (
    "1",
    "true",
    "yes",
)


def _resolve_load_credentials() -> tuple[str, str]:
    env_user = os.getenv("ROUTEWISE_LOAD_USER", "").strip()
    env_pw = os.getenv("ROUTEWISE_LOAD_PASSWORD", "").strip()
    if env_user and env_pw:
        return env_user, env_pw

    creds_path = Path(".routewise_local/local_dev_credentials.json")
    if creds_path.exists():
        data = json.loads(creds_path.read_text(encoding="utf-8"))
        if "user1" in data:
            return "user1", str(data["user1"])

    return "user1", ""


class RouteWiseApiUser(HttpUser):
    """Simulates authenticated RouteWise AI users across health, shipment, and chat endpoints."""

    wait_time = between(0.2, 0.8)

    def on_start(self) -> None:
        self.headers: dict[str, str] = {}
        username, password = _resolve_load_credentials()
        if not password:
            return
        with self.client.post(
            "/api/v1/auth/login",
            json={"username": username, "password": password},
            name="/api/v1/auth/login",
            catch_response=True,
        ) as resp:
            if resp.status_code == 200:
                token = resp.json().get("session_token", "")
                self.headers = {"Authorization": f"Bearer {token}"}
                resp.success()
            else:
                resp.failure(f"Login failed with HTTP {resp.status_code}")

    @task(2)
    def check_health(self) -> None:
        self.client.get("/health", name="/health")

    @task(3)
    def list_shipments(self) -> None:
        if not self.headers:
            return
        self.client.get("/api/v1/shipments", headers=self.headers, name="/api/v1/shipments")

    @task(5)
    def ask_chat_question(self) -> None:
        if not self.headers:
            return
        q = random.choice(_SAMPLE_QUESTIONS)
        with self.client.post(
            "/api/v1/chat",
            json={"message": q},
            headers=self.headers,
            name="/api/v1/chat [200_ok]",
            catch_response=True,
        ) as resp:
            if resp.status_code == 200:
                resp.success()
            elif resp.status_code == 503:
                # Expected traffic backpressure / load shedding under high concurrency
                resp.request_meta["name"] = "/api/v1/chat [503_load_shed]"
                resp.success()
            else:
                resp.failure(f"Unexpected HTTP {resp.status_code}")

    @task(1)
    def upload_pdf_and_download_report(self) -> None:
        if not self.headers or not _INCLUDE_PDF_QA:
            return
        with self.client.post(
            "/api/v1/pdf-qa/upload",
            files={"file": ("load_questions.pdf", _LOAD_TEST_PDF_BYTES, "application/pdf")},
            headers=self.headers,
            name="/api/v1/pdf-qa/upload [200_ok]",
            catch_response=True,
        ) as resp:
            if resp.status_code == 200:
                run_id = resp.json().get("run_id")
                resp.success()
                if run_id:
                    with self.client.get(
                        f"/api/v1/pdf-qa/runs/{run_id}/report",
                        headers=self.headers,
                        name="/api/v1/pdf-qa/runs/{id}/report",
                        catch_response=True,
                    ) as dl:
                        if dl.status_code == 200 and dl.content.startswith(b"%PDF-"):
                            dl.success()
                        else:
                            dl.failure(f"Report download failed with HTTP {dl.status_code}")
            elif resp.status_code == 503:
                resp.request_meta["name"] = "/api/v1/pdf-qa/upload [503_load_shed]"
                resp.success()
            else:
                resp.failure(f"Unexpected PDF upload HTTP {resp.status_code}")
