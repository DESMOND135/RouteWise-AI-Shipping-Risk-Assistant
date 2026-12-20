"""Run realistic 25, 50, and 100 VU Locust load benchmarks against PostgreSQL (or SQLite fallback).

Simulates realistic user behavior:
- Each virtual user logs in ONCE per session (`on_start`) with a controlled ramp-up
  so logins do not all pile onto the CPU in a 1-second burst, then executes repeated
  `/api/v1/chat`, `/api/v1/shipments`, and `/health` calls over a 25-second window.
- Uses mocked LLM responses (`LLM_PROVIDER=demo`) so zero paid API calls occur.
- Measures successful chat responses (`/api/v1/chat [200_ok]`), rejected/shed requests
  (`/api/v1/chat [503_load_shed]`), latency (`p50`/`p95`/`p99`), throughput (RPS),
  and unexpected error rates separately.

Usage:
    # Against PostgreSQL (e.g., local Docker Postgres or CI pgvector service):
    TEST_POSTGRES_URL=postgresql://... python scripts/run_locust_benchmark.py

    # Against local SQLite fallback (when Docker Postgres is unavailable):
    python scripts/run_locust_benchmark.py
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx


def run_benchmark_tier(
    users: int,
    spawn_rate: int,
    duration_s: int,
    port: int,
    pg_url: str,
    workers: int,
    out_dir: Path,
) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"rw_bench_{users}_", ignore_cleanup_errors=True) as tmp:
        env = os.environ.copy()
        env.update(
            {
                "APP_ENV": "local",
                "LOG_TO_FILE": "false",
                "STORAGE_BACKEND": "postgresql" if pg_url else "sqlite",
                "DATABASE_URL": pg_url or "postgresql://unused@localhost:5432/unused",
                "SQLITE_DB_PATH": os.path.join(tmp, "bench.db"),
                "VECTOR_STORE_BACKEND": "database",
                "CACHE_BACKEND": "database",
                "LLM_PROVIDER": "demo",
                "WEATHER_PROVIDER": "mock",
                "WEB_SEARCH_PROVIDER": "mock",
                "LANGSMITH_TRACING": "false",
                "DURABLE_CHECKPOINTS_ENABLED": "false",
                "DB_EVENT_LOGGING_ENABLED": "false",
                "TRAFFIC_MAX_CONCURRENT_REQUESTS": "24",
                "TRAFFIC_MAX_QUEUE_SIZE": "48",
                "TRAFFIC_MAX_QUEUE_WAIT_SECONDS": "4.0",
                "LOCAL_CREDS_JSON_PATH": os.path.join(tmp, "creds.json"),
                "LOCAL_CREDS_TXT_PATH": os.path.join(tmp, "creds.txt"),
                "LOCAL_JWT_SECRET_PATH": os.path.join(tmp, "jwt.key"),
            }
        )
        # Pre-bootstrap schema, users, and compliance chunks once before starting multi-worker uvicorn
        boot = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; sys.path.insert(0, 'src'); "
                "from routewise.api.dependencies import build_container; "
                "c = build_container(auto_bootstrap=True); c.db.dispose()",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if boot.returncode != 0:
            raise RuntimeError(f"Bootstrap failed: {boot.stderr}")

        cmd = [
            sys.executable,
            "-m",
            "uvicorn",
            "main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "error",
        ]
        if workers > 1:
            cmd.extend(["--workers", str(workers)])

        srv = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            ready = False
            for _ in range(60):
                try:
                    if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                        ready = True
                        break
                except Exception:
                    time.sleep(0.25)
            if not ready:
                raise RuntimeError(f"Benchmark server on port {port} failed to start")

            creds = json.loads(Path(env["LOCAL_CREDS_JSON_PATH"]).read_text(encoding="utf-8"))
            loc_env = env.copy()
            loc_env["ROUTEWISE_LOAD_USER"] = "user1"
            loc_env["ROUTEWISE_LOAD_PASSWORD"] = creds["user1"]
            csv_prefix = str(out_dir / f"locust_{users}vu")

            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "locust",
                    "-f",
                    "tests/load/locustfile.py",
                    "--headless",
                    "-u",
                    str(users),
                    "-r",
                    str(spawn_rate),
                    "-t",
                    f"{duration_s}s",
                    "--host",
                    f"http://127.0.0.1:{port}",
                    "--csv",
                    csv_prefix,
                    "--only-summary",
                ],
                env=loc_env,
                capture_output=True,
                text=True,
                timeout=120,
            )

            with open(csv_prefix + "_stats.csv", newline="", encoding="utf-8") as f:
                rows = {r["Name"]: r for r in csv.DictReader(f)}

            def _pick(name: str) -> dict:
                r = rows.get(name)
                if not r:
                    return {"reqs": 0, "fail": 0, "rps": 0.0, "p50_ms": 0, "p95_ms": 0, "p99_ms": 0}
                return {
                    "reqs": int(r["Request Count"]),
                    "fail": int(r["Failure Count"]),
                    "rps": round(float(r["Requests/s"]), 2),
                    "p50_ms": int(float(r["50%"])),
                    "p95_ms": int(float(r["95%"])),
                    "p99_ms": int(float(r["99%"])),
                }

            tier_summary = {
                "virtual_users": users,
                "spawn_rate": spawn_rate,
                "duration_seconds": duration_s,
                "database_backend": "postgresql" if pg_url else "sqlite",
                "uvicorn_workers": workers,
                "chat_200_ok": _pick("/api/v1/chat [200_ok]"),
                "chat_503_load_shed": _pick("/api/v1/chat [503_load_shed]"),
                "shipments": _pick("/api/v1/shipments"),
                "login": _pick("/api/v1/auth/login"),
                "health": _pick("/health"),
                "aggregated": _pick("Aggregated"),
            }
            print(
                f"\n=== {users} VUs ({tier_summary['database_backend']}, workers={workers}, {duration_s}s) ===\n"
                f"  chat [200_ok]        : reqs={tier_summary['chat_200_ok']['reqs']} "
                f"rps={tier_summary['chat_200_ok']['rps']} p50={tier_summary['chat_200_ok']['p50_ms']}ms "
                f"p95={tier_summary['chat_200_ok']['p95_ms']}ms p99={tier_summary['chat_200_ok']['p99_ms']}ms\n"
                f"  chat [503_load_shed] : reqs={tier_summary['chat_503_load_shed']['reqs']} "
                f"rps={tier_summary['chat_503_load_shed']['rps']}\n"
                f"  shipments            : reqs={tier_summary['shipments']['reqs']} "
                f"p50={tier_summary['shipments']['p50_ms']}ms p95={tier_summary['shipments']['p95_ms']}ms\n"
                f"  login (1x/session)   : reqs={tier_summary['login']['reqs']} "
                f"p50={tier_summary['login']['p50_ms']}ms p95={tier_summary['login']['p95_ms']}ms\n"
                f"  Aggregated           : reqs={tier_summary['aggregated']['reqs']} "
                f"fail={tier_summary['aggregated']['fail']} rps={tier_summary['aggregated']['rps']} "
                f"p50={tier_summary['aggregated']['p50_ms']}ms p95={tier_summary['aggregated']['p95_ms']}ms "
                f"p99={tier_summary['aggregated']['p99_ms']}ms"
            )
            return tier_summary
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except Exception:
                srv.kill()


def main() -> None:
    pg_url = os.getenv("TEST_POSTGRES_URL", "").strip()
    workers = 2 if (pg_url and os.name != "nt") else 1
    out_dir = Path(os.getenv("BENCHMARK_OUT_DIR", ".routewise_local/benchmarks"))
    out_dir.mkdir(parents=True, exist_ok=True)

    results = [
        run_benchmark_tier(25, 10, 20, 8095, pg_url, workers, out_dir),
        run_benchmark_tier(50, 15, 25, 8096, pg_url, workers, out_dir),
        run_benchmark_tier(100, 20, 30, 8097, pg_url, workers, out_dir),
    ]
    summary_path = out_dir / "locust_benchmark_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark summary to {summary_path}")


if __name__ == "__main__":
    main()
