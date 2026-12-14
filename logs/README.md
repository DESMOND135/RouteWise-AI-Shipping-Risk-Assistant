# RouteWise AI — Application Logs Guide

This folder stores **only sanitized documentation and example log entries** in GitHub:

- [`routewise.log.example`](routewise.log.example) — Fictional, secret-free JSON log lines illustrating startup, authentication warnings, semantic-cache lookups (`MISS` and `HIT`), tool execution timings, guardrail refusals, and Human-in-the-Loop review notifications.

Real operational log files (`logs/routewise.log` and rotated backups `logs/routewise.log.1` through `logs/routewise.log.3`) are **excluded by [`.gitignore`](../.gitignore)** because this repository is public. Excluding real runtime logs prevents local session metadata, request diagnostics, or accidental sensitive text from ever being committed to version control.

---

## 1. JSON Log Format and Secret Scrubbing

Every log entry written by [`src/routewise/observability/logging_config.py`](../src/routewise/observability/logging_config.py) is a single-line JSON object:

| Field | Description |
| :--- | :--- |
| `ts` | ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SS.ffffff+00:00`). |
| `level` | Python log severity (`INFO`, `WARNING`, `ERROR`). |
| `logger` | Module logger name (for example `routewise.agent.orchestrator` or `routewise.cache.semantic_cache`). |
| `message` | Sanitized operational summary (never raw passwords, tokens, or full private chat messages). |
| `request_id` | Per-request correlation ID (when bound to an API or agent request). |
| `tenant_id`, `user_id`, `conversation_id` | Authenticated tenant, username, and conversation identifiers where applicable. |
| `event` | Structured event label (for example `jwt_login_failed`, `plan_tools`, `guardrail_in_blocked`, `database_error`). |
| `tool_name`, `status`, `latency_ms` | Tool execution or request timing fields. |
| `cache_status` | Semantic cache outcome (`HIT`, `MISS`, `BYPASS_CONTEXTUAL`, `BYPASS_REQUESTED`, `DISABLED`). |
| `error_type` | Exception class name on failures (without exposing database URLs or credentials). |

`SecretScrubbingFilter` runs on both `stdout` and file handlers to redact API keys (`gsk_`, `sk-`, `lsv2_`, `tvly-`, `re_`, `glc_`, `AKIA`), JWTs (`eyJ...`), database credentials (`postgresql://user:pw@...`), email addresses, SSNs, and card numbers before output.

---

## 2. Viewing Real Logs Locally

When running RouteWise locally (`APP_ENV=local`, the default in `.env.example`), the backend automatically creates `logs/routewise.log` (`RotatingFileHandler`, `5 MB` maximum per file, `3` backup files) while also printing live logs to the terminal.

- **Editor:** Open `logs/routewise.log` in VS Code or Notepad.
- **PowerShell:**
  ```powershell
  Get-Content logs\routewise.log -Tail 30
  Get-Content logs\routewise.log -Wait
  ```

The local `logs/routewise.log` file records **only local runs on your computer** — never traffic from the deployed cloud application.

---

## 3. Viewing Real Logs on Render (Deployed Application)

In the deployed backend (`APP_ENV=production`), local file logging defaults to `False` and all logs stream to container standard output (`stdout`):

1. Sign in to the **Render Dashboard**.
2. Open the **`routewise-ai-backend`** web service.
3. Select **Logs** in the left navigation bar to inspect live and recent operational logs (Render Free retains a short rolling log window, including when Neon PostgreSQL is temporarily unavailable).

---

## 4. Selected Event Logs in Neon PostgreSQL (`application_logs`)

In addition to `stdout` operational logs, [`src/routewise/observability/event_logger.py`](../src/routewise/observability/event_logger.py) asynchronously persists selected operational and security events (authentication successes/failures/revocations, unauthorized access attempts, API errors, tool timeouts/failures, guardrail blocks, and Human-in-the-Loop review events) into the dedicated `application_logs` table in Neon PostgreSQL (default 30-day retention, `DB_EVENT_LOG_RETENTION_DAYS=30`):

- **Zero secrets or private chat content:** Passwords, API keys, JWTs, database URLs, and raw user/assistant conversation messages are stripped before queuing.
- **Non-blocking:** Events are queued via `put_nowait()` and written by a background worker (`connect_timeout=2s`), so a Neon outage neither crashes the application nor delays user requests.
- **How to view:** Open **Neon Console -> Tables -> `application_logs`**, run `SELECT * FROM application_logs ORDER BY event_time DESC LIMIT 50;` in **Neon SQL Editor**, or sign in as `admin` and open the **Application Event Logs** tab (backed by `GET /api/v1/admin/logs`).
