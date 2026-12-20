# RouteWise AI — Observability, SLOs, Alerts, and Runbooks

This document defines the monitoring stack, Service Level Objectives (SLOs), alert thresholds, and incident response runbooks for RouteWise AI.

---

## 1. Monitoring Stack

| Layer | Tool / Endpoint | Status | What It Measures |
| :--- | :--- | :--- | :--- |
| **Structured JSON Logs** | `stdout` (Render Logs) + local rotating `logs/routewise.log` | Live | Request IDs, latency, tool timings, cache status, errors, load shedding, circuit breaker transitions |
| **Audit Event Logs** | Neon PostgreSQL `application_logs` (`GET /api/v1/admin/logs`) | Live | Auth success/failure/revocation, 401/403 denials, API errors, tool failures, guardrail blocks, HITL decisions |
| **Metrics & Percentiles** | Protected `GET /metrics` + Grafana Cloud Free HTTPS Push | Live | RPS throughput, p50/p95/p99 latency histograms, 4xx/5xx error rate, tool calls, cache hit ratio, load shedding, circuit breakers, verified LLM tokens & estimated cost |
| **Agent Traces** | LangSmith (`LANGSMITH_TRACING=true`) | Optional | Full LangGraph node execution tree, LLM prompts/responses (PII-scrubbed) |
| **Future AWS Monitoring** | Amazon CloudWatch Logs & Dashboard (`infra/terraform/modules/observability_secrets/`) | Prepared (Not Deployed) | EKS container logs, RDS/ALB metrics, CloudWatch alarms |

---

## 2. Service Level Objectives (SLOs) — Target Production Baseline

*(Note: Free-tier hosting on Render sleeps after 15 minutes of inactivity, so availability and p95 latency SLOs apply to warm instances or a future always-on deployment.)*

| SLI | PromQL Expression | Target SLO |
| :--- | :--- | :--- |
| **Availability / Success Rate** | `1 - (sum(rate(routewise_http_errors_total{status_class="5xx"}[5m])) / clamp_min(sum(rate(routewise_http_requests_total[5m])), 1e-6))` | `>= 99.0%` (non-5xx on warm backend) |
| **API Latency (p95, non-streaming)** | `histogram_quantile(0.95, sum(rate(routewise_http_request_duration_seconds_bucket{route="/api/v1/chat"}[5m])) by (le))` | `<= 3.0s` (cache HIT `<= 0.3s`) |
| **API Latency (p99, non-streaming)** | `histogram_quantile(0.99, sum(rate(routewise_http_request_duration_seconds_bucket{route="/api/v1/chat"}[5m])) by (le))` | `<= 8.0s` |
| **Throughput (RPS)** | `sum(rate(routewise_http_requests_total[1m]))` | Tracked continuously |
| **Load Shedding Rate** | `sum(rate(routewise_load_shed_total[5m]))` | `< 1%` under normal load |

---

## 3. Recommended Alert Thresholds

| Alert | Condition | Severity | Action |
| :--- | :--- | :--- | :--- |
| **High 5xx Error Rate** | `5xx` rate `> 5%` for 5 minutes | Critical | Check Render Logs, `/health`, and Neon status |
| **Database Unavailable (`503`)** | Any `api_database_error` spike or `/health` `database != ok` | Critical | Verify Neon Console compute/storage status and connection pool |
| **Circuit Breaker Open** | `increase(routewise_circuit_breaker_events_total{event="short_circuit"}[5m]) > 0` | Warning | Inspect failing downstream tool/LLM provider and wait for half-open probe |
| **Sustained Load Shedding** | `increase(routewise_load_shed_total[5m]) > 10` | Warning | Scale replicas or tune `TRAFFIC_MAX_CONCURRENT_REQUESTS` |
| **Auth Brute-Force Spike** | `auth_login_failed` `> 20` in 5 minutes in `application_logs` | Warning | Rotate credentials and enable WAF/API rate limiting |

---

## 4. Incident Response Runbooks

### Runbook A: Backend Returns `HTTP 503` (Database Unavailable)
1. Call `GET /health` and inspect `components.database`.
2. Check **Neon Console -> Monitoring** for compute suspension, storage quota (`0.5 GB` Free limit), or network issues.
3. Verify `DATABASE_URL` in Render Environment Secrets (never print the secret).
4. Remember: `stdout` operational logs in **Render -> Logs** remain active even while Neon is down.

### Runbook B: LLM Provider Failing or Circuit Breaker Open
1. Check `components.llm_gateway` in `GET /health` and look for `llm_synthesis_failed` or `circuit_breaker_short_circuited` in Render Logs.
2. Verify Groq Free Tier quota at https://console.groq.com/settings/limits.
3. RouteWise automatically falls back to grounded deterministic synthesis with a visible unavailability notice and skips caching degraded answers.
4. Once Groq recovers, the circuit breaker automatically tests a single `HALF_OPEN` probe after `CIRCUIT_BREAKER_COOLDOWN_SECONDS` (30s) and closes on success.

### Runbook C: Bad Deployment Rollback
1. **Current Render hosting:** Open **Render Dashboard -> `routewise-ai-backend` -> Deploys**, select the last healthy deploy, and click **Rollback** (or run `git revert <commit>` and push to `main`).
2. **Future AWS EKS deployment:** Run `kubectl rollout undo deployment/routewise-api -n routewise` and verify `kubectl rollout status deployment/routewise-api -n routewise`.
