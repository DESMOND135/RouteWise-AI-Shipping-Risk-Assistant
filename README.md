# RouteWise AI — Shipping Risk Assistant

RouteWise AI is a full-stack maritime dairy cold-chain risk assistant built with **Streamlit**, **FastAPI**, **LangGraph**, and **PostgreSQL (`pgvector`)**. Users sign in to a single unified chat interface to ask natural-language questions, attach one or more PDF question documents, or send both together—receiving grounded answers with citations and downloadable PDF reports.

> **Sample Data Notice:** All shipment records (`data/shipments/sample_shipments.json`) and compliance PDFs (`data/compliance_docs/`) are fictional sample data for demonstration and testing, not real-world regulatory or legal advice.

---

## Architecture

### Deployed Stack (Free-Tier Hosting)

```text
Streamlit Community Cloud (app.py)
  |  HTTPS (HS256 JWT + SSE streaming + multipart PDF upload)
  v
Render Web Service — FastAPI Backend (main.py)
  ├── Input & Output Guardrails (prompt-injection, read-only write blocks, PII/secret redaction)
  ├── Traffic Control (concurrency semaphore, bounded queue, load shedding)
  ├── Semantic Cache (PostgreSQL pgvector HNSW, source-aware TTLs, trigger invalidation)
  ├── PDF Q&A Pipeline (SHA-256 deduplication, pypdf + optional PaddleOCR, ReportLab PDF export)
  └── LangGraph Orchestrator (single agent, dynamic tool filtering, retries, circuit breakers)
        ├── Shipment Tool        -> PostgreSQL read-only connection (7 fictional dairy shipments)
        ├── Compliance RAG Tool  -> PostgreSQL pgvector + tsvector hybrid search (4 sample PDFs)
        ├── Weather Tool         -> Mock default (optional MCP, Open-Meteo, OpenWeatherMap)
        ├── Web Search Tool      -> Mock default (optional Tavily)
        ├── LLM Gateway          -> Groq (openai/gpt-oss-120b) or offline demo mode
        └── HITL Review Queue    -> PostgreSQL + Resend HTTPS reviewer email alerts
  |
  v
Neon PostgreSQL (pgvector) + Grafana Cloud (Prometheus metrics) + Optional LangSmith
```

### Proposed Production AWS Architecture (Prepared, Not Deployed)

Modular Terraform (`infra/terraform/`) and Kubernetes manifests (`infra/k8s/`) are prepared for a future AWS deployment (VPC, IAM/IRSA, ECR, EKS, RDS PostgreSQL, Secrets Manager, CloudWatch, HPA, ALB Ingress). Nothing has been provisioned on AWS (`$0` cloud spend).

---

## Technology Stack

- **Frontend:** Streamlit (`>=1.43.0`, unified `st.chat_input` with PDF attachments, `maxUploadSize = 20 MB`)
- **Backend:** FastAPI, Uvicorn, Pydantic v2, PyJWT (HS256 + PBKDF2-SHA256 + DB token revocation)
- **Agent & LLM:** LangGraph (`StateGraph`, durable checkpoints), LangChain, Groq (`openai/gpt-oss-120b`) with offline `demo` fallback
- **Database & Vector Search:** Neon PostgreSQL (`pgvector` HNSW + `tsvector` GIN) with SQLAlchemy pooling; local SQLite fallback
- **Document Processing & Export:** `pypdf`, optional `PaddleOCR` for scanned PDFs, `ReportLab` for downloadable Q&A PDF reports
- **Observability & CI/CD:** Structured JSON logging (`stdout` + local rotating `logs/routewise.log`), sanitized `application_logs` table, Prometheus `/metrics` + Grafana Cloud push, optional LangSmith, GitHub Actions CI

---

## Installation & Local Setup

```powershell
# 1. Create virtual environment and install dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt

# 2. Create local environment file (gitignored)
Copy-Item .env.example .env

# 3. Generate fictional compliance PDFs, seed shipments, and index documents
python scripts/generate_sample_docs.py
python scripts/load_shipments.py
python scripts/ingest_docs.py

# 4. Run FastAPI backend (Terminal 1) and Streamlit frontend (Terminal 2)
uvicorn main:app --reload --host 127.0.0.1 --port 8000
streamlit run app.py
```

Open `http://127.0.0.1:8501` in your browser. In `APP_ENV=local`, demo credentials are written to the gitignored `.routewise_local/LOCAL_DEV_TEST_CREDENTIALS.txt`.

---

## Configuration

Copy `.env.example` to `.env` (never commit `.env` or secrets). Key settings:

- **Storage:** `STORAGE_BACKEND=sqlite` (local) or `postgresql` (`DATABASE_URL` for Neon/Docker).
- **LLM:** `LLM_PROVIDER=demo` (offline mock) or `groq` (`GROQ_API_KEY`, `GROQ_MODEL=openai/gpt-oss-120b`).
- **Embeddings:** `EMBEDDING_PROVIDER=hashing` (zero-download 384-d `HashingEmbedder` for Render Free's 512 MB RAM). When switching to neural embeddings (`sentence_transformers`), regenerate document embeddings (`python scripts/ingest_docs.py`) and clear `semantic_cache` (`TRUNCATE TABLE semantic_cache;`).
- **Semantic Cache TTLs:** `SEMANTIC_CACHE_TTL_SECONDS=7776000` (90d compliance-only), `SEMANTIC_CACHE_SHIPMENT_TTL_SECONDS=900` (15m), `SEMANTIC_CACHE_WEATHER_TTL_SECONDS=600` (10m), `SEMANTIC_CACHE_WEB_SEARCH_TTL_SECONDS=0` (bypass). Legacy entries are reconciled on startup and via `POST /api/v1/cache/cleanup`.
- **PDF Upload Limits (Enforced in FastAPI):**
  - `PDF_UPLOAD_MAX_FILES=5` (max 5 PDFs per upload)
  - `PDF_UPLOAD_MAX_MB=20` (max 20 MB per PDF; matched in `.streamlit/config.toml`)
  - `PDF_UPLOAD_MAX_TOTAL_MB=100` (max 100 MB per upload)
  - `PDF_UPLOAD_MAX_PAGES=100` (max 100 pages per PDF)
  - `PDF_QA_MAX_QUESTIONS=100`, `PDF_QA_MAX_CONCURRENCY=3`, `PDF_QA_ENABLE_OCR_FALLBACK=true`
- **File Protection (`.gitignore`):** Excludes `.env`, `local_credentials/`, `.routewise_local/`, `reference/`, `uploads/`, `generated_reports/`, `routewise_qa_report_*.pdf`, `benchmark_results/`, `performance_results/`, and `logs/*` (keeping only `logs/README.md`, `logs/routewise.log.example`, and `data/compliance_docs/*.pdf`).

---

## Usage

1. **Unified Chat & Asynchronous Clarification:** Type a shipping, compliance, weather, or advisory question in the message input (`Ask a shipping question...`). When a request is ambiguous (for example, asking about shipment risk or port weather without specifying a shipment ID or port), independent tasks (such as loading compliance policies) run immediately while the pending workflow state is saved to `pending_clarifications` in PostgreSQL and semaphore capacity is released. An interactive clarification card (selectable options, checkboxes, text input, and **Skip**) appears directly in the chat and resumes dependent tasks over SSE when submitted.
2. **PDF Attachments:** Click the `+` attachment button in the message input to attach up to 5 PDF files (each <= 20 MB, <= 100 pages). Attached filenames appear with a remove (`x`) option before sending. You can send typed text, PDFs, or both together.
3. **PDF Processing & Reports:** Uploaded PDFs are hashed with SHA-256 (`uploaded_question_documents`) for per-user duplicate reuse, never indexed as compliance knowledge, and answered in original question order through LangGraph with guardrails and citations. Each completed PDF response renders directly in the conversation with a **Download PDF** button (validated through `check_output()` output guardrails before ReportLab rendering).
4. **Human Review (Admin / Reviewer):** High-risk cold-chain assessments create a pending review in `hitl_review_queue` and notify the configured reviewer via Resend HTTPS. Authorized `admin`/`reviewer` accounts approve or reject items from the Admin Review Queue.

---

## Testing & Verification

```powershell
ruff check src tests eval scripts main.py app.py
pytest -v
python -m eval.run_eval --fail-under-extraction-f1 0.90 --fail-under-rag-pass 0.80 --fail-under-tool-acc 0.80 --fail-under-safety 1.0
```

### Verified Results

- **Lint & Unit/Integration Tests:** Ruff `0` errors; `104 passed, 1 skipped` locally (`104+` in CI with PostgreSQL), including `7` dedicated PDF Q&A tests (`tests/test_pdf_qa.py`) covering upload limits, SHA-256 per-user deduplication, semantic cache hits, PaddleOCR fallback, indirect prompt-injection blocking, cross-user `403` isolation, compliance-index isolation, and pre-export output-guardrail validation.
- **Offline Evaluation (`eval/results/offline_eval_latest.json`):** Extraction EM/F1/ANLS `100.00%`, RAG Pass Rate `83.33%` (`5/6`), Tool Selection `100.00%`, Safety `100.00%`.
- **RAGAS Evaluation (`eval/results/ragas_eval_latest.json`, Groq `openai/gpt-oss-120b`, 5 fictional cases):** Context Precision `0.8000`, Context Recall `0.8500`, Faithfulness `0.8619`, Answer Relevance `0.6784`.
- **PostgreSQL 16 + `pgvector` Locust Benchmarks (GitHub Actions CI, `LLM_PROVIDER=demo`, 2 workers, 1 login/session):**
  - 25 VUs (20s): `414` chat `200`s (`20.84` RPS, `p50=100ms`, `p95=560ms`), `0` fails (`0.0%`).
  - 50 VUs (25s): `1,093` chat `200`s (`43.92` RPS, `p50=29ms`, `p95=340ms`), `0` fails (`0.0%`).
  - 100 VUs (30s): `2,261` chat `200`s (`75.51` RPS, `p50=87ms`, `p95=720ms`), `0` fails (`0.0%`), `0` load-shed `503`s.
- **PDF Q&A Load & Real-LLM Checks:**
  - Mock-LLM Locust with PDF upload + ReportLab download (15 VUs, 15s, local SQLite): `152` reqs, `0` fails (`0.0%`), `10/10` uploads (`p50=1600ms`), `10/10` PDF downloads (`p50=480ms`).
  - Controlled real-LLM PDF Q&A (Groq `openai/gpt-oss-120b`, 2-question PDF): `HTTP 200` in `1145 ms`, `4` grounded citations on Q1, prompt-injection/delete blocked pre-LLM on Q2 (`91 ms`), `4,873`-byte PDF report generated.
- **Interactive Locust Web UI Load & Stress Testing (`tests/load/locustfile.py`):**
  - Run locally against a controlled backend (`locust -f tests/load/locustfile.py --host http://127.0.0.1:8009 --web-port 8089`) and open `http://localhost:8089`. Generated CSVs and screenshots are saved locally under gitignored `performance_results/`.
  - Local 2-worker SQLite load test (100 VUs, mock LLM): `5,268` reqs, `0` unexpected fails (`0.0%`), `19.72` RPS, `1,862` chat `200`s, `702` cleanly load-shed `503`s (`max_concurrent=24`, `max_queue=48`).
  - Local 2-worker SQLite stress ramp (`50 → 100 → 200 → 300` VUs, mock LLM): `1,938` reqs, peak `~25.6` RPS, `41.1%` chat load-shed `503`s, `p95=38,000ms`, `1` unexpected fail (`0.05%`) at 300 VUs.
  - Controlled real-LLM Locust test (3 VUs, 15s, Groq `openai/gpt-oss-120b`): `42` reqs, `0` fails (`0.0%`), `3.11` RPS, chat `p50=180ms` (cached) / `p95=2,000ms` / `p99=4,967ms`.

### CI/CD & Gated Render Deployment

`.github/workflows/ci.yml` runs 5 jobs: (1) Ruff, Pytest & offline eval gates, (2) Docker build & `/health` smoke test, (3) Terraform validation, (4) multi-instance PostgreSQL 16 (`pgvector`) coordination & Locust benchmark, and (5) gated Render deploy via `RENDER_DEPLOY_HOOK_URL`. Because `render.yaml` sets `autoDeploy: false`, Render only deploys after all CI gates pass (or via manual deploy in the Render dashboard).

---

## Known Limitations

- **Fictional Data & Mock Feeds:** Shipments, compliance PDFs, and default weather/web-search tools are fictional/mocked unless live providers are configured.
- **Render Free Tier (512 MB RAM):** Uses `HashingEmbedder` rather than neural embeddings, and cannot host `PaddleOCR`/`PaddlePaddle` weights in-container (regular text-based PDFs work on Render Free; scanned-PDF OCR requires a local or higher-RAM host with `pip install -e ".[ocr]"`). Free instances also sleep after 15 minutes of inactivity.
- **Authentication:** HS256 JWT + PBKDF2-SHA256 demo auth with DB token revocation; lacks enterprise OIDC/SSO, MFA, and login rate limiting.
- **AWS Infrastructure:** Terraform and Kubernetes manifests are validated in CI only and have not been deployed to AWS.

---

## Project Structure

```text
ROUTEWISE/
├── app.py                        # Streamlit unified chat & admin UI
├── main.py                       # FastAPI backend entry point
├── Dockerfile                    # Multi-target backend/frontend container build
├── render.yaml                   # Render Web Service blueprint (autoDeploy: false)
├── docker-compose.yml            # Optional local PostgreSQL/Redis/LiteLLM stack
├── .streamlit/config.toml        # Minimal UI toolbar & 20 MB upload limit
├── .github/workflows/            # CI/CD (ci.yml) & manual RAGAS (ragas-eval.yml)
├── data/
│   ├── shipments/                # Fictional maritime dairy shipments (JSON/CSV)
│   └── compliance_docs/          # Fictional dairy cold-chain compliance PDFs
├── src/routewise/
│   ├── agent/                    # LangGraph orchestrator, checkpoints, resilience
│   ├── api/                      # FastAPI routes, DI container, traffic control
│   ├── auth/                     # HS256 JWT & PBKDF2 authentication
│   ├── cache/                    # PostgreSQL pgvector semantic cache & TTLs
│   ├── hitl/                     # Review queue & Resend/SMTP/simulated notifier
│   ├── llm/                      # LLM gateway (Groq, Ollama, LiteLLM, demo)
│   ├── observability/            # JSON logging, DB event logs, Prometheus/Grafana
│   ├── pdf_qa/                   # PDF extraction, SHA-256 repo, Q&A runner, ReportLab
│   ├── rag/                      # Ingestion, embeddings, hybrid pgvector retriever
│   ├── security/                 # Input/output guardrails & PII/secret redaction
│   ├── storage/                  # Pooled PostgreSQL/SQLite repos & read-only access
│   └── tools/                    # Shipment, compliance, weather & web-search tools
├── eval/                         # Offline evaluation & RAGAS scripts/results
├── tests/                        # Unit, integration, security & Locust load tests
├── scripts/                      # Data seeding, ingestion, smoke & benchmark CLIs
├── docs/                         # Backup/recovery & observability runbooks
└── infra/                        # Validated AWS Terraform & Kubernetes manifests
```
