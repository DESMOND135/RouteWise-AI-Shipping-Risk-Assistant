"""Application dependency container wiring storage, RAG, cache, tools, and orchestrator."""

from __future__ import annotations

from dataclasses import dataclass

from routewise.agent.checkpointer import CheckpointerManager
from routewise.agent.clarification import ClarificationRepository
from routewise.agent.orchestrator import RouteWiseOrchestrator
from routewise.agent.resilience import CircuitBreakerRegistry
from routewise.api.traffic import TrafficController
from routewise.auth.local_auth import LocalAuthService
from routewise.cache.semantic_cache import SemanticCache
from routewise.config import Settings, get_settings
from routewise.hitl.review_queue import HitlReviewQueue
from routewise.llm.gateway import LLMGateway
from routewise.observability.event_logger import ApplicationEventLogger
from routewise.observability.logging_config import configure_logging, get_logger
from routewise.observability.metrics import GrafanaCloudMetricsPusher
from routewise.observability.tracing import configure_langsmith
from routewise.pdf_qa.processor import PdfQaProcessor
from routewise.pdf_qa.repository import PdfQaRepository
from routewise.rag.embeddings import BaseEmbedder, build_embedder
from routewise.rag.ingestion import (
    ingest_compliance_documents,
    sync_compliance_document_versions,
)
from routewise.rag.retriever import ComplianceRetriever
from routewise.rag.vector_store import DocumentStore, build_document_store
from routewise.storage.conversation_repo import ConversationRepository
from routewise.storage.database import DatabaseManager
from routewise.storage.shipment_repo import ShipmentRepository
from routewise.tools.compliance_tool import ComplianceRAGTool
from routewise.tools.shipment_tool import ShipmentTool
from routewise.tools.weather_tool import WeatherTool
from routewise.tools.web_search_tool import WebSearchTool

logger = get_logger("routewise.api.dependencies")


@dataclass
class AppContainer:
    settings: Settings
    db: DatabaseManager
    shipment_repo: ShipmentRepository
    conversation_repo: ConversationRepository
    embedder: BaseEmbedder
    doc_store: DocumentStore
    retriever: ComplianceRetriever
    semantic_cache: SemanticCache
    hitl_queue: HitlReviewQueue
    auth_service: LocalAuthService
    llm_gateway: LLMGateway
    orchestrator: RouteWiseOrchestrator
    langsmith_enabled: bool
    metrics_pusher: GrafanaCloudMetricsPusher
    event_logger: ApplicationEventLogger
    checkpointer: CheckpointerManager
    circuit_breakers: CircuitBreakerRegistry
    traffic_controller: TrafficController
    pdf_qa_repo: PdfQaRepository
    pdf_qa_processor: PdfQaProcessor
    clarification_repo: ClarificationRepository


def build_container(settings: Settings | None = None, auto_bootstrap: bool = True) -> AppContainer:
    cfg = settings or get_settings()
    configure_logging(
        level=cfg.log_level,
        log_to_file=cfg.effective_log_to_file(),
        log_file_path=cfg.resolved_log_file_path(),
        max_bytes=cfg.log_file_max_bytes,
        backup_count=cfg.log_file_backup_count,
    )
    langsmith_enabled = configure_langsmith(cfg)

    db = DatabaseManager(cfg)
    db.init_schema()
    event_logger = ApplicationEventLogger(db=db, settings=cfg)
    shipment_repo = ShipmentRepository(db)
    conversation_repo = ConversationRepository(db)

    # Auto-seed fictional shipments on first local run if shipments table is empty
    if auto_bootstrap:
        ok, details = db.health_check()
        if ok and "shipments_loaded=0" in details and cfg.sample_shipments_path.exists():
            logger.info("Bootstrapping empty database with fictional sample shipments...")
            shipment_repo.seed_from_json(cfg.sample_shipments_path)

    embedder = build_embedder(cfg)
    doc_store = build_document_store(cfg, db=db)
    semantic_cache = SemanticCache(embedder=embedder, settings=cfg, db=db)
    checkpointer = CheckpointerManager(cfg)
    circuit_breakers = CircuitBreakerRegistry(
        failure_threshold=cfg.circuit_breaker_failure_threshold,
        cooldown_seconds=cfg.circuit_breaker_cooldown_seconds,
    )
    traffic_controller = TrafficController(cfg, db=db)

    # Auto-ingest fictional compliance PDFs on first run, or re-ingest & invalidate
    # cached compliance answers whenever PDF SHA-256 digests change on disk.
    if auto_bootstrap:
        if doc_store.count() == 0:
            if not list(cfg.compliance_docs_dir.glob("*.pdf")):
                try:
                    from scripts.generate_sample_docs import generate_all_sample_docs

                    generate_all_sample_docs(cfg.compliance_docs_dir)
                except Exception as exc:
                    logger.warning("Could not auto-generate sample PDFs: %s", exc)
            if list(cfg.compliance_docs_dir.glob("*.pdf")):
                logger.info("Bootstrapping empty vector store with fictional compliance PDFs...")
                ingest_compliance_documents(
                    cfg.compliance_docs_dir,
                    embedder,
                    doc_store,
                    cfg,
                    db=db,
                    semantic_cache=semantic_cache,
                )
        elif list(cfg.compliance_docs_dir.glob("*.pdf")):
            changed_docs, _ = sync_compliance_document_versions(
                cfg.compliance_docs_dir, db, semantic_cache
            )
            if changed_docs:
                logger.info(
                    "Re-indexing vector store after compliance PDF updates (%s)...",
                    changed_docs,
                )
                ingest_compliance_documents(cfg.compliance_docs_dir, embedder, doc_store, cfg)

    retriever = ComplianceRetriever(embedder=embedder, store=doc_store, settings=cfg)
    hitl_queue = HitlReviewQueue(db=db, settings=cfg, event_logger=event_logger)
    auth_service = LocalAuthService(db=db, settings=cfg, event_logger=event_logger)
    auth_service.ensure_local_dev_users()
    llm_gateway = LLMGateway(
        settings=cfg,
        circuit_breaker=circuit_breakers.get("llm_gateway"),
    )

    clarification_repo = ClarificationRepository(db=db)
    orchestrator = RouteWiseOrchestrator(
        settings=cfg,
        shipment_tool=ShipmentTool(shipment_repo),
        compliance_tool=ComplianceRAGTool(retriever),
        weather_tool=WeatherTool(cfg),
        web_search_tool=WebSearchTool(cfg),
        conversation_repo=conversation_repo,
        semantic_cache=semantic_cache,
        hitl_queue=hitl_queue,
        llm_gateway=llm_gateway,
        event_logger=event_logger,
        checkpointer=checkpointer,
        circuit_breakers=circuit_breakers,
        clarification_repo=clarification_repo,
    )

    metrics_pusher = GrafanaCloudMetricsPusher(cfg)
    pdf_qa_repo = PdfQaRepository(db=db)
    pdf_qa_processor = PdfQaProcessor(
        settings=cfg,
        orchestrator=orchestrator,
        repository=pdf_qa_repo,
    )

    return AppContainer(
        settings=cfg,
        db=db,
        shipment_repo=shipment_repo,
        conversation_repo=conversation_repo,
        embedder=embedder,
        doc_store=doc_store,
        retriever=retriever,
        semantic_cache=semantic_cache,
        hitl_queue=hitl_queue,
        auth_service=auth_service,
        llm_gateway=llm_gateway,
        orchestrator=orchestrator,
        langsmith_enabled=langsmith_enabled,
        metrics_pusher=metrics_pusher,
        event_logger=event_logger,
        checkpointer=checkpointer,
        circuit_breakers=circuit_breakers,
        traffic_controller=traffic_controller,
        pdf_qa_repo=pdf_qa_repo,
        pdf_qa_processor=pdf_qa_processor,
        clarification_repo=clarification_repo,
    )
