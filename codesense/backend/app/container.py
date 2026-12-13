"""Central Dependency Injection Container initialized during FastAPI lifespan."""

from __future__ import annotations

from typing import Optional

from app.api.middleware.rate_limit import SlidingWindowRateLimiter
from app.config import Settings, get_settings
from app.db.database import DatabaseManager
from app.db.repositories import (
    AuditLogRepository,
    ChatMessageRepository,
    ChatSessionRepository,
    ChunkRepository,
    DataSourceRepository,
    DocumentRepository,
    GraphRepository,
    IngestionJobRepository,
    LongTermMemoryRepository,
    QueryMetricRepository,
    SemanticCacheRepository,
    TenantRepository,
    UserRepository,
)
from app.monitoring.metrics import MetricsRegistry
from app.monitoring.structured_logger import configure_logging, get_logger
from app.plugins.adapters.document_upload_adapter import DocumentUploadAdapter
from app.plugins.adapters.github_adapter import GitHubRepoAdapter
from app.plugins.graph_db.networkx_graph import NetworkXGraphStore
from app.plugins.keyword_search.bm25_store import BM25KeywordStore
from app.plugins.llm.basic_gateway import BasicLLMGateway
from app.plugins.llm.resilient_gateway import ResilientLLMGateway
from app.plugins.registry import PluginRegistry
from app.plugins.vector_db.pgvector_store import PgVectorStore
from app.services.audit_service import AuditService
from app.services.auth_service import AuthService
from app.services.context.context_assembler import ContextAssembler
from app.services.context.token_budget import TokenBudgetManager, TokenCounter
from app.services.evaluation.rag_evaluator import RAGEvaluator
from app.services.guardrails.citation_verifier import CitationVerifier
from app.services.guardrails.injection_detector import InjectionDetector
from app.services.guardrails.pii_secret_redactor import PIISecretRedactor
from app.services.ingestion.async_pipeline import IngestionPipeline
from app.services.ingestion.embedders import build_embedder
from app.services.ingestion.job_manager import JobManager
from app.services.memory.ltm_service import LTMService
from app.services.memory.stm_service import STMService
from app.services.rag_agent.intent_classifier import IntentClassifier
from app.services.rag_agent.orchestrator import RAGOrchestrator
from app.services.rag_agent.retrieval_planner import RetrievalPlanner
from app.services.rag_agent.sub_agents import GraphSubAgent, VectorSubAgent
from app.services.retrieval.graph_retriever import GraphRetriever
from app.services.retrieval.hybrid_retriever import HybridRetriever
from app.services.retrieval.query_rewriter import QueryRewriter
from app.services.retrieval.reranker import FlashRankReranker
from app.services.retrieval.semantic_cache import SemanticCache
from app.services.source_service import SourceService

logger = get_logger(__name__)


class Container:
    """Wires all database pools, repositories, plugins, and application services."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        configure_logging(self.settings.log_level)

        self.db = DatabaseManager(self.settings)
        self.tenant_repo = TenantRepository(self.db)
        self.user_repo = UserRepository(self.db)
        self.audit_repo = AuditLogRepository(self.db)
        self.source_repo = DataSourceRepository(self.db)
        self.document_repo = DocumentRepository(self.db)
        self.chunk_repo = ChunkRepository(self.db)
        self.job_repo = IngestionJobRepository(self.db)
        self.graph_repo = GraphRepository(self.db)
        self.semantic_cache_repo = SemanticCacheRepository(self.db)
        self.session_repo = ChatSessionRepository(self.db)
        self.message_repo = ChatMessageRepository(self.db)
        self.ltm_repo = LongTermMemoryRepository(self.db)
        self.metric_repo = QueryMetricRepository(self.db)

        self.audit_service = AuditService(self.audit_repo)
        self.auth_service = AuthService(
            settings=self.settings,
            tenant_repo=self.tenant_repo,
            user_repo=self.user_repo,
            audit_service=self.audit_service,
        )
        self.rate_limiter = SlidingWindowRateLimiter(
            max_requests=self.settings.rate_limit_requests,
            window_seconds=self.settings.rate_limit_window_seconds,
        )
        # Shared by chunk indexing (Phase 2) and the semantic cache (Phase 3)
        self.embedder = build_embedder(self.settings)
        self.metrics = MetricsRegistry()
        self.plugins = PluginRegistry()
        self.basic_llm_gateway = BasicLLMGateway(self.settings)
        self.llm_gateway = ResilientLLMGateway(self.settings, metrics=self.metrics)

        self.ingestion_pipeline = IngestionPipeline(
            settings=self.settings,
            plugins=self.plugins,
            source_repo=self.source_repo,
            document_repo=self.document_repo,
            chunk_repo=self.chunk_repo,
            semantic_cache_repo=self.semantic_cache_repo,
        )
        self.job_manager = JobManager(
            settings=self.settings,
            job_repo=self.job_repo,
            source_repo=self.source_repo,
            pipeline=self.ingestion_pipeline,
            audit_service=self.audit_service,
        )
        self.source_service = SourceService(
            source_repo=self.source_repo,
            document_repo=self.document_repo,
            chunk_repo=self.chunk_repo,
            job_repo=self.job_repo,
            semantic_cache_repo=self.semantic_cache_repo,
            plugins=self.plugins,
            job_manager=self.job_manager,
            audit_service=self.audit_service,
        )
        self.graph_retriever = GraphRetriever(self.plugins)

        # Phase 3: Retrieval, Semantic Cache, Context, Two-Tier Memory & Agentic Orchestrator
        self.reranker = FlashRankReranker(
            model_name=self.settings.reranker_model,
            enabled=self.settings.reranker_enabled,
            cache_dir=str(self.settings.storage_path / "cache"),
        )
        self.hybrid_retriever = HybridRetriever(
            plugins=self.plugins,
            reranker=self.reranker,
        )
        self.semantic_cache = SemanticCache(
            settings=self.settings,
            repo=self.semantic_cache_repo,
            embedder=self.embedder,
        )
        self.token_counter = TokenCounter()
        self.token_budget_manager = TokenBudgetManager(counter=self.token_counter)
        self.context_assembler = ContextAssembler(counter=self.token_counter)
        self.stm_service = STMService(
            settings=self.settings,
            session_repo=self.session_repo,
            message_repo=self.message_repo,
            llm_provider=self.llm_gateway,
        )
        self.ltm_service = LTMService(
            settings=self.settings,
            repo=self.ltm_repo,
        )
        self.query_rewriter = QueryRewriter(llm_provider=self.llm_gateway)
        self.intent_classifier = IntentClassifier(
            graph_retriever=self.graph_retriever,
            document_repo=self.document_repo,
            llm_provider=self.llm_gateway,
        )
        self.retrieval_planner = RetrievalPlanner(
            settings=self.settings,
            query_rewriter=self.query_rewriter,
        )
        self.vector_sub_agent = VectorSubAgent(self.hybrid_retriever)
        self.graph_sub_agent = GraphSubAgent(self.graph_retriever, self.chunk_repo)

        # Phase 4: Guardrails & Built-In RAG Evaluation Harness
        self.injection_detector = InjectionDetector(
            enabled=self.settings.guardrails_enabled,
            block_on_detect=self.settings.guardrail_block_injections,
        )
        self.pii_redactor = PIISecretRedactor(
            enabled=self.settings.guardrails_enabled,
            redact_secrets=self.settings.guardrail_redact_secrets,
            redact_pii=self.settings.guardrail_redact_pii,
        )
        self.citation_verifier = CitationVerifier()

        self.rag_orchestrator = RAGOrchestrator(
            settings=self.settings,
            plugins=self.plugins,
            source_repo=self.source_repo,
            metric_repo=self.metric_repo,
            intent_classifier=self.intent_classifier,
            retrieval_planner=self.retrieval_planner,
            vector_sub_agent=self.vector_sub_agent,
            graph_sub_agent=self.graph_sub_agent,
            semantic_cache=self.semantic_cache,
            token_budget_manager=self.token_budget_manager,
            context_assembler=self.context_assembler,
            stm_service=self.stm_service,
            ltm_service=self.ltm_service,
            injection_detector=self.injection_detector,
            pii_redactor=self.pii_redactor,
            citation_verifier=self.citation_verifier,
            audit_service=self.audit_service,
            metrics=self.metrics,
        )
        self.rag_evaluator = RAGEvaluator(
            settings=self.settings,
            orchestrator=self.rag_orchestrator,
            source_repo=self.source_repo,
            document_repo=self.document_repo,
            graph_retriever=self.graph_retriever,
            citation_verifier=self.citation_verifier,
            audit_service=self.audit_service,
        )
        self._started = False

    def startup(self) -> None:
        """Connect database, initialize PostgreSQL+pgvector schema, register plugins, and seed demo data."""
        if self._started:
            return

        self.settings.storage_path.mkdir(parents=True, exist_ok=True)
        self.db.connect()
        self.db.init_schema()

        self._register_default_plugins()
        self.job_manager.start()

        if self.settings.seed_demo_data:
            seed_info = self.auth_service.seed_demo_workspace()
            logger.info("Demo workspace ensured", extra=seed_info)

        self._started = True
        logger.info(
            "CodeSense Enterprise container initialized",
            extra={
                "db_dialect": self.db.dialect,
                "pgvector_enabled": self.db.pgvector_enabled,
                "vector_backend": self.settings.vector_backend,
                "graph_backend": self.settings.graph_backend,
                "keyword_backend": self.settings.keyword_backend,
                "embedding_provider": self.settings.embedding_provider,
                "ingestion_executor": self.settings.ingestion_executor,
            },
        )

    def _register_default_plugins(self) -> None:
        s = self.settings
        self.plugins.register(
            "vector_store",
            "pgvector",
            lambda: PgVectorStore(
                db=self.db,
                embedding_model=self.embedder.name,
                embedding_dim=s.embedding_dim,
                embed_fn=self.embedder.embed,
            ),
            set_active=(s.vector_backend == "pgvector"),
        )
        self.plugins.register(
            "keyword_search",
            "bm25",
            lambda: BM25KeywordStore(chunk_loader=self.chunk_repo.list_by_source),
            set_active=(s.keyword_backend == "bm25"),
        )
        self.plugins.register(
            "graph_store",
            "networkx",
            lambda: NetworkXGraphStore(repo=self.graph_repo),
            set_active=(s.graph_backend == "networkx"),
        )
        github = GitHubRepoAdapter(s)
        uploads = DocumentUploadAdapter(s)
        self.plugins.register("source_adapter", github.source_type, github, set_active=True)
        self.plugins.register("source_adapter", uploads.source_type, uploads)
        self.plugins.register("llm_provider", "basic", self.basic_llm_gateway)
        self.plugins.register("llm_provider", "resilient", self.llm_gateway, set_active=True)

        # Optional backends (qdrant / neo4j / pg_tsvector) are registered by their plugin modules
        # when implemented; until then fail fast with a clear message instead of at first request.
        for category, configured in (
            ("vector_store", s.vector_backend),
            ("keyword_search", s.keyword_backend),
            ("graph_store", s.graph_backend),
        ):
            self.plugins.set_active(category, configured)

    def shutdown(self) -> None:
        """Gracefully stop ingestion workers and close database pools."""
        if not self._started:
            return
        self.job_manager.shutdown()
        self.db.close()
        self._started = False
        logger.info("CodeSense Enterprise container shut down cleanly")
