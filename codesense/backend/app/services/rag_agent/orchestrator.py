"""
RAGOrchestrator: 3-stage Agentic RAG pipeline with semantic caching, two-tier memory (STM + LTM),
adaptive token budgeting, context assembly, input/output/citation guardrails, cost & Prometheus
telemetry, and typed SSE event streaming.

Ordered event stream:
    intent -> plan -> retrieval -> cache -> guardrail -> token* -> citations -> done
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Generator, List, Optional

from app.config import Settings
from app.db.repositories import DataSourceRepository, QueryMetricRepository
from app.monitoring.metrics import MetricsRegistry
from app.plugins.registry import PluginRegistry
from app.services.audit_service import AuditService
from app.services.context.context_assembler import ContextAssembler
from app.services.context.token_budget import TokenBudgetManager
from app.services.guardrails.citation_verifier import CitationVerifier
from app.services.guardrails.injection_detector import InjectionDetector
from app.services.guardrails.pii_secret_redactor import PIISecretRedactor
from app.services.memory.ltm_service import LTMService
from app.services.memory.stm_service import STMService
from app.services.rag_agent.intent_classifier import IntentClassifier
from app.services.rag_agent.retrieval_planner import RetrievalPlan, RetrievalPlanner, StrategyType
from app.services.rag_agent.sub_agents import GraphSubAgent, VectorSubAgent, fuse_sub_agent_results
from app.services.retrieval.semantic_cache import SemanticCache

SYSTEM_PROMPT = (
    "You are CodeSense Enterprise, an expert AI Software Architect and Code Intelligence Agent.\n"
    "Answer technical questions strictly grounded in the provided retrieved context.\n"
    "RULES:\n"
    "1. Cite exact file paths and line ranges using `[file_path:start-end]` matching the context headers.\n"
    "2. Never fabricate files, line numbers, or symbols absent from the provided context.\n"
    "3. Explain architectural relationships (callers, imports, inheritance) when graph paths are provided.\n"
    "4. Respect any stated user preferences from Long-Term Memory.\n"
)


class RAGOrchestrator:
    """Orchestrates intent routing, retrieval, caching, guardrails, context assembly, memory, and streaming."""

    def __init__(
        self,
        *,
        settings: Settings,
        plugins: PluginRegistry,
        source_repo: DataSourceRepository,
        metric_repo: QueryMetricRepository,
        intent_classifier: IntentClassifier,
        retrieval_planner: RetrievalPlanner,
        vector_sub_agent: VectorSubAgent,
        graph_sub_agent: GraphSubAgent,
        semantic_cache: SemanticCache,
        token_budget_manager: TokenBudgetManager,
        context_assembler: ContextAssembler,
        stm_service: STMService,
        ltm_service: LTMService,
        injection_detector: Optional[InjectionDetector] = None,
        pii_redactor: Optional[PIISecretRedactor] = None,
        citation_verifier: Optional[CitationVerifier] = None,
        audit_service: Optional[AuditService] = None,
        metrics: Optional[MetricsRegistry] = None,
    ):
        self.settings = settings
        self.plugins = plugins
        self.source_repo = source_repo
        self.metric_repo = metric_repo
        self.intent_classifier = intent_classifier
        self.retrieval_planner = retrieval_planner
        self.vector_sub_agent = vector_sub_agent
        self.graph_sub_agent = graph_sub_agent
        self.semantic_cache = semantic_cache
        self.budget_manager = token_budget_manager
        self.context_assembler = context_assembler
        self.stm = stm_service
        self.ltm = ltm_service

        self.injection_detector = injection_detector or InjectionDetector(
            enabled=settings.guardrails_enabled,
            block_on_detect=settings.guardrail_block_injections,
        )
        self.pii_redactor = pii_redactor or PIISecretRedactor(
            enabled=settings.guardrails_enabled,
            redact_secrets=settings.guardrail_redact_secrets,
            redact_pii=settings.guardrail_redact_pii,
        )
        self.citation_verifier = citation_verifier or CitationVerifier()
        self.audit = audit_service
        self.metrics = metrics

        # Extensible custom hooks
        self.pre_generation_hooks: List[Callable[[Dict[str, Any]], Dict[str, Any]]] = []
        self.post_generation_hooks: List[Callable[[Dict[str, Any]], Dict[str, Any]]] = []

    def stream(
        self,
        *,
        tenant_id: str,
        user_id: str,
        source_id: str,
        question: str,
        session_id: Optional[str] = None,
        top_k: Optional[int] = None,
        strategy_override: Optional[StrategyType] = None,
        bypass_cache: bool = False,
        persist_memory: bool = True,
    ) -> Generator[Dict[str, Any], None, None]:
        """Yield typed SSE event dicts: intent -> plan -> retrieval -> cache -> guardrail -> token* -> citations -> done."""
        start_time = time.perf_counter()
        llm = self.plugins.get("llm_provider")
        provider_name = llm.get_active_provider()
        model_name = (
            llm.get_active_model()
            if hasattr(llm, "get_active_model")
            else ("offline" if provider_name == "local_synthesizer" else provider_name)
        )

        # Resolve source metadata (used for LTM workspace memory)
        source = self.source_repo.get_by_id(tenant_id, source_id)
        source_name = source.name if source else None

        # Ensure or load STM session
        active_session_id = session_id
        rolling_summary = ""
        recent_messages: List[Dict[str, Any]] = []
        formatted_turns = ""
        if active_session_id:
            window = self.stm.get_window(tenant_id, user_id, active_session_id)
            if window is not None:
                rolling_summary = window.rolling_summary
                recent_messages = window.recent_messages
                formatted_turns = window.formatted_turns
        elif persist_memory:
            created = self.stm.create_session(tenant_id, user_id, source_id=source_id)
            active_session_id = created.id

        # Stage 1: Intent classification
        intent_res = self.intent_classifier.classify(tenant_id, source_id, question)
        yield {"type": "intent", "data": intent_res.as_dict()}

        # Stage 2: Retrieval planning (+ query rewriting)
        plan: RetrievalPlan = self.retrieval_planner.plan(
            question,
            intent_res,
            top_k=top_k,
            strategy_override=strategy_override,
            rolling_summary=rolling_summary,
            recent_messages=recent_messages,
        )
        yield {"type": "plan", "data": plan.as_dict()}

        # Input Guardrail: Prompt Injection Detection (runs BEFORE cache & retrieval)
        inj_res = self.injection_detector.scan(question)
        if inj_res.is_injection:
            action = "blocked" if inj_res.blocked else "flagged"
            if self.metrics is not None:
                self.metrics.record_guardrail_event("injection", action)
            if self.audit is not None:
                self.audit.record(
                    "guardrail.injection_blocked" if inj_res.blocked else "guardrail.injection_flagged",
                    tenant_id=tenant_id,
                    user_id=user_id,
                    resource_type="query",
                    resource_id=source_id,
                    status=action,
                    details={
                        "risk_score": inj_res.risk_score,
                        "matched_rules": inj_res.matched_rules,
                        "question_preview": question[:200],
                    },
                )

        if inj_res.blocked:
            yield {
                "type": "retrieval",
                "data": {
                    "vector_count": 0,
                    "graph_count": 0,
                    "fused_count": 0,
                    "skipped_due_to_guardrail": True,
                    "top_citations": [],
                },
            }
            yield {"type": "cache", "data": {"hit": False}}
            yield {
                "type": "guardrail",
                "data": {
                    "stage": "input",
                    "blocked": True,
                    "input": inj_res.as_dict(),
                },
            }
            yield {"type": "token", "data": {"token": inj_res.message}}
            yield {
                "type": "citations",
                "data": {
                    "citations": [],
                    "grounding_score": 0.0,
                    "citation_accuracy": 0.0,
                    "verified_citations": [],
                    "unverified_citations": [],
                    "redaction_count": 0,
                },
            }

            latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
            self.metric_repo.create(
                tenant_id=tenant_id,
                user_id=user_id,
                source_id=source_id,
                intent=plan.intent,
                strategy=plan.strategy,
                provider="guardrail",
                cache_hit=False,
                grounding_score=0.0,
                prompt_tokens=0,
                completion_tokens=0,
                estimated_cost_usd=0.0,
                latency_ms=latency_ms,
            )
            if self.metrics is not None:
                self.metrics.record_rag_query(
                    intent=plan.intent,
                    strategy=plan.strategy,
                    provider="guardrail",
                    cache_hit=False,
                )
            yield {
                "type": "done",
                "data": {
                    "status": "blocked",
                    "blocked": True,
                    "session_id": active_session_id,
                    "latency_ms": latency_ms,
                    "cache_hit": False,
                    "strategy": plan.strategy,
                    "intent": plan.intent,
                    "provider": "guardrail",
                    "grounding_score": 0.0,
                    "citation_accuracy": 0.0,
                    "redaction_count": 0,
                    "estimated_cost_usd": 0.0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                },
            }
            return

        # Extract LTM facts/preferences only for non-blocked inputs
        if persist_memory:
            self.ltm.extract_and_upsert(tenant_id, user_id, question, source_name=source_name)

        # Check Semantic Cache (skipped when strategy_override or bypass_cache is set)
        cache_hit = None
        if strategy_override is None and not bypass_cache:
            cache_hit = self.semantic_cache.lookup(tenant_id, source_id, plan.rewritten_query)

        if cache_hit is not None:
            cached_payload = cache_hit["payload"]
            cached_answer = str(cached_payload.get("answer") or "")
            cached_citations = list(cached_payload.get("citations") or [])
            cached_provider = str(cached_payload.get("provider") or provider_name)
            cached_grounding = float(cached_payload.get("grounding_score", 1.0 if cached_citations else 0.0))
            cached_cit_acc = float(cached_payload.get("citation_accuracy", 1.0 if cached_citations else 0.0))

            yield {
                "type": "retrieval",
                "data": {
                    "vector_count": 0,
                    "graph_count": 0,
                    "fused_count": len(cached_citations),
                    "skipped_due_to_cache": True,
                    "top_citations": cached_citations[:3],
                },
            }
            yield {
                "type": "cache",
                "data": {
                    "hit": True,
                    "cache_id": cache_hit["id"],
                    "similarity": cache_hit["similarity"],
                    "hit_count": cache_hit["hit_count"],
                },
            }
            yield {
                "type": "guardrail",
                "data": {
                    "stage": "input",
                    "blocked": False,
                    "input": inj_res.as_dict(),
                },
            }

            for tok in self._chunk_text_for_stream(cached_answer):
                yield {"type": "token", "data": {"token": tok}}

            yield {
                "type": "citations",
                "data": {
                    "citations": cached_citations,
                    "grounding_score": cached_grounding,
                    "citation_accuracy": cached_cit_acc,
                    "verified_citations": list(cached_payload.get("verified_citations") or []),
                    "unverified_citations": [],
                    "redaction_count": 0,
                },
            }

            latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
            if persist_memory and active_session_id:
                self.stm.record_turn(
                    tenant_id,
                    user_id,
                    active_session_id,
                    user_message=question,
                    assistant_message=cached_answer,
                    citations=cached_citations,
                    metadata={"cache_hit": True, "intent": plan.intent, "strategy": plan.strategy},
                    source_id=source_id,
                )
            self.metric_repo.create(
                tenant_id=tenant_id,
                user_id=user_id,
                source_id=source_id,
                intent=plan.intent,
                strategy=plan.strategy,
                provider=cached_provider,
                cache_hit=True,
                grounding_score=cached_grounding,
                prompt_tokens=0,
                completion_tokens=0,
                estimated_cost_usd=0.0,
                latency_ms=latency_ms,
            )
            if self.metrics is not None:
                self.metrics.record_rag_query(
                    intent=plan.intent,
                    strategy=plan.strategy,
                    provider=cached_provider,
                    cache_hit=True,
                )
            yield {
                "type": "done",
                "data": {
                    "status": "success",
                    "blocked": False,
                    "session_id": active_session_id,
                    "latency_ms": latency_ms,
                    "cache_hit": True,
                    "strategy": plan.strategy,
                    "intent": plan.intent,
                    "provider": cached_provider,
                    "grounding_score": cached_grounding,
                    "citation_accuracy": cached_cit_acc,
                    "redaction_count": 0,
                    "estimated_cost_usd": 0.0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                },
            }
            return

        # Stage 3: Execute Sub-Agents & Fuse
        vector_chunks: List[Dict[str, Any]] = []
        graph_chunks: List[Dict[str, Any]] = []

        if plan.strategy == "vector_only":
            vector_chunks = self.vector_sub_agent.run(tenant_id, source_id, plan)
        elif plan.strategy == "hybrid":
            vector_chunks = self.vector_sub_agent.run(tenant_id, source_id, plan)
            if plan.symbol_boost and plan.entities:
                graph_chunks = self.graph_sub_agent.run(
                    tenant_id,
                    source_id,
                    plan.rewritten_query,
                    entities=plan.entities,
                    hops=max(1, plan.graph_hops),
                    top_k=max(3, plan.top_k // 2),
                )
        elif plan.strategy == "graph_first":
            graph_chunks = self.graph_sub_agent.run(
                tenant_id,
                source_id,
                plan.rewritten_query,
                entities=plan.entities,
                hops=max(1, plan.graph_hops),
                top_k=max(plan.top_k, 8),
            )
            vector_chunks = self.vector_sub_agent.run(tenant_id, source_id, plan)
        else:  # hybrid_plus_graph
            vector_chunks = self.vector_sub_agent.run(tenant_id, source_id, plan)
            graph_chunks = self.graph_sub_agent.run(
                tenant_id,
                source_id,
                plan.rewritten_query,
                entities=plan.entities,
                hops=max(1, plan.graph_hops),
                top_k=max(plan.top_k, 8),
            )

        fused_chunks = fuse_sub_agent_results(
            vector_chunks,
            graph_chunks,
            strategy=plan.strategy,
            top_k=max(plan.top_k, 6),
        )

        # Build LTM + Graph summary + Context Assembly with Token Budget Manager
        ltm_items = self.ltm.retrieve_relevant(tenant_id, user_id, plan.rewritten_query)
        ltm_text = self.ltm.format_for_prompt(ltm_items)
        graph_paths = [
            f"- {c['graph_path']} ({c.get('metadata', {}).get('file_path', '')})"
            for c in graph_chunks
            if c.get("graph_path")
        ]
        graph_context_text = "\n".join(dict.fromkeys(graph_paths))

        fixed_usage = {
            "system": self.budget_manager.count_tokens(SYSTEM_PROMPT),
            "guardrails": 64,
            "ltm": self.budget_manager.count_tokens(ltm_text),
            "stm_summary": self.budget_manager.count_tokens(rolling_summary),
            "stm_turns": self.budget_manager.count_tokens(formatted_turns),
            "graph_context": self.budget_manager.count_tokens(graph_context_text),
        }
        allocation = self.budget_manager.allocate(model_name, actual_usage=fixed_usage)
        assembled = self.context_assembler.assemble(
            fused_chunks,
            token_budget=allocation.retrieved_chunks,
        )

        yield {
            "type": "retrieval",
            "data": {
                "vector_count": len(vector_chunks),
                "graph_count": len(graph_chunks),
                "fused_count": len(assembled.blocks),
                "skipped_due_to_cache": False,
                "top_citations": assembled.citations[:3],
            },
        }
        yield {"type": "cache", "data": {"hit": False}}
        yield {
            "type": "guardrail",
            "data": {
                "stage": "input",
                "blocked": False,
                "input": inj_res.as_dict(),
            },
        }

        user_prompt = self._build_user_prompt(
            question=question,
            rewritten_query=plan.rewritten_query if plan.was_rewritten else None,
            ltm_text=ltm_text,
            rolling_summary=rolling_summary,
            formatted_turns=formatted_turns,
            graph_context_text=graph_context_text,
            assembled_context_text=assembled.text,
        )

        # Pre-generation hooks
        hook_ctx: Dict[str, Any] = {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "source_id": source_id,
            "question": question,
            "system_prompt": SYSTEM_PROMPT,
            "user_prompt": user_prompt,
            "blocked": False,
        }
        for hook in self.pre_generation_hooks:
            hook_ctx = hook(hook_ctx)

        # Generate answer, apply PII/Secret Redaction BEFORE streaming tokens so zero secrets leak
        if hook_ctx.get("blocked"):
            raw_answer = str(hook_ctx.get("blocked_message") or "Request blocked by policy.")
        else:
            raw_answer = "".join(
                llm.stream_complete(hook_ctx["system_prompt"], hook_ctx["user_prompt"])
            ).strip()

        # Resolve actual provider, tokens, and USD cost from ResilientLLMGateway if available
        usage = llm.get_last_usage() if hasattr(llm, "get_last_usage") else None
        actual_provider = usage.provider if usage is not None else provider_name
        prompt_tokens = (
            usage.prompt_tokens
            if usage is not None
            else self.budget_manager.count_tokens(hook_ctx["system_prompt"] + "\n" + hook_ctx["user_prompt"])
        )
        estimated_cost = usage.estimated_cost_usd if usage is not None else 0.0

        # Output Guardrail: PII & Secret Redaction
        redaction_res = self.pii_redactor.redact(raw_answer)
        safe_answer = redaction_res.redacted_text
        if redaction_res.was_redacted:
            if self.metrics is not None:
                self.metrics.record_guardrail_event("pii_secret", "redacted")
            if self.audit is not None:
                self.audit.record(
                    "guardrail.pii_redacted",
                    tenant_id=tenant_id,
                    user_id=user_id,
                    resource_type="query",
                    resource_id=source_id,
                    status="redacted",
                    details=redaction_res.as_dict(),
                )

        # Stream redacted tokens to client
        for tok in self._chunk_text_for_stream(safe_answer):
            yield {"type": "token", "data": {"token": tok}}

        # Citation Verification & Groundedness Scoring
        cit_check = self.citation_verifier.verify(safe_answer, assembled.citations)
        if self.metrics is not None:
            cit_action = "verified" if not cit_check.unverified_citations else "unverified_found"
            self.metrics.record_guardrail_event("citation", cit_action)

        # Post-generation hooks
        post_ctx: Dict[str, Any] = {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "source_id": source_id,
            "answer": safe_answer,
            "citations": assembled.citations,
            "blocked": bool(hook_ctx.get("blocked")),
            "grounded": bool(assembled.citations)
            and bool(safe_answer)
            and not cit_check.unverified_citations,
            "grounding_score": cit_check.grounding_score,
        }
        for hook in self.post_generation_hooks:
            post_ctx = hook(post_ctx)

        final_answer = str(post_ctx["answer"])
        final_citations = list(post_ctx["citations"])
        completion_tokens = (
            usage.completion_tokens
            if usage is not None
            else self.budget_manager.count_tokens(final_answer)
        )

        yield {
            "type": "citations",
            "data": {
                "citations": final_citations,
                "grounding_score": cit_check.grounding_score,
                "citation_accuracy": cit_check.citation_accuracy,
                "verified_citations": cit_check.verified_citations,
                "unverified_citations": cit_check.unverified_citations,
                "redaction_count": redaction_res.total_redactions,
                "redactions": [f.as_dict() for f in redaction_res.findings],
            },
        }

        # Populate semantic cache ONLY when grounded, non-blocked, and not bypass_cache
        if not bypass_cache:
            self.semantic_cache.store(
                tenant_id=tenant_id,
                source_id=source_id,
                query=plan.rewritten_query,
                response_payload={
                    "answer": final_answer,
                    "citations": final_citations,
                    "provider": actual_provider,
                    "intent": plan.intent,
                    "strategy": plan.strategy,
                    "grounding_score": cit_check.grounding_score,
                    "citation_accuracy": cit_check.citation_accuracy,
                    "verified_citations": cit_check.verified_citations,
                },
                grounded=bool(post_ctx.get("grounded")),
                blocked=bool(post_ctx.get("blocked")),
            )

        # Persist conversation turn & telemetry
        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        if persist_memory and active_session_id:
            self.stm.record_turn(
                tenant_id,
                user_id,
                active_session_id,
                user_message=question,
                assistant_message=final_answer,
                citations=final_citations,
                metadata={
                    "cache_hit": False,
                    "intent": plan.intent,
                    "strategy": plan.strategy,
                    "provider": actual_provider,
                    "grounding_score": cit_check.grounding_score,
                    "redaction_count": redaction_res.total_redactions,
                },
                source_id=source_id,
            )

        self.metric_repo.create(
            tenant_id=tenant_id,
            user_id=user_id,
            source_id=source_id,
            intent=plan.intent,
            strategy=plan.strategy,
            provider=actual_provider,
            cache_hit=False,
            grounding_score=cit_check.grounding_score,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=estimated_cost,
            latency_ms=latency_ms,
        )
        if self.metrics is not None:
            self.metrics.record_rag_query(
                intent=plan.intent,
                strategy=plan.strategy,
                provider=actual_provider,
                cache_hit=False,
            )

        yield {
            "type": "done",
            "data": {
                "status": "success",
                "blocked": bool(post_ctx.get("blocked")),
                "session_id": active_session_id,
                "latency_ms": latency_ms,
                "cache_hit": False,
                "strategy": plan.strategy,
                "intent": plan.intent,
                "provider": actual_provider,
                "grounding_score": cit_check.grounding_score,
                "citation_accuracy": cit_check.citation_accuracy,
                "redaction_count": redaction_res.total_redactions,
                "estimated_cost_usd": estimated_cost,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    def query(
        self,
        *,
        tenant_id: str,
        user_id: str,
        source_id: str,
        question: str,
        session_id: Optional[str] = None,
        top_k: Optional[int] = None,
        strategy_override: Optional[StrategyType] = None,
        bypass_cache: bool = False,
        persist_memory: bool = True,
    ) -> Dict[str, Any]:
        """Synchronous convenience wrapper around `stream(...)`."""
        tokens: List[str] = []
        citations: List[Dict[str, Any]] = []
        trace: Dict[str, Any] = {}
        done_meta: Dict[str, Any] = {}

        for event in self.stream(
            tenant_id=tenant_id,
            user_id=user_id,
            source_id=source_id,
            question=question,
            session_id=session_id,
            top_k=top_k,
            strategy_override=strategy_override,
            bypass_cache=bypass_cache,
            persist_memory=persist_memory,
        ):
            etype = event["type"]
            data = event["data"]
            if etype == "token":
                tokens.append(data["token"])
            elif etype == "citations":
                citations = data["citations"]
                trace["citation_verification"] = {
                    "grounding_score": data.get("grounding_score"),
                    "citation_accuracy": data.get("citation_accuracy"),
                    "verified_citations": data.get("verified_citations", []),
                    "unverified_citations": data.get("unverified_citations", []),
                    "redaction_count": data.get("redaction_count", 0),
                }
            elif etype == "done":
                done_meta = data
            else:
                trace[etype] = data

        return {
            "answer": "".join(tokens).strip(),
            "citations": citations,
            "trace": trace,
            "session_id": done_meta.get("session_id"),
            "intent": done_meta.get("intent"),
            "strategy": done_meta.get("strategy"),
            "provider": done_meta.get("provider"),
            "cache_hit": bool(done_meta.get("cache_hit", False)),
            "blocked": bool(done_meta.get("blocked", False)),
            "grounding_score": done_meta.get("grounding_score"),
            "citation_accuracy": done_meta.get("citation_accuracy"),
            "redaction_count": int(done_meta.get("redaction_count", 0)),
            "estimated_cost_usd": float(done_meta.get("estimated_cost_usd", 0.0)),
            "latency_ms": float(done_meta.get("latency_ms", 0.0)),
            "prompt_tokens": int(done_meta.get("prompt_tokens", 0)),
            "completion_tokens": int(done_meta.get("completion_tokens", 0)),
            "total_tokens": int(done_meta.get("total_tokens", 0)),
        }

    @staticmethod
    def _build_user_prompt(
        *,
        question: str,
        rewritten_query: Optional[str],
        ltm_text: str,
        rolling_summary: str,
        formatted_turns: str,
        graph_context_text: str,
        assembled_context_text: str,
    ) -> str:
        sections: List[str] = []
        if ltm_text:
            sections.append(f"### User Preferences & Long-Term Memory\n{ltm_text}")
        if rolling_summary:
            sections.append(f"### Conversation Summary\n{rolling_summary}")
        if formatted_turns:
            sections.append(f"### Recent Conversation Turns\n{formatted_turns}")
        if graph_context_text:
            sections.append(f"### Knowledge Graph Relationships\n{graph_context_text}")
        if assembled_context_text:
            sections.append(f"### Retrieved Source Context\n{assembled_context_text}")
        else:
            sections.append("### Retrieved Source Context\nNo matching chunks found.")

        q_block = f"### User Question\n{question}"
        if rewritten_query:
            q_block += f"\n(Standalone query: {rewritten_query})"
        sections.append(q_block)
        return "\n\n".join(sections)

    @staticmethod
    def _chunk_text_for_stream(text: str, words_per_chunk: int = 6) -> List[str]:
        if not text:
            return []
        words = text.split(" ")
        chunks = []
        for i in range(0, len(words), words_per_chunk):
            part = " ".join(words[i : i + words_per_chunk])
            chunks.append(part + (" " if i + words_per_chunk < len(words) else ""))
        return chunks
