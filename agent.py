"""
TokenWise Agent — the main orchestrator.
Coordinates routing decisions, local/remote execution, caching, and token tracking.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from .config.settings import AppConfig, get_config
from .router.engine import RoutingEngine, RoutingDecision, RouteTarget
from .router.classifier import TaskClassifier
from .local.client import LocalModelClient, LocalResponse
from .remote.client import RemoteModelClient, RemoteResponse
from .cache.semantic_cache import SemanticCache
from .tasks.registry import TaskRegistry

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Self-eval quality thresholds
# ---------------------------------------------------------------------------
MIN_RESPONSE_LENGTH = 20          # Below this is almost always garbage
HIGH_QUALITY_LENGTH = 100         # Above this is likely substantive

# Common failure markers from small models
LOW_QUALITY_PATTERNS: list[str] = [
    "I cannot",
    "I'm unable",
    "I am unable",
    "I don't have",
    "as an AI language model",
    "as an AI, I",
    "I apologize, but I",
    "I'm sorry, but",
    "I cannot provide",
    "I won't be able",
    "unfortunately I",
    "I don't know how",
    "it is not possible to",
]


@dataclass
class AgentResponse:
    """Unified response from the agent regardless of routing."""
    text: str
    route: str  # "local" | "remote" | "cache"
    model: str
    tokens_total: int = 0
    tokens_cost: int = 0  # Tokens that count toward score (remote only)
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    routing_decision: Optional[RoutingDecision] = None
    cache_hit: bool = False


@dataclass
class AgentStats:
    """Aggregated stats for the agent session."""
    total_tasks: int = 0
    local_calls: int = 0
    remote_calls: int = 0
    cache_hits: int = 0
    total_local_tokens: int = 0
    total_remote_tokens: int = 0
    total_scored_tokens: int = 0  # Remote tokens only
    total_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    token_budget_remaining: int = 0


class TokenWiseAgent:
    """
    Hybrid Token-Efficient Routing Agent.

    For each incoming task:
    1. Check semantic cache (0 tokens)
    2. Classify task complexity (0 tokens)
    3. Route to local AMD GPU (0 tokens) or remote Fireworks AI (costs tokens)
    4. Return response with full metadata
    """

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or get_config()
        self.router = RoutingEngine()
        self.classifier = TaskClassifier()
        self.local = LocalModelClient()
        self.remote = RemoteModelClient()
        self.cache = SemanticCache()
        self.registry = TaskRegistry()

        self._stats = AgentStats()
        self._token_budget: int = self.config.router.default_token_budget
        self._session_start: float = time.time()

    @property
    def stats(self) -> AgentStats:
        return self._stats

    @property
    def token_budget_remaining(self) -> int:
        if self._token_budget <= 0:
            return -1  # Unlimited
        return max(0, self._token_budget - self._stats.total_scored_tokens)

    def set_token_budget(self, budget: int) -> None:
        """Set a token budget for the session."""
        self._token_budget = budget
        logger.info("Token budget set to %d", budget)

    async def run(self, prompt: str, system_prompt: str = "") -> AgentResponse:
        """
        Execute a single task through the hybrid routing system.

        Args:
            prompt: The user task/prompt
            system_prompt: Optional system-level instructions

        Returns:
            AgentResponse with full metadata
        """
        t0 = time.perf_counter()
        self._stats.total_tasks += 1

        # Step 1: Generate embedding for caching and classification
        embedding = await self._get_embedding(prompt)

        # Step 2: Check semantic cache
        if self.config.cache.enabled and embedding:
            cached = self.cache.lookup(prompt, embedding)
            if cached:
                self._stats.cache_hits += 1
                elapsed = (time.perf_counter() - t0) * 1000
                logger.info("Cache hit for: %.60s...", prompt)
                return AgentResponse(
                    text=cached.response,
                    route="cache",
                    model="cache",
                    tokens_total=0,
                    tokens_cost=0,
                    latency_ms=elapsed,
                    cache_hit=True,
                )

        # Step 3: Classify task and make routing decision
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        routing = self.router.route(prompt)

        # Step 4: Execute based on routing decision
        if routing.target == RouteTarget.LOCAL:
            response = await self._execute_local(messages, routing)
        else:
            # Remote or local capacity exceeded
            response = await self._execute_remote(messages, routing)

        elapsed = (time.perf_counter() - t0) * 1000

        # Step 5: Cache the result for future use
        if (
            self.config.cache.enabled
            and embedding
            and not response.cache_hit
        ):
            self.cache.store(
                prompt=prompt,
                response=response.text,
                embedding=embedding,
                task_id=routing.task_id,
            )

        response.latency_ms = elapsed
        response.routing_decision = routing
        self._stats.total_latency_ms += elapsed

        return response

    async def _get_embedding(self, text: str) -> Optional[list[float]]:
        """Get embedding vector for a text snippet."""
        try:
            return self.classifier.encode(text)
        except Exception as e:
            logger.warning("Embedding generation failed: %s", e)
            return None

    async def _execute_local(
        self,
        messages: list[dict],
        routing: RoutingDecision,
    ) -> AgentResponse:
        """Execute task on local AMD GPU model with self-eval quality check."""
        try:
            local_resp = await self.local.chat(messages)
            self._stats.local_calls += 1
            self._stats.total_local_tokens += local_resp.tokens_total

            # ---- Self-eval accuracy check ----
            quality = self._evaluate_local_quality(
                response=local_resp.text,
                prompt=messages[-1]["content"] if messages else "",
                task_id=routing.task_id,
            )

            if quality["passed"]:
                logger.info(
                    "Local self-eval PASSED (score=%.2f, reason=%s)",
                    quality["score"], quality["reason"],
                )
                return AgentResponse(
                    text=local_resp.text,
                    route="local",
                    model=local_resp.model,
                    tokens_total=local_resp.tokens_total,
                    tokens_cost=0,  # LOCAL = ZERO SCORE
                    latency_ms=local_resp.latency_ms,
                )

            # Quality check failed — escalate to remote
            logger.warning(
                "Local self-eval FAILED (score=%.2f, reason=%s) → escalating to remote",
                quality["score"], quality["reason"],
            )
            if self.config.router.fallback_to_remote:
                return await self._execute_remote(
                    messages, routing, fallback=True
                )

            # Fallback disabled, return anyway but marked
            return AgentResponse(
                text=local_resp.text,
                route="local",
                model=local_resp.model,
                tokens_total=local_resp.tokens_total,
                tokens_cost=0,
                latency_ms=local_resp.latency_ms,
            )

        except Exception as e:
            logger.error("Local execution failed: %s", e)
            # Fallback to remote if configured
            if self.config.router.fallback_to_remote:
                logger.info("Falling back to remote model")
                return await self._execute_remote(
                    messages, routing, fallback=True
                )
            raise

    # ------------------------------------------------------------------
    # Self-eval: post-response quality check (zero tokens, local only)
    # ------------------------------------------------------------------
    def _evaluate_local_quality(
        self,
        response: str,
        prompt: str,
        task_id: str,
    ) -> dict:
        """
        Evaluate whether a local model response is accurate enough.

        Uses heuristics (zero-token cost) to catch low-quality outputs:
          - Empty/short responses
          - Refusal / "I don't know" patterns
          - Task-type-specific checks (code, math, classification)

        Returns {"passed": bool, "score": float, "reason": str}.
        """
        text = response.strip()
        score = 1.0
        reasons: list[str] = []

        # --- Check 1: Minimum length ---
        if len(text) < MIN_RESPONSE_LENGTH:
            score -= 0.60
            reasons.append(f"response too short ({len(text)} chars)")

        # --- Check 2: Refusal / failure patterns ---
        text_lower = text.lower()
        for pattern in LOW_QUALITY_PATTERNS:
            if pattern.lower() in text_lower:
                score -= 0.50
                reasons.append(f"refusal pattern: '{pattern}'")
                break  # one is enough

        # --- Check 3: Task-type-specific quality signals ---
        if task_id == "code_generation":
            has_code_block = "```" in text or "def " in text or "function " in text
            if not has_code_block:
                score -= 0.30
                reasons.append("code task missing code block")

        elif task_id == "math":
            has_numbers = any(c.isdigit() for c in text)
            if not has_numbers and len(text) < 80:
                score -= 0.30
                reasons.append("math task missing numeric output")

        elif task_id == "translation":
            # Should not echo back the original language only
            words = text.split()
            if len(words) < 2:
                score -= 0.35
                reasons.append("translation too short")

        elif task_id == "classification":
            # Should be concise but not empty
            if len(text) < 5:
                score -= 0.25
                reasons.append("classification too short")

        elif task_id == "summarization":
            # Summary should be shorter than a huge prompt, but not tiny
            if len(text) < 30:
                score -= 0.25
                reasons.append("summary too short")

        # --- Check 4: Prompt relevance (minimal word overlap) ---
        prompt_words = set(prompt.lower().split())
        response_words = set(text_lower.split())
        if prompt_words and response_words:
            overlap = prompt_words & response_words
            overlap_ratio = len(overlap) / min(len(prompt_words), 50)
            if overlap_ratio < 0.05:
                score -= 0.30
                reasons.append(f"low prompt relevance ({overlap_ratio:.2f})")

        score = max(0.0, min(1.0, score))
        passed = score >= 0.50
        reason = "; ".join(reasons) if reasons else "all checks passed"

        return {"passed": passed, "score": round(score, 3), "reason": reason}

    async def _execute_remote(
        self,
        messages: list[dict],
        routing: RoutingDecision,
        fallback: bool = False,
    ) -> AgentResponse:
        """Execute task on remote Fireworks AI model."""
        remote_resp = await self.remote.chat(messages)
        self._stats.remote_calls += 1
        self._stats.total_remote_tokens += remote_resp.tokens_total
        self._stats.total_scored_tokens += remote_resp.tokens_total
        self._stats.total_cost_usd += remote_resp.cost_usd

        route_label = "remote_fallback" if fallback else "remote"

        return AgentResponse(
            text=remote_resp.text,
            route=route_label,
            model=remote_resp.model,
            tokens_total=remote_resp.tokens_total,
            tokens_cost=remote_resp.tokens_total,
            latency_ms=remote_resp.latency_ms,
            cost_usd=remote_resp.cost_usd,
        )

    async def run_batch(
        self, prompts: list[str], system_prompt: str = ""
    ) -> list[AgentResponse]:
        """Execute multiple tasks concurrently."""
        tasks = [
            self.run(prompt, system_prompt=system_prompt)
            for prompt in prompts
        ]
        return await asyncio.gather(*tasks)

    def get_session_summary(self) -> dict:
        """Get a summary of the current session."""
        elapsed = time.time() - self._session_start
        return {
            "duration_seconds": round(elapsed, 1),
            "total_tasks": self._stats.total_tasks,
            "local_calls": self._stats.local_calls,
            "remote_calls": self._stats.remote_calls,
            "cache_hits": self._stats.cache_hits,
            "total_local_tokens": self._stats.total_local_tokens,
            "total_remote_tokens": self._stats.total_remote_tokens,
            "total_scored_tokens": self._stats.total_scored_tokens,
            "total_cost_usd": round(self._stats.total_cost_usd, 6),
            "avg_latency_ms": (
                round(self._stats.total_latency_ms / max(1, self._stats.total_tasks), 1)
            ),
            "token_budget": self._token_budget if self._token_budget > 0 else "unlimited",
            "token_budget_remaining": self.token_budget_remaining,
            "savings_rate": (
                round(
                    1.0 - self._stats.total_scored_tokens / max(1, self._stats.total_scored_tokens + self._stats.total_local_tokens),
                    3,
                )
                if (self._stats.total_local_tokens + self._stats.total_scored_tokens) > 0
                else 0.0
            ),
            "local_ratio": round(
                self._stats.local_calls / max(1, self._stats.total_tasks), 3
            ),
        }
