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
        """Execute task on local AMD GPU model."""
        try:
            local_resp = await self.local.chat(messages)
            self._stats.local_calls += 1
            self._stats.total_local_tokens += local_resp.tokens_total

            return AgentResponse(
                text=local_resp.text,
                route="local",
                model=local_resp.model,
                tokens_total=local_resp.tokens_total,
                tokens_cost=0,  # LOCAL = ZERO SCORE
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
