"""
Remote model client  Fireworks AI API integration.
Every call here costs tokens toward the hackathon score.
Includes: Chat completions, token counting, cost tracking, streaming.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional

import httpx
from openai import AsyncOpenAI

from ..config.settings import RemoteModelConfig, get_config

logger = logging.getLogger(__name__)


@dataclass
class RemoteResponse:
    """Response from the remote model with cost metadata."""
    text: str
    model: str
    tokens_prompt: int = 0
    tokens_completion: int = 0
    tokens_total: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    finish_reason: str = "stop"
    raw_response: Any = None


class RemoteModelClient:
    """Async client for Fireworks AI remote models."""

    def __init__(self, config: Optional[RemoteModelConfig] = None):
        self.config = config or get_config().remote
        self._client: Optional[AsyncOpenAI] = None
        self._total_requests: int = 0
        self._total_remote_tokens: int = 0
        self._total_cost_usd: float = 0.0

    @property
    def client(self) -> AsyncOpenAI:
        if self._client is None:
            if not self.config.api_key:
                raise ValueError(
                    "FIREWORKS_API_KEY environment variable is required "
                    "for remote model access"
                )
            self._client = AsyncOpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key,
                timeout=httpx.Timeout(180.0, connect=15.0),
                max_retries=2,
            )
        return self._client

    def _estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Estimate USD cost based on Fireworks pricing."""
        input_cost = (prompt_tokens / 1_000_000) * self.config.input_cost_per_mtok
        output_cost = (completion_tokens / 1_000_000) * self.config.output_cost_per_mtok
        return round(input_cost + output_cost, 6)

    async def chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        stop: Optional[list[str]] = None,
    ) -> RemoteResponse:
        """Send a chat completion to Fireworks AI. COSTS TOKENS."""
        t0 = time.perf_counter()
        self._total_requests += 1

        try:
            completion = await self.client.chat.completions.create(
                model=self.config.model_name,
                messages=messages,
                max_tokens=max_tokens or self.config.max_tokens,
                temperature=temperature if temperature is not None else self.config.temperature,
                top_p=top_p if top_p is not None else self.config.top_p,
                stop=stop,
            )
        except Exception as e:
            logger.error("Remote model chat failed: %s", e)
            raise

        elapsed = (time.perf_counter() - t0) * 1000
        choice = completion.choices[0]

        prompt_tokens = getattr(completion.usage, "prompt_tokens", 0) if completion.usage else 0
        completion_tokens = getattr(completion.usage, "completion_tokens", 0) if completion.usage else 0
        total_tokens = prompt_tokens + completion_tokens
        cost = self._estimate_cost(prompt_tokens, completion_tokens)

        self._total_remote_tokens += total_tokens
        self._total_cost_usd += cost

        return RemoteResponse(
            text=choice.message.content or "",
            model=self.config.model_name,
            tokens_prompt=prompt_tokens,
            tokens_completion=completion_tokens,
            tokens_total=total_tokens,
            latency_ms=elapsed,
            cost_usd=cost,
            finish_reason=choice.finish_reason or "stop",
            raw_response=completion,
        )

    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> AsyncIterator[str]:
        """Stream chat completion from Fireworks AI. COSTS TOKENS."""
        try:
            stream = await self.client.chat.completions.create(
                model=self.config.model_name,
                messages=messages,
                max_tokens=max_tokens or self.config.max_tokens,
                temperature=temperature if temperature is not None else self.config.temperature,
                stream=True,
            )
            async for chunk in stream:
                delta = chunk.choices[0].delta
                if delta.content:
                    yield delta.content
        except Exception as e:
            logger.error("Remote model stream failed: %s", e)
            raise

    async def batch_chat(
        self,
        batch_messages: list[list[dict[str, str]]],
        max_tokens: Optional[int] = None,
    ) -> list[RemoteResponse]:
        """Process multiple remote chat requests concurrently."""
        tasks = [
            self.chat(msgs, max_tokens=max_tokens)
            for msgs in batch_messages
        ]
        return await asyncio.gather(*tasks, return_exceptions=False)

    def count_tokens_estimate(self, text: str) -> int:
        """Rough token count estimate (4 chars per token)."""
        return max(1, len(text) // 4)

    def estimate_chat_tokens(
        self, messages: list[dict[str, str]], expected_output_tokens: int = 256
    ) -> dict:
        """Estimate token usage before making an actual API call."""
        prompt_text = "".join(m.get("content", "") for m in messages)
        prompt_tokens = self.count_tokens_estimate(prompt_text)
        return {
            "estimated_prompt_tokens": prompt_tokens,
            "estimated_completion_tokens": expected_output_tokens,
            "estimated_total": prompt_tokens + expected_output_tokens,
            "estimated_cost": self._estimate_cost(
                prompt_tokens, expected_output_tokens
            ),
        }

    @property
    def stats(self) -> dict:
        return {
            "total_requests": self._total_requests,
            "total_remote_tokens": self._total_remote_tokens,
            "total_cost_usd": round(self._total_cost_usd, 6),
        }
