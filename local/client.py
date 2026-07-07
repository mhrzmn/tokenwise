"""
Local model client  talks to vLLM server on AMD MI300X GPU.
All token usage here counts as ZERO toward the hackathon score.
Supports: Chat completions, embedding generation, batch processing.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional

import httpx
from openai import AsyncOpenAI

from ..config.settings import LocalModelConfig, get_config

logger = logging.getLogger(__name__)


@dataclass
class LocalResponse:
    """Response from the local model with metadata."""
    text: str
    model: str
    tokens_prompt: int = 0
    tokens_completion: int = 0
    tokens_total: int = 0
    latency_ms: float = 0.0
    finish_reason: str = "stop"
    raw_response: Any = None


class LocalModelClient:
    """Async client for local vLLM-served models on AMD GPU."""

    def __init__(self, config: Optional[LocalModelConfig] = None):
        self.config = config or get_config().local
        self._client: Optional[AsyncOpenAI] = None
        self._health_ok: bool = False
        self._total_requests: int = 0
        self._total_local_tokens: int = 0

    @property
    def client(self) -> AsyncOpenAI:
        if self._client is None:
            self._client = AsyncOpenAI(
                base_url=self.config.base_url,
                api_key="not-needed",
                timeout=httpx.Timeout(120.0, connect=10.0),
                max_retries=2,
            )
        return self._client

    async def health_check(self) -> bool:
        """Check if the vLLM server is healthy and ready."""
        try:
            async with httpx.AsyncClient() as c:
                resp = await c.get(
                    f"http://{self.config.host}:{self.config.port}/health",
                    timeout=5.0,
                )
                self._health_ok = resp.status_code == 200
                return self._health_ok
        except Exception:
            self._health_ok = False
            return False

    async def chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        stop: Optional[list[str]] = None,
    ) -> LocalResponse:
        """Send a chat completion request to the local model."""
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
                extra_body={"skip_special_tokens": False},
            )
        except Exception as e:
            logger.error("Local model chat failed: %s", e)
            raise

        elapsed = (time.perf_counter() - t0) * 1000
        choice = completion.choices[0]

        prompt_tokens = getattr(completion.usage, "prompt_tokens", 0) if completion.usage else 0
        completion_tokens = getattr(completion.usage, "completion_tokens", 0) if completion.usage else 0
        total_tokens = prompt_tokens + completion_tokens
        self._total_local_tokens += total_tokens

        return LocalResponse(
            text=choice.message.content or "",
            model=self.config.model_name,
            tokens_prompt=prompt_tokens,
            tokens_completion=completion_tokens,
            tokens_total=total_tokens,
            latency_ms=elapsed,
            finish_reason=choice.finish_reason or "stop",
            raw_response=completion,
        )

    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> AsyncIterator[str]:
        """Stream chat completion from the local model."""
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
            logger.error("Local model stream failed: %s", e)
            raise

    async def generate_embedding(self, text: str) -> list[float]:
        """Generate embedding vector using the local model."""
        try:
            resp = await self.client.embeddings.create(
                model=self.config.model_name,
                input=text,
            )
            return resp.data[0].embedding
        except Exception:
            # Fallback: vLLM may not support embeddings with all models
            raise NotImplementedError(
                "Embeddings not supported by current local model"
            )

    async def batch_chat(
        self,
        batch_messages: list[list[dict[str, str]]],
        max_tokens: Optional[int] = None,
    ) -> list[LocalResponse]:
        """Process multiple chat requests concurrently."""
        tasks = [
            self.chat(msgs, max_tokens=max_tokens)
            for msgs in batch_messages
        ]
        return await asyncio.gather(*tasks, return_exceptions=False)

    @property
    def stats(self) -> dict:
        return {
            "total_requests": self._total_requests,
            "total_local_tokens": self._total_local_tokens,
            "total_local_tokens_cost": 0,  # Always 0 for scoring
            "healthy": self._health_ok,
        }
