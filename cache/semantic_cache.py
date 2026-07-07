"""
Semantic Cache — avoids redundant remote API calls.
Uses embedding similarity to match new queries against cached responses.
All cached responses are served locally at ZERO token cost.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from ..config.settings import CacheConfig, get_config

logger = logging.getLogger(__name__)


@dataclass
class CacheEntry:
    """A single cached response entry."""
    key: str
    prompt: str
    response: str
    embedding: list[float]
    task_id: str
    created_at: float = field(default_factory=time.time)
    hit_count: int = 0

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "prompt": self.prompt,
            "response": self.response,
            "embedding": self.embedding,
            "task_id": self.task_id,
            "created_at": self.created_at,
            "hit_count": self.hit_count,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CacheEntry":
        return cls(**data)


class SemanticCache:
    """Embedding-based semantic cache for LLM responses."""

    def __init__(self, config: Optional[CacheConfig] = None):
        self.config = config or get_config().cache
        self._entries: list[CacheEntry] = []
        self._embeddings_matrix: Optional[np.ndarray] = None
        self._cache_dir = Path(self.config.cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._load()

    def _compute_key(self, prompt: str) -> str:
        """Deterministic hash key for a prompt."""
        return hashlib.sha256(prompt.encode()).hexdigest()[:16]

    def _cosine_similarity(
        self, a: list[float], b: list[float]
    ) -> float:
        """Compute cosine similarity between two vectors."""
        a_np = np.array(a)
        b_np = np.array(b)
        norm_a = np.linalg.norm(a_np)
        norm_b = np.linalg.norm(b_np)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a_np, b_np) / (norm_a * norm_b))

    def search(
        self, query_embedding: list[float], top_k: int = 3
    ) -> list[tuple[CacheEntry, float]]:
        """Find semantically similar cached entries."""
        if not self._entries:
            return []

        results = []
        for entry in self._entries:
            sim = self._cosine_similarity(query_embedding, entry.embedding)
            if sim >= self.config.similarity_threshold:
                results.append((entry, sim))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def lookup(
        self, prompt: str, embedding: list[float]
    ) -> Optional[CacheEntry]:
        """Look up a cached response by semantic similarity."""
        # First try exact key match
        key = self._compute_key(prompt)
        for entry in self._entries:
            if entry.key == key:
                entry.hit_count += 1
                logger.debug("Cache exact hit: %s", key)
                return entry

        # Then try semantic search
        results = self.search(embedding, top_k=1)
        if results:
            entry, sim = results[0]
            entry.hit_count += 1
            logger.debug("Cache semantic hit: %s (sim=%.3f)", entry.key, sim)
            return entry

        return None

    def store(
        self,
        prompt: str,
        response: str,
        embedding: list[float],
        task_id: str = "unknown",
    ) -> CacheEntry:
        """Store a new response in the cache."""
        key = self._compute_key(prompt)
        entry = CacheEntry(
            key=key,
            prompt=prompt,
            response=response,
            embedding=embedding,
            task_id=task_id,
        )
        self._entries.append(entry)

        # Evict oldest if over limit
        while len(self._entries) > self.config.max_cache_entries:
            removed = self._entries.pop(0)
            logger.debug("Cache evicted: %s", removed.key)

        self._save()
        return entry

    def _save(self) -> None:
        """Persist cache to disk."""
        cache_file = self._cache_dir / "cache.json"
        data = {
            "entries": [e.to_dict() for e in self._entries],
            "updated_at": time.time(),
        }
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    def _load(self) -> None:
        """Load cache from disk."""
        cache_file = self._cache_dir / "cache.json"
        if not cache_file.exists():
            return
        try:
            with open(cache_file, encoding="utf-8") as f:
                data = json.load(f)
            self._entries = [
                CacheEntry.from_dict(e) for e in data.get("entries", [])
            ]
            logger.info(
                "Loaded %d cache entries from %s", len(self._entries), cache_file
            )
        except Exception as e:
            logger.warning("Failed to load cache: %s", e)

    def clear(self) -> None:
        """Clear all cached entries."""
        self._entries = []
        cache_file = self._cache_dir / "cache.json"
        if cache_file.exists():
            cache_file.unlink()
        logger.info("Cache cleared")

    @property
    def stats(self) -> dict:
        total_hits = sum(e.hit_count for e in self._entries)
        return {
            "total_entries": len(self._entries),
            "total_hits": total_hits,
            "cache_dir": str(self._cache_dir),
        }
