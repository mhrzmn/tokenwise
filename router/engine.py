"""
Routing Decision Engine — the brain of TokenWise.

Decides in real-time whether each incoming task should be handled by:
  - Local model on AMD GPU   (0 tokens)
  - Remote model via Fireworks (counted tokens)

Uses a lightweight embedding-based classifier + rule-based heuristics
to estimate task complexity and model confidence before routing.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from ..config import get_config
from .classifier import TaskClassifier, TaskFeatures
from ..utils.token_counter import TokenBudget

logger = logging.getLogger(__name__)


class RouteTarget(Enum):
    LOCAL = "local"
    REMOTE = "remote"


@dataclass
class RoutingDecision:
    """The result of a routing decision."""

    target: RouteTarget
    confidence: float
    reasoning: str
    estimated_local_tokens: int = 0
    estimated_remote_tokens: int = 0
    complexity_score: float = 0.0
    task_id: str = "general"
    features: Optional[TaskFeatures] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_local(self) -> bool:
        return self.target == RouteTarget.LOCAL

    def to_dict(self) -> dict:
        return {
            "target": self.target.value,
            "confidence": round(self.confidence, 3),
            "reasoning": self.reasoning,
            "estimated_local_tokens": self.estimated_local_tokens,
            "estimated_remote_tokens": self.estimated_remote_tokens,
            "complexity_score": round(self.complexity_score, 3),
            "metadata": self.metadata,
        }


class RoutingEngine:
    """
    Core routing engine that decides local vs. remote execution.

    Decision factors (weighted):
      1. Task complexity (40%) — simple tasks go local
      2. Model confidence (35%) — how well local can handle this
      3. Token budget   (25%) — remaining budget awareness
    """

    def __init__(self) -> None:
        cfg = get_config()
        self._router_cfg = cfg.router
        self._classifier = TaskClassifier(
            embedding_model=self._router_cfg.embedding_model
        )
        self._budget = TokenBudget(
            max_tokens=self._router_cfg.default_token_budget
        )
        self._decision_history: list[RoutingDecision] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def route(self, task: str, task_type: str = "general") -> RoutingDecision:
        """
        Decide where to route *task*.

        Returns a RoutingDecision with target + confidence + reasoning.
        """
        # 1. Extract features from the task
        features = self._classifier.classify(task, task_type)

        # 2. Compute scores
        complexity_score = self._score_complexity(features)
        confidence_score = self._score_confidence(features)
        budget_factor = self._score_budget()

        # 3. Weighted decision
        weighted = (
            complexity_score * self._router_cfg.complexity_weight
            + confidence_score * self._router_cfg.confidence_weight
            + budget_factor * self._router_cfg.token_budget_weight
        )

        # 4. Determine target
        if weighted >= self._router_cfg.local_confidence_threshold:
            target = RouteTarget.LOCAL
            reasoning = self._build_reasoning(
                target, weighted, features, "Local model confidence sufficient"
            )
        else:
            target = RouteTarget.REMOTE
            reasoning = self._build_reasoning(
                target, weighted, features, "Escalating to remote for accuracy"
            )

        # 5. Estimate tokens
        est_local_tokens = self._estimate_local_tokens(features)
        est_remote_tokens = self._estimate_remote_tokens(features)

        decision = RoutingDecision(
            target=target,
            confidence=round(weighted, 4),
            reasoning=reasoning,
            estimated_local_tokens=est_local_tokens,
            estimated_remote_tokens=est_remote_tokens,
            complexity_score=round(complexity_score, 4),
            task_id=features.task_type,
            features=features,
            metadata={
                "complexity_raw": round(complexity_score, 4),
                "confidence_raw": round(confidence_score, 4),
                "budget_factor": round(budget_factor, 4),
                "remaining_budget": self._budget.remaining,
                "task_type": task_type,
                "input_length": features.input_length,
            },
        )

        self._decision_history.append(decision)
        logger.info("Routing → %s (confidence=%.3f)", target.value, weighted)
        return decision

    def set_token_budget(self, max_tokens: int) -> None:
        """Set a token budget for the evaluation session."""
        self._budget = TokenBudget(max_tokens=max_tokens)

    def record_usage(self, remote_tokens_used: int) -> None:
        """Record remote token usage after an API call."""
        self._budget.spend(remote_tokens_used)

    @property
    def remaining_budget(self) -> int:
        return self._budget.remaining

    @property
    def decision_history(self) -> list[dict]:
        return [d.to_dict() for d in self._decision_history]

    # ------------------------------------------------------------------
    # Scoring helpers
    # ------------------------------------------------------------------

    def _score_complexity(self, features: TaskFeatures) -> float:
        """
        Higher score = simpler task (prefer local).

        Some factors:
          - Short inputs are simpler
          - Known task types are simpler
          - Low ambiguity is simpler
        """
        score = 1.0  # start optimistic

        # Length penalty (longer → more complex)
        if features.input_length > 2000:
            score -= 0.30
        elif features.input_length > 1000:
            score -= 0.15

        # Task type complexity
        complex_types = {
            "code_generation", "multi_step", "reasoning",
            "math", "translation", "creative_writing",
        }
        if features.task_type in complex_types:
            score -= 0.25

        # Ambiguity penalty
        if features.ambiguity > 0.6:
            score -= 0.20

        # Known pattern bonus (similar to previously routed tasks)
        if features.similarity_to_known > 0.8:
            score += 0.15

        return max(0.0, min(1.0, score))

    def _score_confidence(self, features: TaskFeatures) -> float:
        """
        How confident we are that the local model will handle this well.
        Higher = more confident in local.
        """
        score = 0.7  # base confidence in local

        # Unknown domain penalty
        if not features.domain_known:
            score -= 0.30

        # Multi-step tasks are harder for local
        if features.is_multi_step:
            score -= 0.15

        # Code generation confidence
        if features.task_type == "code_generation":
            if features.input_length > 1500:
                score -= 0.25
            else:
                score -= 0.05

        # Reasoning / chain-of-thought tasks
        if features.task_type in ("reasoning", "math"):
            score -= 0.20

        # Similarity bonus — we've seen this before
        score += features.similarity_to_known * 0.20

        return max(0.0, min(1.0, score))

    def _score_budget(self) -> float:
        """
        Budget awareness: lower remaining budget → prefer local.
        Returns a factor 0..1 where higher = prefer local.
        """
        if self._budget.is_unlimited:
            return 0.5  # neutral

        remaining = self._budget.remaining
        total = self._budget.max_tokens

        if total == 0:
            return 0.5

        ratio = remaining / total

        if ratio < 0.1:  # almost out
            return 1.0  # force local
        elif ratio < 0.3:
            return 0.85
        elif ratio < 0.5:
            return 0.70
        else:
            return 0.50

    def _estimate_local_tokens(self, features: TaskFeatures) -> int:
        """Rough estimate of tokens the local model would consume."""
        input_tokens = features.input_length
        output_estimate = min(input_tokens * 1.5, 1024)
        return int(input_tokens + output_estimate)

    def _estimate_remote_tokens(self, features: TaskFeatures) -> int:
        """Rough estimate of tokens the remote model would consume."""
        input_tokens = features.input_length
        # Remote models tend to produce more verbose output
        output_estimate = min(input_tokens * 2.0, 4096)
        return int(input_tokens + output_estimate)

    def _build_reasoning(
        self,
        target: RouteTarget,
        score: float,
        features: TaskFeatures,
        primary: str,
    ) -> str:
        parts = [primary]
        parts.append(
            f"complexity={features.complexity_label}, "
            f"length={features.input_length} chars"
        )
        if not self._budget.is_unlimited:
            parts.append(f"budget_remaining={self._budget.remaining}")
        return " | ".join(parts)
