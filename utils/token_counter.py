"""Token budget tracker for routing decisions."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TokenBudget:
    """Tracks remaining token budget and influences routing decisions."""

    max_tokens: int  # 0 = unlimited
    used: int = 0

    @property
    def is_unlimited(self) -> bool:
        return self.max_tokens <= 0

    @property
    def remaining(self) -> int:
        if self.is_unlimited:
            return 2_147_483_647  # effectively infinite
        return max(0, self.max_tokens - self.used)

    @property
    def usage_ratio(self) -> float:
        if self.is_unlimited:
            return 0.0
        return min(1.0, self.used / max(1, self.max_tokens))

    def spend(self, tokens: int) -> None:
        """Record token usage."""
        self.used += tokens

    def can_afford(self, estimated_tokens: int) -> bool:
        """Check if we can afford a remote call."""
        if self.is_unlimited:
            return True
        return self.remaining >= estimated_tokens

    def get_routing_bias(self, estimated_remote_tokens: int = 500) -> float:
        """Calculate budget-based routing bias (0.0 = prefer local, 1.0 = remote ok)."""
        if self.is_unlimited:
            return 1.0
        if estimated_remote_tokens <= 0:
            return 1.0
        remaining_ratio = self.remaining / max(1, estimated_remote_tokens)
        if remaining_ratio >= 5:
            return 1.0
        elif remaining_ratio >= 2:
            return 0.7
        elif remaining_ratio >= 1:
            return 0.4
        elif remaining_ratio >= 0.5:
            return 0.2
        else:
            return 0.05
