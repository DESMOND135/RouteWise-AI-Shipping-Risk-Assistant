"""Per-request execution budget tracking steps, tool calls, retries, wall time, tokens, and cost."""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class ExecutionBudget:
    """Enforces bounded resource usage for a single orchestrator request."""

    max_agent_steps: int = 5
    max_tool_calls: int = 5
    max_tool_retries: int = 2
    max_wall_time_seconds: float = 45.0
    max_tokens: int = 4000
    max_cost_usd: float = 0.05

    started_monotonic: float = field(default_factory=time.monotonic)
    steps_used: int = 0
    tool_calls_used: int = 0
    retries_used: int = 0
    tokens_used: int = 0
    cost_usd_used: float = 0.0
    exhausted_reason: str | None = None

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.started_monotonic)

    @property
    def remaining_wall_seconds(self) -> float:
        return max(0.0, self.max_wall_time_seconds - self.elapsed_seconds)

    def check(self) -> str | None:
        """Return the first exceeded budget dimension, or None if within budget."""
        if self.exhausted_reason:
            return self.exhausted_reason
        if self.elapsed_seconds >= self.max_wall_time_seconds:
            self.exhausted_reason = f"wall_time_limit({self.max_wall_time_seconds:.1f}s)"
        elif self.steps_used >= self.max_agent_steps:
            self.exhausted_reason = f"agent_step_limit({self.max_agent_steps})"
        elif self.tool_calls_used >= self.max_tool_calls:
            self.exhausted_reason = f"tool_call_limit({self.max_tool_calls})"
        elif self.tokens_used >= self.max_tokens:
            self.exhausted_reason = f"token_limit({self.max_tokens})"
        elif self.cost_usd_used >= self.max_cost_usd:
            self.exhausted_reason = f"cost_limit(${self.max_cost_usd:.4f})"
        return self.exhausted_reason

    def can_run_tool(self) -> tuple[bool, str | None]:
        reason = self.check()
        return (reason is None), reason

    def can_retry(self, attempt_index: int) -> bool:
        """Check whether another retry attempt is allowed under retry and wall-time budgets."""
        if attempt_index >= self.max_tool_retries:
            return False
        if self.retries_used >= self.max_tool_retries * max(1, self.max_tool_calls):
            return False
        return self.remaining_wall_seconds > 0.25

    def record_step(self) -> None:
        self.steps_used += 1

    def record_tool_call(self) -> None:
        self.tool_calls_used += 1

    def record_retry(self) -> None:
        self.retries_used += 1

    def record_llm_usage(self, total_tokens: int, estimated_cost_usd: float | None = None) -> None:
        if total_tokens > 0:
            self.tokens_used += int(total_tokens)
        if estimated_cost_usd is not None and estimated_cost_usd > 0:
            self.cost_usd_used += float(estimated_cost_usd)

    def summary(self) -> dict[str, object]:
        return {
            "steps_used": self.steps_used,
            "max_agent_steps": self.max_agent_steps,
            "tool_calls_used": self.tool_calls_used,
            "max_tool_calls": self.max_tool_calls,
            "retries_used": self.retries_used,
            "max_tool_retries": self.max_tool_retries,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "max_wall_time_seconds": self.max_wall_time_seconds,
            "tokens_used": self.tokens_used,
            "max_tokens": self.max_tokens,
            "cost_usd_used": round(self.cost_usd_used, 6),
            "max_cost_usd": self.max_cost_usd,
            "exhausted_reason": self.exhausted_reason,
        }
