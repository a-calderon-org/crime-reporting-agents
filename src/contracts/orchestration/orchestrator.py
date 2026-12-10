"""The common orchestrator protocol."""

from typing import Protocol

from .requests import OrchestrationRequest
from .results import OrchestrationResult


class Orchestrator(Protocol):
    """Structural interface shared by every coordination strategy.

    Deterministic and LLM-based strategies satisfy the same interface; no
    inheritance is required and neither strategy is mandatory. An implementation
    receives its model access and trace sink when it is constructed, never
    through the request, and may only select, order and supply context within
    what the request authorizes.
    """

    def execute(self, request: OrchestrationRequest) -> OrchestrationResult:
        """Coordinate one request synchronously and return a structured result."""
        ...
