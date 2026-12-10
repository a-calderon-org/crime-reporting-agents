"""The common agent protocol."""

from typing import Protocol

from .requests import AgentRequest
from .results import AgentResult


class Agent(Protocol):
    """Structural interface shared by every agent definition.

    No inheritance is required. An implementation receives its model access
    through the common inference boundary when it is constructed, never through
    the request. It does not select providers, invoke other agents or make
    orchestration decisions.
    """

    def execute(self, request: AgentRequest) -> AgentResult:
        """Execute one request and return a structured result."""
        ...
