"""Paired agent execution requests and results."""

from dataclasses import dataclass

from ..agents import AgentRequest, AgentResult, validate_agent_result
from ._validation import require_identifier, require_instance


@dataclass(frozen=True)
class AgentExecutionRecord:
    """One agent execution: the complete request and its corresponding result.

    The pair is checked with :func:`~src.contracts.agents.validate_agent_result`.
    Model responses stay inside the result; their measurements and effective
    conditions are not copied. Compliance of the request with the enclosing
    orchestration request is checked by ``validate_orchestration_result``.

    Attributes:
        step_id: The executed step.
        request: The agent request as given to the agent.
        result: The agent result as returned.
    """

    step_id: str
    request: AgentRequest
    result: AgentResult

    def __post_init__(self) -> None:
        require_identifier(self.step_id, "step_id")
        require_instance(self.request, AgentRequest, "request")
        require_instance(self.result, AgentResult, "result")
        validate_agent_result(self.request, self.result)

    @property
    def agent_id(self) -> str:
        """Identifier of the executed agent."""
        return self.request.agent.agent_id
