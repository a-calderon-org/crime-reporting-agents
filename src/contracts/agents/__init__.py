"""Agent contracts: the common agent execution boundary.

Depends on the Python standard library, ``src.domain``, the model contracts and
the skill contracts. It imports no provider SDK, implements no agent and runs
no inference.
"""

from .agent import Agent
from .consistency import validate_agent_result
from .context import AgentContext
from .descriptor import AgentDescriptor
from .enums import AgentFailureCategory, AgentOutcome
from .failures import AgentFailure
from .requests import AgentRequest
from .results import AgentResult

__all__ = [
    "Agent",
    "AgentContext",
    "AgentDescriptor",
    "AgentFailure",
    "AgentFailureCategory",
    "AgentOutcome",
    "AgentRequest",
    "AgentResult",
    "validate_agent_result",
]
