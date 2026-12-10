"""Orchestration contracts: the strategy-neutral coordination boundary.

Depends on the Python standard library, ``src.domain`` and the public model,
agent and skill contracts; none of them depends on this package. It implements
no orchestrator, strategy, scheduler or state machine, builds no prompt and
runs no inference.
"""

from .assignments import AgentAssignment
from .consistency import validate_orchestration_result
from .decisions import OrchestrationDecision
from .descriptor import OrchestrationDescriptor
from .enums import (
    ClarificationPolicy,
    DecisionType,
    DependencyCondition,
    FactProjection,
    FailurePropagationPolicy,
    OrchestrationEventCategory,
    OrchestrationFailureCategory,
    OrchestrationOutcome,
    OrchestrationStrategy,
)
from .executions import AgentExecutionRecord
from .failures import OrchestrationFailure
from .orchestrator import Orchestrator
from .planning import OrchestrationPlan, OrchestrationStep
from .policies import (
    AgentContextConstraint,
    AgentDependency,
    ContextDistributionPolicy,
    OrchestrationPolicy,
    OrderingConstraint,
)
from .requests import OrchestrationRequest
from .results import OrchestrationResult
from .trace import OrchestrationEvent, OrchestrationTraceSink

__all__ = [
    "AgentAssignment",
    "AgentContextConstraint",
    "AgentDependency",
    "AgentExecutionRecord",
    "ClarificationPolicy",
    "ContextDistributionPolicy",
    "DecisionType",
    "DependencyCondition",
    "FactProjection",
    "FailurePropagationPolicy",
    "OrchestrationDecision",
    "OrchestrationDescriptor",
    "OrchestrationEvent",
    "OrchestrationEventCategory",
    "OrchestrationFailure",
    "OrchestrationFailureCategory",
    "OrchestrationOutcome",
    "OrchestrationPlan",
    "OrchestrationPolicy",
    "OrchestrationRequest",
    "OrchestrationResult",
    "OrchestrationStep",
    "OrchestrationStrategy",
    "OrchestrationTraceSink",
    "Orchestrator",
    "OrderingConstraint",
    "validate_orchestration_result",
]
