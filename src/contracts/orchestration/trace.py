"""Minimal one-way trace emission.

The complete execution trace schema and the cross-component error
representation belong to the execution trace and error contracts. Nothing here
persists, logs, stores, times or reads events back.
"""

from dataclasses import dataclass
from typing import Protocol

from ...domain import ClarificationRequest
from ._validation import (
    freeze_instances,
    optional_instance,
    require_identifier,
    require_instance,
)
from .decisions import OrchestrationDecision
from .enums import OrchestrationEventCategory, OrchestrationOutcome
from .executions import AgentExecutionRecord
from .failures import OrchestrationFailure

_CATEGORY = OrchestrationEventCategory


@dataclass(frozen=True)
class OrchestrationEvent:
    """One emitted event carrying exactly the typed information of its category.

    ============================  =====================================
    category                      required field (all others empty)
    ============================  =====================================
    ``DECISION``                  ``decision``
    ``AGENT_EXECUTION``           ``execution`` (of the same run)
    ``CLARIFICATION_REQUIRED``    ``clarification_requests`` (open)
    ``FAILURE``                   ``failure``
    ``COMPLETION``                ``outcome``
    ============================  =====================================

    Identifiers are supplied by the caller; no timestamp or measurement is
    generated.
    """

    event_id: str
    run_id: str
    category: OrchestrationEventCategory
    decision: OrchestrationDecision | None = None
    execution: AgentExecutionRecord | None = None
    clarification_requests: tuple[ClarificationRequest, ...] = ()
    failure: OrchestrationFailure | None = None
    outcome: OrchestrationOutcome | None = None

    def __post_init__(self) -> None:
        require_identifier(self.event_id, "event_id")
        require_identifier(self.run_id, "run_id")
        require_instance(self.category, OrchestrationEventCategory, "category")
        optional_instance(self.decision, OrchestrationDecision, "decision")
        optional_instance(self.execution, AgentExecutionRecord, "execution")
        requests = freeze_instances(
            self.clarification_requests, ClarificationRequest, "clarification_requests"
        )
        object.__setattr__(self, "clarification_requests", requests)
        optional_instance(self.failure, OrchestrationFailure, "failure")
        optional_instance(self.outcome, OrchestrationOutcome, "outcome")

        for label, category, present in (
            ("decision", _CATEGORY.DECISION, self.decision is not None),
            ("execution", _CATEGORY.AGENT_EXECUTION, self.execution is not None),
            ("clarification_requests", _CATEGORY.CLARIFICATION_REQUIRED, bool(requests)),
            ("failure", _CATEGORY.FAILURE, self.failure is not None),
            ("outcome", _CATEGORY.COMPLETION, self.outcome is not None),
        ):
            expected = self.category is category
            if present != expected:
                raise ValueError(
                    f"{label} is {'required' if expected else 'not allowed'} "
                    f"for {self.category.value} events"
                )
        if self.execution is not None and self.execution.request.run_id != self.run_id:
            raise ValueError("the execution belongs to another run")
        if any(not request.is_open for request in requests):
            raise ValueError("clarification events carry open requests only")


class OrchestrationTraceSink(Protocol):
    """One-way receiver of orchestration events; it returns nothing to the emitter."""

    def emit(self, event: OrchestrationEvent) -> None:
        """Receive one event."""
        ...
