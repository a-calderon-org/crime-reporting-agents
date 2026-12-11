"""Evidence of the orchestration actually observed."""

from dataclasses import dataclass

from ..errors import reject_sensitive_content, require_summary
from ..orchestration import (
    DecisionType,
    OrchestrationDecision,
    OrchestrationDescriptor,
    OrchestrationOutcome,
)
from ._validation import (
    freeze_instances,
    optional_instance,
    require_identifier,
    require_instance,
    require_unique,
)


@dataclass(frozen=True)
class OrchestrationEvidence:
    """The orchestrator that ran and the decisions it was observed to make.

    The order of agent executions is the order of ``ExecutionRecord.agents``.
    Coordination inferences are the inference records with the coordination
    role, and orchestration failures are ``ExecutionError`` records. A decision
    reason is a short operational note; model reasoning is not captured.

    Attributes:
        run_id: Run identifier.
        orchestrator: Orchestrator identity, version, strategy and, for an
            LLM-based one, coordination model assignment.
        decisions: Observed decisions in chronological order; may be empty.
        outcome: Orchestration outcome, or ``None`` when none was observed.
    """

    run_id: str
    orchestrator: OrchestrationDescriptor
    decisions: tuple[OrchestrationDecision, ...]
    outcome: OrchestrationOutcome | None

    def __post_init__(self) -> None:
        require_identifier(self.run_id, "run_id")
        require_instance(self.orchestrator, OrchestrationDescriptor, "orchestrator")
        decisions = freeze_instances(self.decisions, OrchestrationDecision, "decisions")
        object.__setattr__(self, "decisions", decisions)
        optional_instance(self.outcome, OrchestrationOutcome, "outcome")
        require_unique([d.decision_id for d in decisions], "decision identifiers")
        require_unique(
            [d.step_id for d in decisions if d.decision_type is DecisionType.EXECUTE_AGENT],
            "step identifiers",
        )
        for decision in decisions:
            if decision.reason is not None:
                require_summary(decision.reason, "decision reason")
        reject_sensitive_content(self, "OrchestrationEvidence")
