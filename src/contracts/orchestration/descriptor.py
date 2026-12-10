"""Orchestration descriptors."""

from dataclasses import dataclass

from ..models import ModelAssignment
from ._validation import optional_instance, require_identifier, require_instance
from .enums import OrchestrationStrategy


@dataclass(frozen=True)
class OrchestrationDescriptor:
    """Identity of one orchestrator version and its coordination strategy.

    It identifies a strategy and its authorized inference conditions; it
    implements no coordination. No provider is selected, no model is discovered
    and nothing is assigned automatically.

    Attributes:
        orchestrator_id: Extensible orchestrator identifier. It is the
            ``consumer_id`` of the coordination model assignment.
        version: Externally supplied version.
        strategy: ``DETERMINISTIC`` or ``LLM_BASED``.
        model_assignment: Coordination model and parameters. Required for, and
            only for, ``LLM_BASED``.
    """

    orchestrator_id: str
    version: str
    strategy: OrchestrationStrategy
    model_assignment: ModelAssignment | None

    def __post_init__(self) -> None:
        require_identifier(self.orchestrator_id, "orchestrator_id")
        require_identifier(self.version, "version")
        require_instance(self.strategy, OrchestrationStrategy, "strategy")
        optional_instance(self.model_assignment, ModelAssignment, "model_assignment")
        if self.strategy is OrchestrationStrategy.DETERMINISTIC:
            if self.model_assignment is not None:
                raise ValueError("deterministic orchestration must not carry a model assignment")
        elif self.model_assignment is None:
            raise ValueError("LLM-based orchestration requires a coordination model assignment")
        elif self.model_assignment.consumer_id != self.orchestrator_id:
            raise ValueError("model_assignment.consumer_id must equal orchestrator_id")
