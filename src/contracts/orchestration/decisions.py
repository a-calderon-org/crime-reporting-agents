"""Observable coordination decisions."""

from dataclasses import dataclass

from ._validation import (
    freeze_identifiers,
    optional_description,
    optional_identifier,
    optional_instance,
    require_identifier,
    require_instance,
)
from .enums import DecisionType
from .planning import OrchestrationStep


@dataclass(frozen=True)
class OrchestrationDecision:
    """One observable coordination decision, in chronological order.

    Rules by type:

    - ``EXECUTE_AGENT`` carries the selected step and no clarification request.
    - ``REQUEST_CLARIFICATION`` names at least one existing open clarification
      request and carries no step. It never creates a request.
    - ``STOP`` carries neither.

    ``inference_request_id`` names the coordination model response the decision
    rests on; several decisions may name the same response. It never names an
    agent inference. A decision is not a report-quality assessment, and the
    optional reason is a concise operational note, not model chain-of-thought.

    Attributes:
        decision_id: Externally assigned identifier.
        decision_type: Decision category.
        step: Selected step, for ``EXECUTE_AGENT``.
        clarification_request_ids: Open requests, for ``REQUEST_CLARIFICATION``.
        inference_request_id: Supporting coordination inference, if any.
        reason: Optional concise operational reason.
    """

    decision_id: str
    decision_type: DecisionType
    step: OrchestrationStep | None = None
    clarification_request_ids: tuple[str, ...] = ()
    inference_request_id: str | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        require_identifier(self.decision_id, "decision_id")
        require_instance(self.decision_type, DecisionType, "decision_type")
        optional_instance(self.step, OrchestrationStep, "step")
        requests = freeze_identifiers(self.clarification_request_ids, "clarification_request_ids")
        object.__setattr__(self, "clarification_request_ids", requests)
        optional_identifier(self.inference_request_id, "inference_request_id")
        optional_description(self.reason, "reason")

        executes = self.decision_type is DecisionType.EXECUTE_AGENT
        clarifies = self.decision_type is DecisionType.REQUEST_CLARIFICATION
        if (self.step is not None) != executes:
            raise ValueError(
                f"step is {'required' if executes else 'not allowed'} "
                f"for {self.decision_type.value}"
            )
        if bool(requests) != clarifies:
            raise ValueError(
                f"clarification_request_ids are {'required' if clarifies else 'not allowed'} "
                f"for {self.decision_type.value}"
            )

    @property
    def step_id(self) -> str | None:
        """Identifier of the selected step, if any."""
        return None if self.step is None else self.step.step_id

    @property
    def agent_id(self) -> str | None:
        """Identifier of the selected agent, if any."""
        return None if self.step is None else self.step.agent_id
