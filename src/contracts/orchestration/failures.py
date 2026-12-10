"""Structured failures of the orchestration boundary.

This is not a cross-component error framework, which belongs to the execution
trace and error contracts. It holds no exception object, raw provider payload
or operational secret, and implies no retry or recovery.
"""

from dataclasses import dataclass

from ..agents import AgentFailure
from ..models import InferenceFailure
from ..skills import SkillReference
from ._validation import (
    optional_identifier,
    optional_instance,
    require_description,
    require_instance,
)
from .enums import OrchestrationFailureCategory

_CATEGORY = OrchestrationFailureCategory


@dataclass(frozen=True)
class OrchestrationFailure:
    """One orchestration failure with explicitly scoped evidence references.

    Every reference is optional unless the category requires it, so a genuine
    pre-execution failure needs no evidence that does not exist. Every
    reference that is given must resolve within its scope; this is checked by
    :class:`~.results.OrchestrationResult` and ``validate_orchestration_result``.

    Reference scopes:

    - ``step_id``: a step of a recorded decision or of the fixed plan.
    - ``agent_id``: an assigned agent.
    - ``agent_request_id``: an ``AgentRequest`` of a recorded execution.
    - ``decision_id``: a recorded decision.
    - ``inference_request_id``: a preserved *coordination* model response,
      never an agent inference (agent inferences stay in the agent result).

    Category rules:

    - ``AGENT_FAILURE`` requires ``agent_request_id`` and the original
      ``agent_failure``, which must equal the failure of that agent result.
    - ``SKILL_LOOKUP_FAILURE`` requires ``agent_id`` and ``skill``, and names no
      agent request: a skill that cannot be resolved never reaches an agent.
    - ``MODEL_FAILURE`` concerns the coordination model or a model lookup before
      an agent request exists. It requires the original ``inference_failure``.
      With ``inference_request_id`` the response must be unsuccessful and carry
      that failure; without one (for example a capability lookup) none exists.
    - ``agent_failure``, ``skill`` and ``inference_failure`` are allowed only for
      their categories. Other categories may name successful responses.

    Attributes:
        category: Failure category.
        description: Sanitized description; visibly embedded credentials are
            rejected, sanitizing remains the caller's duty.
        step_id: Relevant step.
        agent_id: Relevant agent.
        agent_request_id: Relevant agent execution request.
        decision_id: Relevant coordination decision.
        inference_request_id: Relevant coordination inference.
        skill: Skill whose lookup failed.
        agent_failure: Original agent failure.
        inference_failure: Original inference failure.
    """

    category: OrchestrationFailureCategory
    description: str
    step_id: str | None = None
    agent_id: str | None = None
    agent_request_id: str | None = None
    decision_id: str | None = None
    inference_request_id: str | None = None
    skill: SkillReference | None = None
    agent_failure: AgentFailure | None = None
    inference_failure: InferenceFailure | None = None

    def __post_init__(self) -> None:
        require_instance(self.category, OrchestrationFailureCategory, "category")
        require_description(self.description, "description")
        for label in (
            "step_id",
            "agent_id",
            "agent_request_id",
            "decision_id",
            "inference_request_id",
        ):
            optional_identifier(getattr(self, label), label)
        optional_instance(self.skill, SkillReference, "skill")
        optional_instance(self.agent_failure, AgentFailure, "agent_failure")
        optional_instance(self.inference_failure, InferenceFailure, "inference_failure")

        for label, category in (
            ("agent_failure", _CATEGORY.AGENT_FAILURE),
            ("skill", _CATEGORY.SKILL_LOOKUP_FAILURE),
            ("inference_failure", _CATEGORY.MODEL_FAILURE),
        ):
            expected = self.category is category
            if (getattr(self, label) is not None) != expected:
                raise ValueError(
                    f"{label} is {'required' if expected else 'not allowed'} "
                    f"for {self.category.value}"
                )
        if self.category is _CATEGORY.AGENT_FAILURE and self.agent_request_id is None:
            raise ValueError("agent_failure requires the agent_request_id it belongs to")
        if self.category is _CATEGORY.SKILL_LOOKUP_FAILURE:
            if self.agent_id is None:
                raise ValueError("a skill lookup failure requires the agent_id")
            if self.agent_request_id is not None:
                raise ValueError("a skill lookup failure precedes any agent request")
