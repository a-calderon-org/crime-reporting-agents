"""Structured failures of the agent boundary.

This is not a system-wide error model. It holds no exception object, raw
provider payload or authentication data, and implies no retry or recovery.
"""

from dataclasses import dataclass

from ..models import InferenceFailure
from ..skills import SkillReference
from ._validation import (
    reject_credential_text,
    require_identifier,
    require_instance,
    require_text,
)
from .enums import AgentFailureCategory

_SKILL_CATEGORIES = (
    AgentFailureCategory.SKILL_UNAVAILABLE,
    AgentFailureCategory.SKILL_INPUT_MISSING,
)


@dataclass(frozen=True)
class AgentFailure:
    """One agent failure.

    Attributes:
        category: Failure category.
        description: Sanitized description. The caller sanitizes it; only
            visibly embedded credentials are rejected here.
        skill: Required for, and only for, the two skill categories.
        missing_input: Name of the missing input; required for, and only for,
            ``SKILL_INPUT_MISSING``.
        inference_failure: The model failure; required for, and only for,
            ``MODEL_FAILURE``. It may come from a response or from a capability
            lookup.
        inference_request_id: Identifier of the related inference request, when
            there is one. A capability lookup has none.
    """

    category: AgentFailureCategory
    description: str
    skill: SkillReference | None = None
    missing_input: str | None = None
    inference_failure: InferenceFailure | None = None
    inference_request_id: str | None = None

    def __post_init__(self) -> None:
        require_instance(self.category, AgentFailureCategory, "category")
        reject_credential_text(require_text(self.description, "description"), "description")
        if self.skill is not None:
            require_instance(self.skill, SkillReference, "skill")
        if self.missing_input is not None:
            require_identifier(self.missing_input, "missing_input")
        if self.inference_failure is not None:
            require_instance(self.inference_failure, InferenceFailure, "inference_failure")
        if self.inference_request_id is not None:
            require_identifier(self.inference_request_id, "inference_request_id")

        for label, expected in (
            ("skill", self.category in _SKILL_CATEGORIES),
            ("missing_input", self.category is AgentFailureCategory.SKILL_INPUT_MISSING),
            ("inference_failure", self.category is AgentFailureCategory.MODEL_FAILURE),
        ):
            if (getattr(self, label) is not None) != expected:
                raise ValueError(
                    f"{label} is {'required' if expected else 'not allowed'} "
                    f"for {self.category.value}"
                )
