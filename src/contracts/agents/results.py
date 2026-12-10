"""Structured agent results."""

from dataclasses import dataclass

from ...domain import ReportSection
from ..models import FinishReason, InferenceOutcome, ModelResponse
from ..skills import SkillReference
from ._validation import (
    freeze_instances,
    require_identifier,
    require_instance,
    require_unique,
)
from .enums import AgentOutcome
from .failures import AgentFailure

_INCOMPLETE_FINISH = (FinishReason.LENGTH, FinishReason.CONTENT_FILTER)


@dataclass(frozen=True)
class AgentResult:
    """The result of one agent execution.

    Rules:

    - ``SUCCESS`` has a section with non-blank narrative and no failure. It has
      at least one inference response; every listed one succeeded and none
      ended at the token limit or through a content filter. A finish reason of
      ``UNKNOWN`` is accepted and does not confirm normal completion.
    - ``PARTIAL`` has a section with non-blank narrative, at least one
      successful inference response and a failure that explains what is
      incomplete.
    - ``FAILED`` has a failure and no section. It needs no inference response
      and may keep successful or unsuccessful ones.

    Inference responses are kept as received, so their measurements and
    effective parameters are not copied here. The section remains generated
    narrative and never becomes a source observation.

    Attributes:
        request_id: Identifier of the agent request.
        agent_id: Executing agent.
        agent_version: Executing agent version.
        outcome: Structural outcome.
        section: Generated section, if usable.
        used_skills: Skills the agent declares it used, in order.
        inference_responses: Model responses in order.
        failure: Structured failure for unsuccessful or partial outcomes.
    """

    request_id: str
    agent_id: str
    agent_version: str
    outcome: AgentOutcome
    section: ReportSection | None
    used_skills: tuple[SkillReference, ...]
    inference_responses: tuple[ModelResponse, ...]
    failure: AgentFailure | None

    def __post_init__(self) -> None:
        require_identifier(self.request_id, "request_id")
        require_identifier(self.agent_id, "agent_id")
        require_identifier(self.agent_version, "agent_version")
        require_instance(self.outcome, AgentOutcome, "outcome")
        if self.section is not None:
            require_instance(self.section, ReportSection, "section")
        used = freeze_instances(self.used_skills, SkillReference, "used_skills")
        require_unique([item.skill_id for item in used], "used skill identifiers")
        object.__setattr__(self, "used_skills", used)
        responses = freeze_instances(
            self.inference_responses, ModelResponse, "inference_responses"
        )
        require_unique([item.request_id for item in responses], "inference request identifiers")
        object.__setattr__(self, "inference_responses", responses)
        if self.failure is not None:
            require_instance(self.failure, AgentFailure, "failure")

        if self.outcome is AgentOutcome.FAILED:
            if self.section is not None:
                raise ValueError("failed results must not carry a section")
        elif self.section is None or not self.section.has_content:
            raise ValueError(f"{self.outcome.value} requires a section with non-blank content")

        if self.outcome is AgentOutcome.SUCCESS:
            if self.failure is not None:
                raise ValueError("success must not carry a failure")
            for response in responses:
                if response.outcome is not InferenceOutcome.SUCCESS:
                    raise ValueError("success must not contain an unsuccessful inference")
                if response.finish_reason in _INCOMPLETE_FINISH:
                    raise ValueError(
                        f"success must not rest on a response ending with "
                        f"{response.finish_reason.value}"
                    )
        elif self.failure is None:
            raise ValueError(f"{self.outcome.value} requires a failure")

        if self.outcome is not AgentOutcome.FAILED and not any(
            response.outcome is InferenceOutcome.SUCCESS for response in responses
        ):
            raise ValueError(f"{self.outcome.value} requires a successful inference response")
