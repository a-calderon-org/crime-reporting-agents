"""Evidence of one report-generation agent execution."""

from dataclasses import dataclass

from ..agents import AgentOutcome
from ..errors import reject_sensitive_content
from ..models import ModelAssignment
from ..orchestration import AgentExecutionRecord
from ..skills import SkillReference
from ._validation import (
    freeze_identifiers,
    freeze_instances,
    optional_identifier,
    optional_instance,
    require_identifier,
    require_instance,
    require_unique,
)


@dataclass(frozen=True)
class AgentEvidence:
    """What one agent was assigned, what it used and what came of it.

    Instructions, context content and generated narrative are not kept; the
    section is a reference. Skills used outside the assignment are recorded, not
    rejected. Failures are ``ExecutionError`` records attributed to this
    execution.

    Attributes:
        run_id: Run identifier.
        agent_request_id: Identifier of the agent request, unique within the run.
        agent_id: Executing agent.
        agent_version: Executing agent version.
        assigned_model: Model and parameters given to the agent.
        assigned_skills: Assigned skill versions, in order.
        used_skills: Skill versions used, in order; ``None`` when not known,
            which differs from using none.
        inference_request_ids: Inferences of this execution, in order.
        outcome: Agent outcome, or ``None`` when no result was observed.
        section_id: Generated section; required for success and partial results
            and not allowed for failed ones.
        step_id: Orchestration step this execution carried out, if any.
    """

    run_id: str
    agent_request_id: str
    agent_id: str
    agent_version: str
    assigned_model: ModelAssignment
    assigned_skills: tuple[SkillReference, ...]
    used_skills: tuple[SkillReference, ...] | None
    inference_request_ids: tuple[str, ...]
    outcome: AgentOutcome | None
    section_id: str | None = None
    step_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("run_id", "agent_request_id", "agent_id", "agent_version"):
            require_identifier(getattr(self, name), name)
        require_instance(self.assigned_model, ModelAssignment, "assigned_model")
        if self.assigned_model.consumer_id != self.agent_id:
            raise ValueError("assigned_model.consumer_id must equal agent_id")
        for name in ("assigned_skills", "used_skills"):
            value = getattr(self, name)
            if value is None and name == "used_skills":
                continue
            skills = freeze_instances(value, SkillReference, name)
            require_unique([item.skill_id for item in skills], f"{name} identifiers")
            object.__setattr__(self, name, skills)
        inferences = freeze_identifiers(self.inference_request_ids, "inference_request_ids")
        object.__setattr__(self, "inference_request_ids", inferences)
        optional_instance(self.outcome, AgentOutcome, "outcome")
        optional_identifier(self.section_id, "section_id")
        optional_identifier(self.step_id, "step_id")
        if self.outcome in (AgentOutcome.SUCCESS, AgentOutcome.PARTIAL):
            if self.section_id is None or not inferences:
                raise ValueError(f"{self.outcome.value} requires a section and an inference")
        elif self.outcome is AgentOutcome.FAILED and self.section_id is not None:
            raise ValueError("a failed execution has no generated section")
        reject_sensitive_content(self, "AgentEvidence")

    @classmethod
    def from_execution(cls, record: AgentExecutionRecord) -> "AgentEvidence":
        """Keep the references of an orchestration execution record."""
        require_instance(record, AgentExecutionRecord, "record")
        request, result = record.request, record.result
        return cls(
            run_id=request.run_id,
            agent_request_id=request.request_id,
            agent_id=request.agent.agent_id,
            agent_version=request.agent.version,
            assigned_model=request.model_assignment,
            assigned_skills=tuple(skill.reference for skill in request.skills),
            used_skills=result.used_skills,
            inference_request_ids=tuple(r.request_id for r in result.inference_responses),
            outcome=result.outcome,
            section_id=None if result.section is None else result.section.section_id,
            step_id=record.step_id,
        )
