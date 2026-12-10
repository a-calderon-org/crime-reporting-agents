"""Explicit agent assignments."""

from dataclasses import dataclass

from ..agents import AgentDescriptor
from ..models import ModelAssignment
from ..skills import SkillDefinition
from ._validation import freeze_instances, require_instance, require_text, require_unique


@dataclass(frozen=True)
class AgentAssignment:
    """An available agent and the conditions it is authorized to run under.

    It is configuration data, not an executed request. Nothing is selected,
    resolved or defaulted. Single-model arrangements share one model across
    assignments; multi-model arrangements use different models.

    Attributes:
        agent: The agent's descriptor.
        model_assignment: Assigned model and parameters; its ``consumer_id``
            equals ``agent.agent_id``.
        skills: Assigned skills in order, one version per skill; may be empty.
        instructions: Base instructions, preserved exactly.
    """

    agent: AgentDescriptor
    model_assignment: ModelAssignment
    skills: tuple[SkillDefinition, ...]
    instructions: str

    def __post_init__(self) -> None:
        require_instance(self.agent, AgentDescriptor, "agent")
        require_instance(self.model_assignment, ModelAssignment, "model_assignment")
        if self.model_assignment.consumer_id != self.agent.agent_id:
            raise ValueError("model_assignment.consumer_id must equal agent.agent_id")
        skills = freeze_instances(self.skills, SkillDefinition, "skills")
        require_unique([skill.reference.skill_id for skill in skills], "skill identifiers")
        object.__setattr__(self, "skills", skills)
        require_text(self.instructions, "instructions")

    @property
    def agent_id(self) -> str:
        """Identifier of the assigned agent."""
        return self.agent.agent_id
