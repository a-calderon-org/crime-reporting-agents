"""Agent execution requests."""

from dataclasses import dataclass

from ..models import ModelAssignment
from ..skills import SkillDefinition
from ._validation import (
    freeze_instances,
    require_identifier,
    require_instance,
    require_text,
    require_unique,
)
from .context import AgentContext
from .descriptor import AgentDescriptor


@dataclass(frozen=True)
class AgentRequest:
    """Everything one agent execution is given.

    It is data only: no provider, registry, filesystem or shared context is
    reached, no skill is selected or added and no parameter is changed. Base
    instructions are independent of skills, so removing every skill leaves the
    agent's task defined.

    Attributes:
        request_id: Externally assigned identifier of this execution.
        run_id: Externally assigned identifier of the enclosing run.
        agent: The agent's descriptor.
        context: Assigned context.
        model_assignment: Assigned model and parameters; its ``consumer_id``
            equals the agent identifier.
        skills: Assigned skills in order, one version per skill; may be empty.
        language: Output language identifier.
        instructions: The agent's base instructions, preserved exactly.
    """

    request_id: str
    run_id: str
    agent: AgentDescriptor
    context: AgentContext
    model_assignment: ModelAssignment
    skills: tuple[SkillDefinition, ...]
    language: str
    instructions: str

    def __post_init__(self) -> None:
        require_identifier(self.request_id, "request_id")
        require_identifier(self.run_id, "run_id")
        require_instance(self.agent, AgentDescriptor, "agent")
        require_instance(self.context, AgentContext, "context")
        require_instance(self.model_assignment, ModelAssignment, "model_assignment")
        if self.model_assignment.consumer_id != self.agent.agent_id:
            raise ValueError("model_assignment.consumer_id must equal agent.agent_id")
        skills = freeze_instances(self.skills, SkillDefinition, "skills")
        require_unique([skill.reference.skill_id for skill in skills], "skill identifiers")
        object.__setattr__(self, "skills", skills)
        require_identifier(self.language, "language")
        require_text(self.instructions, "instructions")
