"""Architecture variant configuration.

An architecture configuration is data. It executes nothing, selects no model,
resolves no reference and applies no default. Contradictory declarations are
rejected on construction; decisions that are still open are reported by
``unresolved``.
"""

from dataclasses import dataclass
from itertools import combinations

from ..models import ModelAssignment, ModelReference
from ..orchestration import (
    AgentAssignment,
    OrchestrationDescriptor,
    OrchestrationPolicy,
    OrchestrationStrategy,
)
from ._validation import (
    freeze_identifiers,
    freeze_instances,
    optional_instance,
    reject_credential_text,
    require_identifier,
    require_instance,
    require_text,
    require_unique,
)
from .consistency import validate_skill_definitions
from .context import ContextConfiguration
from .enums import ArchitectureVariant, SkillMode


def _same_identity(first: ModelReference, other: ModelReference) -> bool | None:
    """``True`` or ``False`` when shown to be the same or not; ``None`` when unknown."""
    if (first.provider_id, first.model_id) != (other.provider_id, other.model_id):
        return False
    if first.revision is None or other.revision is None:
        return None
    return first.revision == other.revision


@dataclass(frozen=True)
class MonolithicGeneration:
    """The single generation of a monolithic baseline.

    Attributes:
        generator_id: Consumer identifier of the generation.
        model_assignment: Model and parameters, or ``None`` while open. Its
            ``consumer_id`` equals ``generator_id``.
        instructions: Generation instructions, or ``None`` while open.
    """

    generator_id: str
    model_assignment: ModelAssignment | None
    instructions: str | None

    def __post_init__(self) -> None:
        require_identifier(self.generator_id, "generator_id")
        optional_instance(self.model_assignment, ModelAssignment, "model_assignment")
        if (
            self.model_assignment is not None
            and self.model_assignment.consumer_id != self.generator_id
        ):
            raise ValueError("model_assignment.consumer_id must equal generator_id")
        if self.instructions is not None:
            require_text(self.instructions, "instructions")


@dataclass(frozen=True)
class ArchitectureConfiguration:
    """One versioned architecture variant and the conditions of its consumers.

    The variant classifies the report-generation models only. A coordination
    model of an LLM-based orchestrator is carried by ``orchestrator`` and does
    not change the classification. Parameters never do: the same model with
    different parameters is still one model.

    The experimental identity of a model is its provider, model identifier and
    revision. ``SINGLE_MODEL_MULTI_AGENT`` requires every agent to use the same
    provider, model and known revision. ``MULTI_MODEL_MULTI_AGENT`` requires at
    least two agents with demonstrably different identities: another provider,
    another model or another known revision. An unknown revision shows neither
    sameness nor difference from another revision of the same model, so a
    classification that depends on it is reported by ``unresolved``.

    Attributes:
        configuration_id: Externally assigned identifier.
        version: Externally supplied version.
        variant: The architecture variant.
        required_section_types: Required report structure, in order.
        generation: The monolithic generation; ``None`` for multi-agent.
        agent_ids: Declared report-generation agents; empty for monolithic.
        agent_assignments: Descriptor, model, parameters, skills and base
            instructions of declared agents.
        skill_mode: Whether skills are enabled, or ``None`` while open.
        orchestrator: Strategy identity and coordination model assignment.
        execution_policy: Limits, dependencies, ordering and policies.
        context: Context rules of the report-generation consumers.
    """

    configuration_id: str
    version: str
    variant: ArchitectureVariant
    required_section_types: tuple[str, ...]
    generation: MonolithicGeneration | None
    agent_ids: tuple[str, ...]
    agent_assignments: tuple[AgentAssignment, ...]
    skill_mode: SkillMode | None
    orchestrator: OrchestrationDescriptor | None
    execution_policy: OrchestrationPolicy | None
    context: ContextConfiguration | None

    def __post_init__(self) -> None:
        require_identifier(self.configuration_id, "configuration_id")
        require_identifier(self.version, "version")
        require_instance(self.variant, ArchitectureVariant, "variant")
        for name in ("required_section_types", "agent_ids"):
            object.__setattr__(self, name, freeze_identifiers(getattr(self, name), name))
        assignments = freeze_instances(self.agent_assignments, AgentAssignment, "agent_assignments")
        object.__setattr__(self, "agent_assignments", assignments)
        optional_instance(self.generation, MonolithicGeneration, "generation")
        optional_instance(self.skill_mode, SkillMode, "skill_mode")
        optional_instance(self.orchestrator, OrchestrationDescriptor, "orchestrator")
        optional_instance(self.execution_policy, OrchestrationPolicy, "execution_policy")
        optional_instance(self.context, ContextConfiguration, "context")

        if self.is_monolithic:
            self._check_monolithic()
        else:
            self._check_multi_agent()

    @property
    def is_monolithic(self) -> bool:
        """Whether the report is produced without agent decomposition."""
        return self.variant is ArchitectureVariant.MONOLITHIC

    @property
    def generation_assignments(self) -> tuple[ModelAssignment, ...]:
        """Model assignments that generate report content."""
        if self.generation is not None:
            assignment = self.generation.model_assignment
            return () if assignment is None else (assignment,)
        return tuple(item.model_assignment for item in self.agent_assignments)

    @property
    def coordination_assignment(self) -> ModelAssignment | None:
        """The coordination model assignment, if any."""
        return None if self.orchestrator is None else self.orchestrator.model_assignment

    @property
    def model_assignments(self) -> tuple[ModelAssignment, ...]:
        """Every model consumer: report generation, then coordination."""
        coordination = self.coordination_assignment
        return self.generation_assignments + (() if coordination is None else (coordination,))

    def unresolved(self) -> tuple[str, ...]:
        """Field paths still required for a structurally complete architecture."""
        missing: list[str] = []
        if not self.required_section_types:
            missing.append("required_section_types")
        consumers: tuple[str, ...] = self.agent_ids
        if self.is_monolithic:
            if self.generation is None:
                missing.append("generation")
            else:
                consumers = (self.generation.generator_id,)
                if self.generation.model_assignment is None:
                    missing.append("generation.model_assignment")
                if self.generation.instructions is None:
                    missing.append("generation.instructions")
        else:
            if not self.agent_ids:
                missing.append("agent_ids")
            assigned = {item.agent_id for item in self.agent_assignments}
            missing += [f"agent_assignments.{a}" for a in self.agent_ids if a not in assigned]
            if self.orchestrator is None:
                missing.append("orchestrator")
            if self.execution_policy is None:
                missing.append("execution_policy")
            if self.skill_mode is SkillMode.ENABLED and not any(
                item.skills for item in self.agent_assignments
            ):
                missing.append("skills")
        missing += [
            f"agent_assignments.{agent_id}.model_assignment.model.revision"
            for agent_id in self._revisions_needed()
        ]
        if self.skill_mode is None:
            missing.append("skill_mode")
        if self.context is None:
            missing.append("context")
        else:
            missing += [f"context.{c}" for c in consumers if self.context.rule_for(c) is None]
        return tuple(missing)

    def _check_monolithic(self) -> None:
        if self.agent_ids or self.agent_assignments:
            raise ValueError("a monolithic architecture has no report-generation agents")
        if self.orchestrator is not None or self.execution_policy is not None:
            raise ValueError("a monolithic architecture has no orchestration configuration")
        if self.skill_mode is SkillMode.ENABLED:
            raise ValueError("a monolithic architecture runs no agent skills")
        if self.context is None:
            return
        if len(self.context.rules) != 1:
            raise ValueError("a monolithic architecture has exactly one context rule")
        rule = self.context.rules[0]
        if rule.previous_section_sources:
            raise ValueError("a monolithic generation has no previous sections")
        if self.generation is not None and rule.consumer_id != self.generation.generator_id:
            raise ValueError("the context rule must name the monolithic generator")

    def _check_multi_agent(self) -> None:
        if self.generation is not None:
            raise ValueError("a multi-agent architecture has no monolithic generation")
        if len(self.agent_ids) == 1:
            raise ValueError("a multi-agent architecture declares at least two agents")
        declared = set(self.agent_ids)
        assigned = [item.agent_id for item in self.agent_assignments]
        require_unique(assigned, "assigned agent identifiers")
        undeclared = sorted(set(assigned) - declared)
        if undeclared:
            raise ValueError(f"assignments for undeclared agents {undeclared}")
        for item in self.agent_assignments:
            reject_credential_text(item.instructions, "agent instructions")
            for skill in item.skills:
                reject_credential_text(skill.instructions, "skill instructions")
        if self.skill_mode is SkillMode.DISABLED and any(
            item.skills for item in self.agent_assignments
        ):
            raise ValueError("skills are disabled but an agent has assigned skills")
        validate_skill_definitions(self.agent_assignments)
        self._check_orchestration(declared)
        self._check_context(declared)
        single = self.variant is ArchitectureVariant.SINGLE_MODEL_MULTI_AGENT
        if single and False in self._identity_relations():
            raise ValueError("a single-model architecture assigns one model to every agent")
        if self._all_assigned():
            self._check_complete_assignments()

    def _all_assigned(self) -> bool:
        assigned = {item.agent_id for item in self.agent_assignments}
        return bool(self.agent_ids) and assigned == set(self.agent_ids)

    def _identity_relations(self) -> list[bool | None]:
        """How the models of each pair of assigned agents relate."""
        models = [item.model_assignment.model for item in self.agent_assignments]
        return [_same_identity(first, other) for first, other in combinations(models, 2)]

    def _revisions_needed(self) -> list[str]:
        """Agents whose unknown revision keeps the classification from being shown."""
        if self.is_monolithic:
            return []
        if self.variant is ArchitectureVariant.MULTI_MODEL_MULTI_AGENT:
            if not self._all_assigned() or False in self._identity_relations():
                return []
        unknown = {
            item.agent_id
            for item in self.agent_assignments
            if item.model_assignment.model.revision is None
        }
        return [agent_id for agent_id in self.agent_ids if agent_id in unknown]

    def _check_orchestration(self, declared: set[str]) -> None:
        orchestrator, policy = self.orchestrator, self.execution_policy
        if orchestrator is not None and orchestrator.orchestrator_id in declared:
            raise ValueError("orchestrator_id must differ from every agent identifier")
        if policy is None:
            return
        unknown = policy.referenced_agent_ids - declared
        if unknown:
            raise ValueError(f"execution policy names undeclared agents {sorted(unknown)}")
        if policy.max_agent_executions < len(self.required_section_types):
            raise ValueError("max_agent_executions cannot produce every required section")
        if orchestrator is None:
            return
        if orchestrator.strategy is OrchestrationStrategy.DETERMINISTIC:
            if policy.max_coordination_inferences != 0:
                raise ValueError("deterministic orchestration allows no coordination inference")
        elif policy.max_coordination_inferences == 0:
            raise ValueError("LLM-based orchestration requires a positive coordination budget")

    def _check_context(self, declared: set[str]) -> None:
        if self.context is None:
            return
        for rule in self.context.rules:
            if rule.consumer_id not in declared:
                raise ValueError(f"context rule for undeclared agent {rule.consumer_id!r}")
            unknown = set(rule.previous_section_sources) - declared
            if unknown:
                raise ValueError(f"context rule names undeclared sources {sorted(unknown)}")

    def _check_complete_assignments(self) -> None:
        producible = {item.agent.section_type for item in self.agent_assignments}
        missing = [t for t in self.required_section_types if t not in producible]
        if missing:
            raise ValueError(f"no declared agent produces the section types {missing}")
        multi = self.variant is ArchitectureVariant.MULTI_MODEL_MULTI_AGENT
        if multi and all(relation is True for relation in self._identity_relations()):
            raise ValueError("a multi-model architecture assigns at least two different models")
