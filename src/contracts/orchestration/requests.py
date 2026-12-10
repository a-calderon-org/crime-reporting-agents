"""Orchestration requests."""

from dataclasses import dataclass

from ...domain import CaseContext, ConversationState
from ._validation import (
    freeze_identifiers,
    freeze_instances,
    is_subsequence,
    optional_instance,
    require_identifier,
    require_instance,
    require_unique,
)
from .assignments import AgentAssignment
from .descriptor import OrchestrationDescriptor
from .enums import FactProjection, OrchestrationStrategy
from .planning import OrchestrationPlan
from .policies import AgentContextConstraint, ContextDistributionPolicy, OrchestrationPolicy


@dataclass(frozen=True)
class OrchestrationRequest:
    """Everything one orchestration run is authorized to use.

    It is data only: no provider, registry, filesystem, environment or shared
    mutable state is reached, and no configuration is resolved. The experimental
    configuration fixes agents, models, parameters, skills, instructions,
    context constraints, budgets and policies; an orchestrator may only select
    among authorized agents, order them within the policies and distribute
    authorized context.

    Attributes:
        run_id: Externally assigned run identifier.
        orchestrator: Orchestrator identity and coordination strategy.
        case_context: The original case snapshot.
        conversation_state: The interaction state, or ``None`` for explicitly
            non-interactive execution. No clarification history is inferred
            from its absence.
        agent_assignments: At least one authorized agent, unique identifiers.
        context_policy: One context constraint per authorized agent.
        execution_policy: Budgets, dependencies and policies.
        initial_plan: Fixed plan constraining the execution sequence, if any.
        required_section_types: Non-empty, unique section types, each producible
            by an authorized agent.
        language: Output language identifier.
    """

    run_id: str
    orchestrator: OrchestrationDescriptor
    case_context: CaseContext
    conversation_state: ConversationState | None
    agent_assignments: tuple[AgentAssignment, ...]
    context_policy: ContextDistributionPolicy
    execution_policy: OrchestrationPolicy
    initial_plan: OrchestrationPlan | None
    required_section_types: tuple[str, ...]
    language: str

    def __post_init__(self) -> None:
        require_identifier(self.run_id, "run_id")
        require_instance(self.orchestrator, OrchestrationDescriptor, "orchestrator")
        require_instance(self.case_context, CaseContext, "case_context")
        optional_instance(self.conversation_state, ConversationState, "conversation_state")
        assignments = freeze_instances(self.agent_assignments, AgentAssignment, "agent_assignments")
        object.__setattr__(self, "agent_assignments", assignments)
        require_instance(self.context_policy, ContextDistributionPolicy, "context_policy")
        require_instance(self.execution_policy, OrchestrationPolicy, "execution_policy")
        optional_instance(self.initial_plan, OrchestrationPlan, "initial_plan")
        required = freeze_identifiers(self.required_section_types, "required_section_types")
        object.__setattr__(self, "required_section_types", required)
        require_identifier(self.language, "language")

        self._check_assignments()
        self._check_budgets()
        self._check_context_policy()
        self._check_execution_policy()
        self._check_conversation()
        if self.initial_plan is not None:
            self._check_plan(self.initial_plan)

    @property
    def agent_ids(self) -> tuple[str, ...]:
        """Authorized agent identifiers in assignment order."""
        return tuple(item.agent_id for item in self.agent_assignments)

    def assignment_for(self, agent_id: str) -> AgentAssignment | None:
        """The assignment of ``agent_id``, or ``None`` when it is not authorized."""
        return next((item for item in self.agent_assignments if item.agent_id == agent_id), None)

    def _check_assignments(self) -> None:
        if not self.agent_assignments:
            raise ValueError("agent_assignments must contain at least one assignment")
        require_unique(self.agent_ids, "agent identifiers")
        if self.orchestrator.orchestrator_id in self.agent_ids:
            raise ValueError("orchestrator_id must differ from every agent identifier")
        if not self.required_section_types:
            raise ValueError("required_section_types must contain at least one section type")
        producible = {item.agent.section_type for item in self.agent_assignments}
        for section_type in self.required_section_types:
            if section_type not in producible:
                raise ValueError(f"no authorized agent produces section type {section_type!r}")

    def _check_budgets(self) -> None:
        budget = self.execution_policy.max_coordination_inferences
        if self.orchestrator.strategy is OrchestrationStrategy.DETERMINISTIC:
            if budget != 0:
                raise ValueError("deterministic orchestration allows no coordination inference")
        elif budget == 0:
            raise ValueError("LLM-based orchestration requires a positive coordination budget")

    def _check_context_policy(self) -> None:
        agents = set(self.agent_ids)
        constrained = {item.agent_id for item in self.context_policy.constraints}
        if constrained - agents:
            raise ValueError(
                f"context policy names unassigned agents {sorted(constrained - agents)}"
            )
        if agents - constrained:
            raise ValueError(f"agents {sorted(agents - constrained)} have no context constraint")
        facts = {fact.fact_id for fact in self.case_context.facts}
        for item in self.context_policy.constraints:
            for fact_id in item.fact_ids:
                if fact_id not in facts:
                    raise ValueError(f"context policy authorizes the unknown fact {fact_id!r}")
            for source in item.previous_section_sources:
                if source not in agents:
                    raise ValueError(f"context policy names the unassigned source {source!r}")

    def _check_execution_policy(self) -> None:
        unknown = self.execution_policy.referenced_agent_ids - set(self.agent_ids)
        if unknown:
            raise ValueError(f"execution policy names unassigned agents {sorted(unknown)}")

    def _check_conversation(self) -> None:
        state = self.conversation_state
        if state is None:
            return
        if (state.case_id, state.context_revision) != (
            self.case_context.case_id,
            self.case_context.revision,
        ):
            raise ValueError("conversation_state belongs to another case or context revision")
        facts = {fact.fact_id for fact in self.case_context.facts}
        artifacts = {artifact.artifact_id for artifact in self.case_context.artifacts}
        for request in state.clarification_requests:
            for fact_id in request.target_fact_ids:
                if fact_id not in facts:
                    raise ValueError(
                        f"clarification request {request.request_id!r} targets unknown fact "
                        f"{fact_id!r}"
                    )
            for artifact_id in request.response_artifact_ids:
                if artifact_id not in artifacts:
                    raise ValueError(
                        f"clarification request {request.request_id!r} cites unknown artifact "
                        f"{artifact_id!r}"
                    )

    def _check_plan(self, plan: OrchestrationPlan) -> None:
        policy = self.execution_policy
        if len(plan.steps) > policy.max_agent_executions:
            raise ValueError("initial_plan exceeds max_agent_executions")
        position: dict[str, int] = {}
        for index, step in enumerate(plan.steps):
            if self.assignment_for(step.agent_id) is None:
                raise ValueError(f"initial_plan names the unassigned agent {step.agent_id!r}")
            constraint = self.context_policy.constraint_for(step.agent_id)
            assert constraint is not None
            check_fact_selection(constraint, step.fact_ids)
            if step.previous_section_ids and not constraint.previous_section_sources:
                raise ValueError(
                    f"step {step.step_id!r} supplies previous sections that are not authorized"
                )
            for dependency in policy.dependencies_of(step.agent_id):
                if dependency.predecessor_id not in position:
                    raise ValueError(
                        f"step {step.step_id!r} precedes or lacks its required predecessor "
                        f"{dependency.predecessor_id!r}"
                    )
            position[step.agent_id] = index
        check_orderings(policy, [step.agent_id for step in plan.steps])

        planned_types = set()
        for step in plan.steps:
            assignment = self.assignment_for(step.agent_id)
            assert assignment is not None
            planned_types.add(assignment.agent.section_type)
        missing = [t for t in self.required_section_types if t not in planned_types]
        if missing:
            raise ValueError(
                f"initial_plan cannot produce the required section types {missing}"
            )


def check_fact_selection(constraint: AgentContextConstraint, fact_ids: tuple[str, ...]) -> None:
    """Check a fact selection against one agent's context constraint."""
    if constraint.fact_projection is FactProjection.FIXED:
        if fact_ids != constraint.fact_ids:
            raise ValueError(
                f"agent {constraint.agent_id!r} must receive exactly its authorized facts in order"
            )
    elif not is_subsequence(fact_ids, constraint.fact_ids):
        raise ValueError(
            f"agent {constraint.agent_id!r} receives facts outside its authorized subset or order"
        )


def check_orderings(policy: OrchestrationPolicy, agent_order: list[str]) -> None:
    position = {agent_id: index for index, agent_id in enumerate(agent_order)}
    for item in policy.ordering_constraints:
        if item.before_agent_id in position and item.after_agent_id in position:
            if position[item.before_agent_id] > position[item.after_agent_id]:
                raise ValueError(
                    f"agent {item.after_agent_id!r} must not precede {item.before_agent_id!r}"
                )
