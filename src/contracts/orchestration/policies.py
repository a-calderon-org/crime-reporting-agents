"""Context distribution and execution policies.

Policies are explicit configuration data. Nothing here selects facts, builds
prompts, schedules agents, enforces budgets at run time or retries anything.
"""

from dataclasses import dataclass

from ._validation import (
    freeze_identifiers,
    freeze_instances,
    require_count,
    require_identifier,
    require_instance,
    require_unique,
)
from .enums import (
    ClarificationPolicy,
    DependencyCondition,
    FactProjection,
    FailurePropagationPolicy,
)


@dataclass(frozen=True)
class AgentContextConstraint:
    """The context one agent is authorized to receive.

    Fact distribution and access to earlier generated sections are separate.
    Full context authorizes every case fact with ``FIXED``; selective context
    authorizes a selection (``FIXED``) or permits a subset of it (``SUBSET``);
    sequential context additionally names agents whose earlier sections may be
    supplied. Earlier narrative can reveal information beyond the authorized
    facts, which experiments on context distribution have to account for.

    Attributes:
        agent_id: The authorized agent.
        fact_ids: Authorized case facts, in order, without duplicates; may be
            empty.
        fact_projection: ``FIXED`` or ``SUBSET``.
        previous_section_sources: Agents whose earlier sections may be supplied.
            Empty means that no previous section may be supplied. The agent
            itself is never a source.
    """

    agent_id: str
    fact_ids: tuple[str, ...]
    fact_projection: FactProjection
    previous_section_sources: tuple[str, ...]

    def __post_init__(self) -> None:
        require_identifier(self.agent_id, "agent_id")
        object.__setattr__(self, "fact_ids", freeze_identifiers(self.fact_ids, "fact_ids"))
        require_instance(self.fact_projection, FactProjection, "fact_projection")
        sources = freeze_identifiers(self.previous_section_sources, "previous_section_sources")
        if self.agent_id in sources:
            raise ValueError("an agent must not be a source of its own previous sections")
        object.__setattr__(self, "previous_section_sources", sources)


@dataclass(frozen=True)
class ContextDistributionPolicy:
    """Explicit per-agent context constraints, one per authorized agent."""

    constraints: tuple[AgentContextConstraint, ...]

    def __post_init__(self) -> None:
        constraints = freeze_instances(self.constraints, AgentContextConstraint, "constraints")
        if not constraints:
            raise ValueError("constraints must contain at least one agent constraint")
        require_unique([item.agent_id for item in constraints], "constraint agent identifiers")
        object.__setattr__(self, "constraints", constraints)

    def constraint_for(self, agent_id: str) -> AgentContextConstraint | None:
        """The constraint of ``agent_id``, or ``None`` when there is none."""
        return next((item for item in self.constraints if item.agent_id == agent_id), None)


@dataclass(frozen=True)
class AgentDependency:
    """``agent_id`` may execute only after ``predecessor_id`` as ``condition`` states."""

    agent_id: str
    predecessor_id: str
    condition: DependencyCondition

    def __post_init__(self) -> None:
        require_identifier(self.agent_id, "agent_id")
        require_identifier(self.predecessor_id, "predecessor_id")
        require_instance(self.condition, DependencyCondition, "condition")
        if self.agent_id == self.predecessor_id:
            raise ValueError("an agent must not depend on itself")


@dataclass(frozen=True)
class OrderingConstraint:
    """When both agents execute, ``before_agent_id`` executes first.

    It does not require either agent to execute; that is a dependency.
    """

    before_agent_id: str
    after_agent_id: str

    def __post_init__(self) -> None:
        require_identifier(self.before_agent_id, "before_agent_id")
        require_identifier(self.after_agent_id, "after_agent_id")
        if self.before_agent_id == self.after_agent_id:
            raise ValueError("an ordering constraint must name two different agents")


@dataclass(frozen=True)
class OrchestrationPolicy:
    """Explicit execution limits and coordination policies.

    ``max_agent_executions`` counts agent executions, not model inferences: one
    agent execution may involve several inference responses. It is neither an
    inference-call nor a token budget. ``max_coordination_inferences`` counts
    coordination model responses, successful or not, separately from agent
    inference responses. There is no implicit unlimited value. These are the
    orchestration-specific execution limits only: aggregate and matched budgets,
    token limits included, are declared by the configuration contracts
    (``BudgetConfiguration``). Neither is enforced at run time here, and the
    resources a run actually uses are not accounted for.

    Attributes:
        max_agent_executions: Positive limit; each agent executes at most once.
        max_coordination_inferences: Non-negative limit. Its relation to the
            strategy is checked against the orchestration request.
        clarification_policy: Effect of open clarification requests.
        failure_policy: What may follow a ``PARTIAL`` or ``FAILED`` agent.
        dependencies: Explicit agent dependencies without duplicates.
        ordering_constraints: Explicit ordering restrictions without duplicates.
    """

    max_agent_executions: int
    max_coordination_inferences: int
    clarification_policy: ClarificationPolicy
    failure_policy: FailurePropagationPolicy
    dependencies: tuple[AgentDependency, ...]
    ordering_constraints: tuple[OrderingConstraint, ...]

    def __post_init__(self) -> None:
        require_count(self.max_agent_executions, "max_agent_executions", positive=True)
        require_count(
            self.max_coordination_inferences, "max_coordination_inferences", positive=False
        )
        require_instance(self.clarification_policy, ClarificationPolicy, "clarification_policy")
        require_instance(self.failure_policy, FailurePropagationPolicy, "failure_policy")

        dependencies = freeze_instances(self.dependencies, AgentDependency, "dependencies")
        require_unique(
            [(item.agent_id, item.predecessor_id) for item in dependencies], "dependencies"
        )
        orderings = freeze_instances(
            self.ordering_constraints, OrderingConstraint, "ordering_constraints"
        )
        require_unique(
            [(item.before_agent_id, item.after_agent_id) for item in orderings],
            "ordering_constraints",
        )
        object.__setattr__(self, "dependencies", dependencies)
        object.__setattr__(self, "ordering_constraints", orderings)
        _reject_cycles(
            [(item.predecessor_id, item.agent_id) for item in dependencies]
            + [(item.before_agent_id, item.after_agent_id) for item in orderings]
        )

    @property
    def referenced_agent_ids(self) -> frozenset[str]:
        """Every agent named by a dependency or ordering constraint."""
        named: set[str] = set()
        for item in self.dependencies:
            named.update((item.agent_id, item.predecessor_id))
        for order in self.ordering_constraints:
            named.update((order.before_agent_id, order.after_agent_id))
        return frozenset(named)

    def dependencies_of(self, agent_id: str) -> tuple[AgentDependency, ...]:
        """The dependencies declared for ``agent_id``."""
        return tuple(item for item in self.dependencies if item.agent_id == agent_id)


def _reject_cycles(edges: list[tuple[str, str]]) -> None:
    """Reject cycles in the precedence graph of dependencies and orderings."""
    successors: dict[str, list[str]] = {}
    for first, then in edges:
        successors.setdefault(first, []).append(then)
        successors.setdefault(then, [])
    finished: set[str] = set()
    for start in successors:
        if start in finished:
            continue
        path = [start]
        on_path = {start}
        pending = [iter(successors[start])]
        while pending:
            child = next(pending[-1], None)
            if child is None:
                node = path.pop()
                on_path.discard(node)
                finished.add(node)
                pending.pop()
            elif child in on_path:
                raise ValueError(f"agent dependencies and orderings are cyclic through {child!r}")
            elif child not in finished:
                path.append(child)
                on_path.add(child)
                pending.append(iter(successors[child]))
