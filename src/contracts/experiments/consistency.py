"""Structural consistency of comparisons between conditions.

The checks show whether a comparison is declared faithfully. They do not show
that a design is statistically sound, and they run nothing.
"""

from collections.abc import Callable, Sequence
from typing import Any

from ..configuration import BudgetComparisonMode, validate_equivalent_budgets
from ..configuration import ConfigurationStatus as Status
from ._validation import freeze_instances, require_instance, same
from .comparisons import ComparisonDeclaration
from .conditions import ExperimentCondition
from .enums import ExperimentalFactor


def _by_consumer(pairs: list[tuple[str, Any]]) -> tuple[Any, ...]:
    """One shared value, or the value of each consumer.

    A value shared by every consumer compares equal across architectures with
    differently named consumers.
    """
    if pairs and all(same(value, pairs[0][1]) for _, value in pairs):
        return ("shared", pairs[0][1])
    return ("per_consumer", tuple(sorted(pairs, key=lambda pair: pair[0])))


def _decomposition(condition: ExperimentCondition) -> object:
    architecture = condition.architecture
    if architecture.is_monolithic:
        generation = architecture.generation
        return ("monolithic", None if generation is None else generation.generator_id)
    agents = sorted((item.agent for item in architecture.agent_assignments), key=_agent_id)
    return ("multi_agent", tuple(sorted(architecture.agent_ids)), tuple(agents))


def _agent_id(agent: Any) -> str:
    return agent.agent_id


def _roles(condition: ExperimentCondition) -> object:
    """The report-generation responsibilities that correspond between conditions.

    Unlike the decomposition signature it ignores descriptor versions, so a new
    agent version does not make a role a different one.
    """
    architecture = condition.architecture
    if architecture.is_monolithic:
        return _decomposition(condition)
    return tuple(
        sorted((item.agent_id, item.agent.section_type) for item in architecture.agent_assignments)
    )


def _models(condition: ExperimentCondition) -> object:
    assignments = condition.architecture.generation_assignments
    return _by_consumer([(item.consumer_id, item.model) for item in assignments])


def _parameters(condition: ExperimentCondition) -> object:
    assignments = condition.architecture.generation_assignments
    return _by_consumer([(item.consumer_id, item.parameters) for item in assignments])


def _instructions(condition: ExperimentCondition) -> object:
    architecture = condition.architecture
    if architecture.generation is not None:
        generation = architecture.generation
        return _by_consumer([(generation.generator_id, generation.instructions)])
    return _by_consumer(
        [(item.agent_id, item.instructions) for item in architecture.agent_assignments]
    )


def _skills(condition: ExperimentCondition) -> object:
    architecture = condition.architecture
    assigned = sorted(
        (item.agent_id, item.skills) for item in architecture.agent_assignments if item.skills
    )
    return (architecture.skill_mode, tuple(assigned))


def _orchestration(condition: ExperimentCondition) -> object:
    orchestrator = condition.architecture.orchestrator
    policy = condition.architecture.execution_policy
    limits = None
    if policy is not None:
        # The clarification policy is part of the conversation factor.
        limits = (
            policy.max_agent_executions,
            policy.max_coordination_inferences,
            policy.failure_policy,
            tuple(sorted(policy.dependencies, key=lambda d: (d.agent_id, d.predecessor_id))),
            tuple(
                sorted(
                    policy.ordering_constraints,
                    key=lambda o: (o.before_agent_id, o.after_agent_id),
                )
            ),
        )
    return (orchestrator, limits)


def _context(condition: ExperimentCondition) -> object:
    context = condition.architecture.context
    if context is None:
        return None
    return _by_consumer(
        [
            (
                rule.consumer_id,
                (
                    rule.fact_access,
                    # Authorization is by membership; the stored order is not changed.
                    tuple(sorted(rule.fact_keys)),
                    rule.fact_projection,
                    tuple(sorted(rule.previous_section_sources)),
                ),
            )
            for rule in context.rules
        ]
    )


def _budget(condition: ExperimentCondition) -> object:
    budget = condition.budget
    if budget is None:
        return None
    return (
        budget.mode,
        tuple(sorted(budget.matched_dimensions)),
        budget.limits,
        budget.includes_coordination_inferences,
        budget.includes_failed_inferences,
    )


def _parameter_policy(condition: ExperimentCondition) -> object:
    selection = condition.parameter_selection
    declared = None
    if selection is not None:
        declared = (
            selection.selection_dataset,
            selection.max_trials_per_model,
            selection.search_method,
            selection.objective_metric,
        )
    return (condition.compatibility, declared)


def _seeds(condition: ExperimentCondition) -> object:
    repetition = condition.repetition
    if repetition is None:
        return None
    return (
        tuple(sorted(repetition.seeds)),
        repetition.repetitions_per_seed,
        repetition.seed_application,
    )


_SIGNATURES: dict[ExperimentalFactor, Callable[[ExperimentCondition], object]] = {
    ExperimentalFactor.AGENT_DECOMPOSITION: _decomposition,
    ExperimentalFactor.REPORT_STRUCTURE: lambda c: c.architecture.required_section_types,
    ExperimentalFactor.MODEL_ASSIGNMENT: _models,
    ExperimentalFactor.INFERENCE_PARAMETERS: _parameters,
    ExperimentalFactor.INSTRUCTIONS: _instructions,
    ExperimentalFactor.SKILLS: _skills,
    ExperimentalFactor.ORCHESTRATION: _orchestration,
    ExperimentalFactor.CONTEXT_DISTRIBUTION: _context,
    ExperimentalFactor.COMPUTATIONAL_BUDGET: _budget,
    ExperimentalFactor.CONVERSATION: lambda c: c.conversation,
    ExperimentalFactor.PARAMETER_POLICY: _parameter_policy,
    ExperimentalFactor.DATASET: lambda c: c.dataset,
    ExperimentalFactor.SEEDS_AND_REPETITIONS: _seeds,
}


def differing_factors(
    conditions: Sequence[ExperimentCondition],
) -> frozenset[ExperimentalFactor]:
    """The factors whose configured values are not the same in every condition.

    The budget factor compares complete budgets. Configuration identifiers,
    versions and authorization references are not part of any factor.
    """
    items = freeze_instances(conditions, ExperimentCondition, "conditions")
    return frozenset(
        factor
        for factor, signature in _SIGNATURES.items()
        if any(not same(signature(items[0]), signature(item)) for item in items[1:])
    )


def validate_comparison(
    comparison: ComparisonDeclaration, conditions: Sequence[ExperimentCondition]
) -> None:
    """Check one comparison against the conditions it names.

    Budget kinds, matched limits and search budgets are always checked on what
    is stated. Budgets are matched whenever every named condition declares an
    equivalent budget, whether or not ``budget_mode`` says so. Once every named
    condition is ``READY``, the declared factors must be exactly the differing
    ones, and among the conditions without authorized model overrides the
    parameters of a role must not depend on the model.
    """
    require_instance(comparison, ComparisonDeclaration, "comparison")
    items = freeze_instances(conditions, ExperimentCondition, "conditions")
    by_id = {item.condition_id: item for item in items}
    unknown = [name for name in comparison.condition_ids if name not in by_id]
    if unknown:
        raise ValueError(f"comparison names unknown conditions {unknown}")
    selected = [by_id[name] for name in comparison.condition_ids]

    _check_budgets(comparison, selected)
    _check_search_budgets(selected)
    if any(item.configuration_status is not Status.READY for item in selected):
        return

    observed = differing_factors(selected)
    declared = frozenset(comparison.varied_factors)
    if observed - declared:
        raise ValueError(
            f"comparison {comparison.comparison_id!r} has undeclared differences "
            f"{sorted(observed - declared)}"
        )
    if declared - observed:
        raise ValueError(
            f"comparison {comparison.comparison_id!r} declares factors that do not differ "
            f"{sorted(declared - observed)}"
        )
    _check_shared_parameters(selected)


def _check_budgets(
    comparison: ComparisonDeclaration, conditions: list[ExperimentCondition]
) -> None:
    mode = comparison.budget_mode
    budgets = [item.budget for item in conditions if item.budget is not None]
    if mode is not None and any(budget.mode is not mode for budget in budgets):
        raise ValueError(f"every budget in this comparison must be {mode.value}")
    all_equivalent = all(
        item.budget is not None and item.budget.mode is BudgetComparisonMode.EQUIVALENT
        for item in conditions
    )
    if mode is BudgetComparisonMode.EQUIVALENT or all_equivalent:
        validate_equivalent_budgets(budgets)


def _check_search_budgets(conditions: list[ExperimentCondition]) -> None:
    selections = [c.parameter_selection for c in conditions if c.parameter_selection is not None]
    for name in ("max_trials_per_model", "selection_dataset"):
        stated = [value for s in selections if (value := getattr(s, name)) is not None]
        if any(not same(stated[0], value) for value in stated[1:]):
            raise ValueError(f"compared parameter selections differ in {name}")


def _check_shared_parameters(conditions: list[ExperimentCondition]) -> None:
    """Without overrides, each model assignment of the same roles gets the same parameters."""
    controlled = [
        item
        for item in conditions
        if item.compatibility is not None and not item.compatibility.model_overrides
    ]
    groups: list[tuple[object, object, list[object]]] = []
    for item in controlled:
        shape, models = _roles(item), _models(item)
        for group_shape, group_models, parameters in groups:
            if same(shape, group_shape) and same(models, group_models):
                parameters.append(_parameters(item))
                break
        else:
            groups.append((shape, models, [_parameters(item)]))
    for shape, _, parameters in groups:
        for other_shape, _, others in groups:
            if same(shape, other_shape) and not all(
                any(same(value, other) for other in others) for value in parameters
            ):
                raise ValueError(
                    "unauthorized model-specific override: the compared models do not share "
                    "their inference parameters"
                )
