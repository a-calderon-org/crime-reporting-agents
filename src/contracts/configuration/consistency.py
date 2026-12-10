"""Structural consistency checks across configuration objects.

Each check compares objects the caller already has. Nothing is loaded,
resolved, selected or repaired, and a passing check does not show that a
configuration can be executed.
"""

from collections.abc import Sequence

from ...domain import CaseContext
from ..models import ModelAssignment
from ..orchestration import AgentAssignment, ContextDistributionPolicy
from ..skills import SkillDefinition, SkillReference
from ._validation import (
    freeze_instances,
    require_instance,
    require_unique,
    same,
)
from .budgets import BudgetConfiguration
from .catalog import ModelCatalog
from .context import ContextConfiguration
from .enums import BudgetComparisonMode, FactAccess


def validate_model_assignments(
    catalog: ModelCatalog, assignments: Sequence[ModelAssignment]
) -> None:
    """Check the model assignments of one condition against a catalog.

    Consumer identities must be unique, and every assigned model must be exactly
    a declared and enabled catalog model.
    """
    require_instance(catalog, ModelCatalog, "catalog")
    items = freeze_instances(assignments, ModelAssignment, "assignments")
    require_unique([item.consumer_id for item in items], "consumer identifiers")
    for item in items:
        entry = catalog.entry_for(item.model)
        if entry is None:
            raise ValueError(
                f"consumer {item.consumer_id!r} is assigned a model that is not in the catalog"
            )
        if not entry.enabled:
            raise ValueError(
                f"consumer {item.consumer_id!r} is assigned the disabled model {entry.alias!r}"
            )


def validate_skill_definitions(assignments: Sequence[AgentAssignment]) -> None:
    """Reject one skill identifier and version standing for different definitions."""
    items = freeze_instances(assignments, AgentAssignment, "assignments")
    seen: dict[SkillReference, SkillDefinition] = {}
    for assignment in items:
        for skill in assignment.skills:
            first = seen.setdefault(skill.reference, skill)
            if not same(first, skill):
                raise ValueError(
                    f"skill {skill.reference.skill_id!r} version {skill.reference.version!r} "
                    "is ambiguous: its definitions differ"
                )


def validate_equivalent_budgets(budgets: Sequence[BudgetConfiguration]) -> None:
    """Check that budgets compared as equivalent are matched.

    Every budget must be ``EQUIVALENT``. Declared matched dimensions and the
    accounting scope must agree, as must every stated limit of a matched
    dimension. Unmatched dimensions may differ. A budget that has not declared
    its dimensions or limits yet is not a mismatch; completeness is checked by
    ``BudgetConfiguration.unresolved``.
    """
    items = freeze_instances(budgets, BudgetConfiguration, "budgets")
    for item in items:
        if item.mode is not BudgetComparisonMode.EQUIVALENT:
            raise ValueError(f"budget {item.configuration_id!r} is not an equivalent budget")
    declared = [item for item in items if item.matched_dimensions]
    if not declared:
        return
    dimensions = set(declared[0].matched_dimensions)
    if any(set(item.matched_dimensions) != dimensions for item in declared):
        raise ValueError("equivalent budgets declare different matched dimensions")
    scopes = {
        (item.includes_coordination_inferences, item.includes_failed_inferences) for item in items
    }
    if len(scopes) > 1:
        raise ValueError("equivalent budgets declare different accounting scopes")
    for dimension in sorted(dimensions):
        stated = {item.limits.limit(dimension) for item in declared} - {None}
        if len(stated) > 1:
            raise ValueError(f"equivalent budgets differ in the matched limit {dimension.value}")


def validate_context_policy(
    configuration: ContextConfiguration,
    case_context: CaseContext,
    policy: ContextDistributionPolicy,
) -> None:
    """Check that a case-specific policy authorizes exactly what was declared.

    The policy is supplied by the caller; none is built here. Per consumer, the
    authorized facts must be the case facts the rule covers, so the context is
    neither widened nor narrowed, and projection and previous-section sources
    must be unchanged. The order of facts is not constrained.
    """
    require_instance(configuration, ContextConfiguration, "configuration")
    require_instance(case_context, CaseContext, "case_context")
    require_instance(policy, ContextDistributionPolicy, "policy")
    declared = {rule.consumer_id for rule in configuration.rules}
    if {item.agent_id for item in policy.constraints} != declared:
        raise ValueError("the policy and the declaration cover different consumers")
    for constraint in policy.constraints:
        rule = configuration.rule_for(constraint.agent_id)
        assert rule is not None
        expected = {
            fact.fact_id
            for fact in case_context.facts
            if rule.fact_access is FactAccess.ALL_FACTS or fact.key in rule.fact_keys
        }
        if set(constraint.fact_ids) != expected:
            raise ValueError(f"the facts of {constraint.agent_id!r} differ from the declaration")
        if constraint.fact_projection is not rule.fact_projection:
            raise ValueError(
                f"the fact projection of {constraint.agent_id!r} differs from the declaration"
            )
        if set(constraint.previous_section_sources) != set(rule.previous_section_sources):
            raise ValueError(
                f"the section sources of {constraint.agent_id!r} differ from the declaration"
            )
