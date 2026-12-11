"""What the evidence shows about the configured budget.

The configured mode, matched dimensions, limits and accounting scope are those
of ``BudgetConfiguration``. Assessments are derived, never stored. Nothing is
enforced, and equal token limits do not establish equal computational cost.
"""

from dataclasses import dataclass

from ..configuration import BudgetConfiguration, ResourceDimension
from ..models import InferenceOutcome, MeasurementScope
from .enums import BudgetCompliance, ConsumerRole, MeasurementCoverage, TokenDimension
from .inference import InferenceEvidence
from .measurements import ResourceEvidence

# An absent or unknown measurement scope supports no conclusion about a budget.
KNOWN_MEASUREMENT_SCOPES = (
    MeasurementScope.PROVIDER_EXECUTION,
    MeasurementScope.END_TO_END_REQUEST,
)

_TOKENS = {
    ResourceDimension.TOTAL_INPUT_TOKENS: TokenDimension.INPUT,
    ResourceDimension.TOTAL_OUTPUT_TOKENS: TokenDimension.OUTPUT,
}


@dataclass(frozen=True)
class BudgetAssessment:
    """One configured limit against the observed consumption.

    ``WITHIN_LIMIT`` needs complete coverage of exactly the budget's accounting
    scope, from per-call evidence or from an independent total.
    ``EXCEEDED`` needs only an observed amount above the limit: a supplied total,
    even a partial one, or a single call. Calls are not added up here, so an
    excess that appears only in a sum needs a supplied total. Everything else is
    ``UNCONFIRMED``.

    A token measurement whose measurement scope is unknown or absent stays in the
    record but supports no conclusion, however complete its call coverage: it can neither
    confirm compliance nor show exceedance, and it does not disturb what other
    evidence establishes. Both known scopes are eligible, since a budget declares
    none; this does not make them equivalent. Call counts have no measurement
    scope.

    Attributes:
        dimension: Limited resource.
        limit: Configured ceiling.
        observed: Consumption in the budget's scope from evidence eligible for
            assessment, or ``None``.
        coverage: Coverage of ``observed``.
        compliance: What the evidence establishes.
    """

    dimension: ResourceDimension
    limit: int
    observed: int | None
    coverage: MeasurementCoverage
    compliance: BudgetCompliance


def in_accounting_scope(
    inference: InferenceEvidence, roles: tuple[ConsumerRole, ...], unsuccessful: bool
) -> bool:
    """Whether a call counts under the given accounting scope."""
    if inference.role not in roles:
        return False
    return unsuccessful or inference.outcome is InferenceOutcome.SUCCESS


def budget_roles(budget: BudgetConfiguration) -> tuple[ConsumerRole, ...]:
    """The roles a configured budget accounts for.

    A budget limits report generation and, when it says so, coordination. It
    never extends to input processing or conversation handling.
    """
    if budget.includes_coordination_inferences:
        return (ConsumerRole.REPORT_GENERATION, ConsumerRole.COORDINATION)
    return (ConsumerRole.REPORT_GENERATION,)


def assess_budget(
    budget: BudgetConfiguration,
    resources: ResourceEvidence,
    inferences: tuple[InferenceEvidence, ...],
) -> tuple[BudgetAssessment, ...]:
    """Assess every stated limit of ``budget``."""
    roles = budget_roles(budget)
    unsuccessful = budget.includes_failed_inferences
    scope = (roles, unsuccessful)
    assessments = []
    for dimension in ResourceDimension:
        limit = budget.limits.limit(dimension)
        if limit is None:
            continue
        if dimension is ResourceDimension.TOTAL_INFERENCE_CALLS:
            coverage = resources.inference_coverage
            calls = sum(in_accounting_scope(item, *scope) for item in inferences)
            observed = None if coverage is MeasurementCoverage.UNAVAILABLE else calls
            lower_bound = observed
        else:
            totals = [
                t
                for t in resources.token_totals
                if t.dimension is _TOKENS[dimension]
                and t.measurement_scope in KNOWN_MEASUREMENT_SCOPES
            ]
            exact = [
                t
                for t in totals
                if set(t.roles) == set(roles)
                and t.includes_unsuccessful == unsuccessful
                and t.count is not None
            ]
            complete = [t for t in exact if t.coverage is MeasurementCoverage.COMPLETE]
            chosen = max(complete or exact, key=lambda t: t.count, default=None)
            observed = None if chosen is None else chosen.count
            coverage = MeasurementCoverage.UNAVAILABLE if chosen is None else chosen.coverage
            # Neither one call nor a sum over a narrower scope can exceed the
            # consumption of the budget's scope, so both are lower bounds.
            bounds = [
                t.count
                for t in totals
                if t.count is not None
                and set(t.roles) <= set(roles)
                and t.includes_unsuccessful <= unsuccessful
            ]
            bounds += [
                measurement.count
                for item in inferences
                if in_accounting_scope(item, *scope)
                and (measurement := getattr(item.usage, _TOKENS[dimension].value)) is not None
                and measurement.scope in KNOWN_MEASUREMENT_SCOPES
            ]
            lower_bound = max(bounds, default=None)
        if lower_bound is not None and lower_bound > limit:
            compliance = BudgetCompliance.EXCEEDED
        elif coverage is MeasurementCoverage.COMPLETE:
            compliance = BudgetCompliance.WITHIN_LIMIT
        else:
            compliance = BudgetCompliance.UNCONFIRMED
        assessments.append(BudgetAssessment(dimension, limit, observed, coverage, compliance))
    return tuple(assessments)
