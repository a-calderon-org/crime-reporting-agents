"""Contract tests for budget and compatibility configuration (synthetic data only)."""

from dataclasses import FrozenInstanceError

import pytest
from synthetic_configuration import equivalent_budget, limits, natural_budget, policy

from src.contracts.configuration import (
    CompatibilityPolicy,
    ResourceDimension,
    UnsupportedParameterAction,
    validate_equivalent_budgets,
)

CALLS = ResourceDimension.TOTAL_INFERENCE_CALLS
OUTPUT = ResourceDimension.TOTAL_OUTPUT_TOKENS


def test_equivalent_and_natural_budgets():
    assert equivalent_budget().unresolved() == ()
    natural = natural_budget()
    assert natural.unresolved() == ()
    assert all(natural.limits.limit(d) is None for d in ResourceDimension)


def test_an_equivalent_budget_without_matched_dimensions_or_limits_is_incomplete():
    assert equivalent_budget(matched_dimensions=()).unresolved() == ("matched_dimensions",)
    assert equivalent_budget(matched_dimensions=(CALLS, OUTPUT)).unresolved() == (
        "limits.total_inference_calls",
    )


def test_a_natural_budget_has_no_matched_dimension():
    with pytest.raises(ValueError, match="no matched dimensions"):
        natural_budget(matched_dimensions=(OUTPUT,))
    with pytest.raises(ValueError, match="duplicate"):
        equivalent_budget(matched_dimensions=(OUTPUT, OUTPUT))


@pytest.mark.parametrize("value", [True, 1.5, "3", float("inf")])
def test_non_integer_limits_are_rejected(value):
    with pytest.raises(TypeError):
        limits(calls=value)


@pytest.mark.parametrize("value", [0, -1])
def test_non_positive_limits_are_rejected(value):
    with pytest.raises(ValueError, match="must be positive"):
        limits(output_tokens=value)


@pytest.mark.parametrize(
    "scope", ["includes_coordination_inferences", "includes_failed_inferences"]
)
def test_an_equivalent_budget_cannot_exclude_coordination_or_failed_inference(scope):
    with pytest.raises(ValueError, match="must count coordination and unsuccessful"):
        equivalent_budget(**{scope: False})
    assert getattr(natural_budget(**{scope: False}), scope) is False


def test_agent_executions_and_inference_calls_are_separate_limits():
    budget = equivalent_budget(matched_dimensions=(CALLS,), limits=limits(calls=9))
    execution = policy(max_agent_executions=3)
    assert budget.limits.total_inference_calls == 9
    assert execution.max_agent_executions == 3
    assert not hasattr(budget.limits, "max_agent_executions")


def test_matched_budgets_may_differ_in_unmatched_dimensions_only():
    first = equivalent_budget()
    second = equivalent_budget(configuration_id="other", limits=limits(7, 100, 300))
    validate_equivalent_budgets([first, second])
    with pytest.raises(ValueError, match="matched limit total_output_tokens"):
        validate_equivalent_budgets([first, equivalent_budget(limits=limits(output_tokens=301))])
    with pytest.raises(ValueError, match="different matched dimensions"):
        validate_equivalent_budgets(
            [first, equivalent_budget(matched_dimensions=(CALLS,), limits=limits(calls=3))]
        )
    with pytest.raises(ValueError, match="not an equivalent budget"):
        validate_equivalent_budgets([first, natural_budget()])


def test_silent_adjustment_is_not_configurable():
    CompatibilityPolicy(UnsupportedParameterAction.FAIL, False, True)
    with pytest.raises(ValueError, match="silent parameter adjustments"):
        CompatibilityPolicy(UnsupportedParameterAction.FAIL, True, False)


def test_budgets_are_immutable():
    dimensions = [OUTPUT]
    budget = equivalent_budget(matched_dimensions=dimensions)
    dimensions.append(CALLS)
    assert budget.matched_dimensions == (OUTPUT,)
    with pytest.raises(FrozenInstanceError):
        budget.limits.total_output_tokens = 1
