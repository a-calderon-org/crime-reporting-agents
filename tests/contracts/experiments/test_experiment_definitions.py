"""Contract tests for experiment definitions and comparisons (synthetic data only)."""

from dataclasses import FrozenInstanceError, replace

import pytest
from synthetic_experiments import (
    MODEL_C,
    compatibility,
    condition,
    experiment,
    repetition,
    selection,
)
from synthetic_configuration import (
    DISABLED_MODEL,
    MODEL_A,
    MODEL_B,
    AGENTS,
    agent_assignment,
    assignments,
    catalog,
    conversation,
    equivalent_budget,
    limits,
    llm_based,
    monolithic,
    multi_agent,
    multi_model,
    natural_budget,
    policy,
    rule,
    skill,
)

from src.contracts.configuration import (
    BudgetComparisonMode,
    ConfigurationStatus,
    ContextConfiguration,
    FactAccess,
    ResourceDimension,
    SkillMode,
)
from src.contracts.experiments import (
    ComparisonDeclaration,
    ExperimentalFactor,
    differing_factors,
)
from src.contracts.inputs import LanguagePolicy
from src.contracts.models import InferenceParameters
from src.contracts.orchestration import FactProjection

DRAFT = ConfigurationStatus.DRAFT
EQUIVALENT = BudgetComparisonMode.EQUIVALENT
FACTOR = ExperimentalFactor


def compare(*factors, ids=("base", "other"), budget_mode=EQUIVALENT):
    return ComparisonDeclaration("comparison", ids, factors, budget_mode)


def variant(**changes):
    return condition("other", **changes)


def model_b(**changes):
    return multi_agent(
        configuration_id="multi-b",
        agent_assignments=assignments(MODEL_C, MODEL_C, MODEL_C, **changes),
    )


# --- identity, references and completeness ------------------------------------------


def test_identifiers_are_unique_and_versioned():
    with pytest.raises(ValueError, match="condition identifiers"):
        experiment(condition(), condition())
    with pytest.raises(ValueError, match="comparison identifiers"):
        experiment(
            condition(),
            variant(architecture=model_b()),
            comparisons=(compare(FACTOR.MODEL_ASSIGNMENT), compare(FACTOR.MODEL_ASSIGNMENT)),
        )
    with pytest.raises(ValueError):
        experiment(version="")
    with pytest.raises(ValueError, match="unknown conditions"):
        experiment(comparisons=(compare(FACTOR.SKILLS),))


def test_conditions_may_assign_only_declared_and_enabled_models():
    disabled = multi_model(agent_assignments=assignments(MODEL_A, DISABLED_MODEL, MODEL_A))
    with pytest.raises(ValueError, match="disabled model"):
        experiment(condition(architecture=disabled))
    with pytest.raises(ValueError, match="disabled model"):
        experiment(
            condition(architecture=disabled, configuration_status=DRAFT),
            configuration_status=DRAFT,
        )
    narrow = catalog(entries=catalog().entries[1:])
    with pytest.raises(ValueError, match="not in the catalog"):
        experiment(model_catalog=narrow)


def test_one_configuration_version_stands_for_one_content():
    shorter = multi_agent(required_section_types=("introduction",))
    with pytest.raises(ValueError, match="two different contents"):
        experiment(condition(), variant(architecture=shorter))
    with pytest.raises(ValueError, match="two different contents"):
        experiment(condition(), variant(budget=equivalent_budget(limits=limits(output_tokens=1))))


def test_a_ready_experiment_needs_a_catalog_and_ready_conditions():
    with pytest.raises(ValueError, match="model_catalog"):
        experiment(model_catalog=None)
    with pytest.raises(ValueError, match="conditions.base"):
        experiment(condition(configuration_status=DRAFT))
    draft = experiment(conditions=(), model_catalog=None, configuration_status=DRAFT)
    assert draft.unresolved() == ("model_catalog", "conditions")
    with pytest.raises(FrozenInstanceError):
        draft.configuration_status = ConfigurationStatus.READY


# --- independent variation of one factor --------------------------------------------


def skills_enabled():
    return multi_agent(
        configuration_id="multi-skills",
        skill_mode=SkillMode.ENABLED,
        agent_assignments=assignments(skills=(skill(),)),
    )


def llm_orchestrated():
    return multi_agent(
        configuration_id="multi-llm",
        orchestrator=llm_based(),
        execution_policy=policy(max_coordination_inferences=3),
    )


def sequential():
    return multi_agent(
        configuration_id="multi-sequential",
        context=ContextConfiguration(
            (
                rule("introduction"),
                rule("development", previous_section_sources=("introduction",)),
                rule("conclusion", previous_section_sources=("introduction", "development")),
            )
        ),
    )


@pytest.mark.parametrize(
    "factor, changes",
    [
        (FACTOR.MODEL_ASSIGNMENT, {"architecture": model_b()}),
        (FACTOR.MODEL_ASSIGNMENT, {"architecture": multi_model()}),
        (FACTOR.SKILLS, {"architecture": skills_enabled()}),
        (FACTOR.ORCHESTRATION, {"architecture": llm_orchestrated()}),
        (FACTOR.CONTEXT_DISTRIBUTION, {"architecture": sequential()}),
        (
            FACTOR.CONVERSATION,
            {"conversation": conversation(language_policy=LanguagePolicy(("es",), "es", "es"))},
        ),
        (FACTOR.SEEDS_AND_REPETITIONS, {"repetition": repetition(seeds=(3,))}),
    ],
)
def test_each_factor_can_vary_on_its_own(factor, changes):
    conditions = (condition(), variant(**changes))
    assert differing_factors(conditions) == {factor}
    experiment(*conditions, comparisons=(compare(factor),))


def test_an_undeclared_difference_defeats_the_comparison():
    changed = variant(architecture=skills_enabled(), repetition=repetition(seeds=(3,)))
    with pytest.raises(ValueError, match="undeclared differences"):
        experiment(condition(), changed, comparisons=(compare(FACTOR.SKILLS),))
    experiment(
        condition(),
        changed,
        comparisons=(compare(FACTOR.SKILLS, FACTOR.SEEDS_AND_REPETITIONS),),
    )


def test_a_factor_that_does_not_differ_cannot_be_declared():
    with pytest.raises(ValueError, match="do not differ"):
        experiment(
            condition(),
            variant(architecture=model_b()),
            comparisons=(compare(FACTOR.MODEL_ASSIGNMENT, FACTOR.SKILLS),),
        )


def test_baseline_and_multi_agent_differ_in_several_factors_but_share_the_model():
    baseline = variant(architecture=monolithic())
    expected = {
        FACTOR.AGENT_DECOMPOSITION,
        FACTOR.INSTRUCTIONS,
        FACTOR.ORCHESTRATION,
    }
    assert differing_factors((condition(), baseline)) == expected
    experiment(condition(), baseline, comparisons=(compare(*expected),))


# --- shared parameters across compared models ---------------------------------------


def test_compared_models_share_parameters_unless_overrides_are_authorized():
    hotter = InferenceParameters(temperature=0.8, max_output_tokens=64)
    changed = variant(architecture=model_b(parameters=hotter))
    declared = compare(FACTOR.MODEL_ASSIGNMENT, FACTOR.INFERENCE_PARAMETERS)
    with pytest.raises(ValueError, match="unauthorized model-specific override"):
        experiment(condition(), changed, comparisons=(declared,))


def test_a_crossed_model_and_temperature_design_needs_no_override():
    hotter = InferenceParameters(temperature=0.8, max_output_tokens=64)
    conditions = (
        condition("a-low"),
        condition(
            "a-high",
            architecture=multi_agent(
                configuration_id="a-high", agent_assignments=assignments(parameters=hotter)
            ),
        ),
        condition("b-low", architecture=model_b()),
        condition(
            "b-high",
            architecture=multi_agent(
                configuration_id="b-high",
                agent_assignments=assignments(*(MODEL_C,) * 3, parameters=hotter),
            ),
        ),
    )
    declared = compare(
        FACTOR.MODEL_ASSIGNMENT,
        FACTOR.INFERENCE_PARAMETERS,
        ids=tuple(item.condition_id for item in conditions),
    )
    experiment(*conditions, comparisons=(declared,))


def test_model_optimized_conditions_need_equal_search_budgets():
    overrides = compatibility(model_overrides=True)
    hotter = InferenceParameters(temperature=0.8, max_output_tokens=64)
    first = condition(compatibility=overrides, parameter_selection=selection())
    second = variant(
        architecture=model_b(parameters=hotter),
        compatibility=overrides,
        parameter_selection=selection(authorization_reference="decision-2"),
    )
    declared = compare(FACTOR.MODEL_ASSIGNMENT, FACTOR.INFERENCE_PARAMETERS)
    experiment(first, second, comparisons=(declared,))
    unequal = variant(
        architecture=model_b(parameters=hotter),
        compatibility=overrides,
        parameter_selection=selection(max_trials_per_model=9),
    )
    with pytest.raises(ValueError, match="differ in max_trials_per_model"):
        experiment(first, unequal, comparisons=(declared,))


# --- per-role parameters in controlled substitutions ----------------------------------

ROLE_LIMITS = (500, 2000, 500)


def roles(configuration_id, models, limits_=ROLE_LIMITS, build=multi_agent, version="1"):
    """Agents with their own output limit; the numbers are illustrative fixtures."""
    agents = []
    for agent_id, model, limit in zip(AGENTS, models, limits_):
        parameters = InferenceParameters(temperature=0.3, max_output_tokens=limit)
        item = agent_assignment(agent_id, model, parameters)
        if version != "1":
            item = replace(item, agent=replace(item.agent, version=version))
        agents.append(item)
    return build(configuration_id=configuration_id, agent_assignments=tuple(agents))


ON_A = (MODEL_A,) * 3
ON_C = (MODEL_C,) * 3
SUBSTITUTION = (FACTOR.MODEL_ASSIGNMENT,)
BOTH = (FACTOR.MODEL_ASSIGNMENT, FACTOR.INFERENCE_PARAMETERS)


def paired(first, second, *factors, **second_changes):
    return experiment(
        condition(architecture=first),
        variant(architecture=second, **second_changes),
        comparisons=(compare(*factors),),
    )


def test_a_substitution_keeps_the_parameters_of_each_role():
    paired(roles("a", ON_A), roles("c", ON_C), *SUBSTITUTION)
    first = roles("mixed-1", (MODEL_A, MODEL_C, MODEL_A), build=multi_model)
    second = roles("mixed-2", (MODEL_C, MODEL_A, MODEL_C), build=multi_model)
    paired(first, second, *SUBSTITUTION)


def test_a_changed_role_limit_is_not_accepted_with_a_substitution():
    changed = roles("c", ON_C, (500, 3000, 500))
    with pytest.raises(ValueError, match="undeclared differences"):
        paired(roles("a", ON_A), changed, *SUBSTITUTION)
    with pytest.raises(ValueError, match="unauthorized model-specific override"):
        paired(roles("a", ON_A), changed, *BOTH)


def test_a_role_parameter_sweep_on_one_assignment_is_a_declared_factor():
    changed = roles("a-long", ON_A, (500, 3000, 500))
    paired(roles("a", ON_A), changed, FACTOR.INFERENCE_PARAMETERS)
    with pytest.raises(ValueError, match="undeclared differences"):
        paired(roles("a", ON_A), changed, FACTOR.SKILLS)


def test_a_new_agent_version_does_not_hide_a_model_specific_override():
    changed = roles("c", ON_C, (500, 3000, 500), version="2")
    with pytest.raises(ValueError, match="unauthorized model-specific override"):
        paired(roles("a", ON_A), changed, *BOTH, FACTOR.AGENT_DECOMPOSITION)


def test_an_authorized_condition_does_not_license_overrides_between_the_others():
    optimized = condition(
        "optimized",
        architecture=roles("opt", ON_A, (600, 2000, 500)),
        compatibility=compatibility(model_overrides=True),
        parameter_selection=selection(),
    )
    declared = compare(*BOTH, FACTOR.PARAMETER_POLICY, ids=("base", "other", "optimized"))
    with pytest.raises(ValueError, match="unauthorized model-specific override"):
        experiment(
            condition(architecture=roles("a", ON_A)),
            variant(architecture=roles("c", ON_C, (500, 3000, 500))),
            optimized,
            comparisons=(declared,),
        )


@pytest.mark.parametrize("name", ["search_method", "objective_metric"])
def test_a_different_search_method_or_objective_is_a_visible_difference(name):
    overrides = compatibility(model_overrides=True)
    first = condition(compatibility=overrides, parameter_selection=selection())
    second = variant(
        compatibility=overrides, parameter_selection=selection(**{name: "synthetic_other"})
    )
    assert differing_factors((first, second)) == {FACTOR.PARAMETER_POLICY}
    with pytest.raises(ValueError, match="undeclared differences"):
        experiment(first, second, comparisons=(compare(FACTOR.SKILLS),))
    experiment(first, second, comparisons=(compare(FACTOR.PARAMETER_POLICY),))


# --- budgets in comparisons ---------------------------------------------------------


def test_equivalent_comparisons_reject_mismatched_limits_even_in_drafts():
    mismatched = equivalent_budget(configuration_id="other", limits=limits(output_tokens=999))
    for status in ConfigurationStatus:
        with pytest.raises(ValueError, match="matched limit"):
            experiment(
                condition(configuration_status=status),
                variant(
                    configuration_status=status, architecture=model_b(), budget=mismatched
                ),
                configuration_status=status,
                comparisons=(compare(FACTOR.MODEL_ASSIGNMENT),),
            )


def budgeted(first_limits, second_limits, *factors):
    return experiment(
        condition(budget=equivalent_budget(limits=first_limits)),
        variant(
            architecture=model_b(),
            budget=equivalent_budget(configuration_id="other", version="2", limits=second_limits),
        ),
        comparisons=(compare(FACTOR.MODEL_ASSIGNMENT, *factors),),
    )


SMALL = limits(input_tokens=6000, output_tokens=3000)
LARGE = limits(input_tokens=18000, output_tokens=3000)
BUDGET = FACTOR.COMPUTATIONAL_BUDGET


def test_equal_limits_under_other_identifiers_are_not_a_budget_difference():
    budgeted(SMALL, SMALL)
    with pytest.raises(ValueError, match="do not differ"):
        budgeted(SMALL, SMALL, BUDGET)


@pytest.mark.parametrize(
    "first, second",
    [(SMALL, LARGE), (limits(output_tokens=3000), SMALL)],
    ids=["different", "unspecified_and_finite"],
)
def test_unmatched_limit_differences_must_be_declared(first, second):
    with pytest.raises(ValueError, match="undeclared differences .*computational_budget"):
        budgeted(first, second)
    budgeted(first, second, BUDGET)


def test_declaring_the_budget_does_not_excuse_a_matched_mismatch():
    with pytest.raises(ValueError, match="matched limit total_output_tokens"):
        budgeted(SMALL, limits(input_tokens=6000, output_tokens=2999), BUDGET)


def test_an_equivalent_comparison_rejects_a_budget_with_another_accounting_scope():
    narrow = natural_budget(includes_failed_inferences=False)
    with pytest.raises(ValueError, match="must be equivalent"):
        experiment(
            condition(),
            variant(architecture=model_b(), budget=narrow),
            comparisons=(compare(FACTOR.MODEL_ASSIGNMENT, BUDGET),),
        )


def test_natural_comparisons_report_different_native_limits():
    first = condition(budget=natural_budget())
    second = variant(
        architecture=model_b(),
        budget=natural_budget(configuration_id="other", limits=limits(calls=5)),
    )
    natural = BudgetComparisonMode.NATURAL
    with pytest.raises(ValueError, match="undeclared differences"):
        experiment(
            first,
            second,
            comparisons=(compare(FACTOR.MODEL_ASSIGNMENT, budget_mode=natural),),
        )
    declared = compare(
        FACTOR.MODEL_ASSIGNMENT, FACTOR.COMPUTATIONAL_BUDGET, budget_mode=natural
    )
    experiment(first, second, comparisons=(declared,))
    with pytest.raises(ValueError, match="must be natural"):
        experiment(condition(), second, comparisons=(declared,))


def test_the_kind_of_budget_can_itself_be_varied():
    conditions = (condition(), variant(budget=natural_budget()))
    declared = compare(FACTOR.COMPUTATIONAL_BUDGET, budget_mode=None)
    experiment(*conditions, comparisons=(declared,))


def unset_mode(first_budget, second_budget, *factors, second=None, status=None):
    """Two conditions compared without stating a budget mode."""
    status = status or ConfigurationStatus.READY
    return experiment(
        condition(budget=first_budget, configuration_status=status),
        variant(
            budget=second_budget,
            architecture=second or multi_agent(),
            configuration_status=status,
        ),
        configuration_status=status,
        comparisons=(compare(*factors, budget_mode=None),),
    )


def other_budget(**changes):
    return equivalent_budget(configuration_id="other", **changes)


@pytest.mark.parametrize(
    "factor", [BUDGET, FACTOR.SKILLS], ids=["budget_declared", "budget_not_declared"]
)
def test_an_unset_budget_mode_still_rejects_different_matched_limits(factor):
    mismatched = other_budget(limits=limits(output_tokens=999))
    with pytest.raises(ValueError, match="matched limit total_output_tokens"):
        unset_mode(equivalent_budget(), mismatched, factor)


def test_an_unset_budget_mode_still_rejects_different_matched_dimensions():
    calls = other_budget(
        matched_dimensions=(ResourceDimension.TOTAL_INFERENCE_CALLS,), limits=limits(calls=3)
    )
    with pytest.raises(ValueError, match="different matched dimensions"):
        unset_mode(equivalent_budget(), calls, BUDGET)


def test_an_unset_budget_mode_accepts_matched_equivalent_budgets():
    unset_mode(equivalent_budget(), other_budget(), FACTOR.MODEL_ASSIGNMENT, second=model_b())
    unset_mode(equivalent_budget(limits=SMALL), other_budget(limits=LARGE), BUDGET)


def test_an_unset_budget_mode_accepts_a_mixed_comparison():
    native = natural_budget(limits=limits(output_tokens=999))
    unset_mode(equivalent_budget(), native, BUDGET)


def test_an_unset_budget_mode_leaves_an_incomplete_draft_budget_open():
    undecided = other_budget(matched_dimensions=(), limits=limits(output_tokens=999))
    unset_mode(equivalent_budget(), undecided, BUDGET, status=DRAFT)


# --- fact keys in context comparisons -------------------------------------------------

KEYS = ("location", "time")
CONTEXT = FACTOR.CONTEXT_DISTRIBUTION


def keyed(configuration_id, keys=KEYS, model=MODEL_A, **development):
    """Agents selecting facts by key; ``development`` changes that agent's rule only."""
    rules = []
    for agent_id in AGENTS:
        values = {"fact_access": FactAccess.SELECTED_KEYS, "fact_keys": keys}
        if agent_id == "development":
            values.update(development)
        rules.append(rule(agent_id, **values))
    return multi_agent(
        configuration_id=configuration_id,
        agent_assignments=assignments(model, model, model),
        context=ContextConfiguration(tuple(rules)),
    )


@pytest.mark.parametrize(
    "changes",
    [{"keys": KEYS[::-1]}, {"fact_keys": KEYS[::-1]}],
    ids=["every_consumer", "one_consumer"],
)
def test_reordered_fact_keys_are_not_a_context_difference(changes):
    conditions = (
        condition(architecture=keyed("ordered")),
        variant(architecture=keyed("reordered", **changes)),
    )
    assert differing_factors(conditions) == frozenset()


def test_a_model_substitution_may_list_the_same_fact_keys_in_another_order():
    experiment(
        condition(architecture=keyed("a")),
        variant(architecture=keyed("c", KEYS[::-1], MODEL_C)),
        comparisons=(compare(FACTOR.MODEL_ASSIGNMENT),),
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"fact_keys": KEYS + ("vehicle",)},
        {"fact_keys": KEYS[:1]},
        {"fact_keys": ("location", "vehicle")},
        {"fact_access": FactAccess.ALL_FACTS, "fact_keys": ()},
        {"fact_projection": FactProjection.SUBSET},
        {"previous_section_sources": ("introduction",)},
    ],
    ids=["added", "removed", "replaced", "access_mode", "projection", "previous_sections"],
)
def test_changes_in_authorized_context_remain_a_difference(changes):
    conditions = (
        condition(architecture=keyed("base")),
        variant(architecture=keyed("changed", **changes)),
    )
    assert differing_factors(conditions) == {CONTEXT}


def test_fact_keys_moved_between_consumers_remain_a_difference():
    first = keyed("first", ("location",), fact_keys=("time",))
    second = keyed("second", ("time",), fact_keys=("location",))
    conditions = (condition(architecture=first), variant(architecture=second))
    assert differing_factors(conditions) == {CONTEXT}


def test_comparing_does_not_reorder_the_configured_fact_keys():
    reordered = keyed("reordered", KEYS[::-1])
    differing_factors((condition(architecture=keyed("a")), variant(architecture=reordered)))
    assert [item.fact_keys for item in reordered.context.rules] == [KEYS[::-1]] * 3


def test_comparisons_need_two_conditions_and_a_factor():
    with pytest.raises(ValueError, match="two conditions"):
        compare(FACTOR.SKILLS, ids=("base",))
    with pytest.raises(ValueError, match="at least one varied factor"):
        compare()
