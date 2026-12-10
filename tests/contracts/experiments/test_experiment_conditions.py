"""Contract tests for experimental conditions (synthetic data only)."""

from dataclasses import FrozenInstanceError

import pytest
from synthetic_experiments import (
    TEST_SPLIT,
    VALIDATION_SPLIT,
    compatibility,
    condition,
    repetition,
    selection,
)
from synthetic_configuration import (
    AGENTS,
    MODEL_A,
    MODEL_B,
    PARAMETERS,
    agent_assignment,
    assignments,
    conversation,
    equivalent_budget,
    llm_based,
    multi_agent,
    multi_model,
    policy,
)

from src.contracts.configuration import ConfigurationStatus
from src.contracts.experiments import SeedApplication, SyntheticDatasetReference
from src.contracts.models import InferenceParameters, ModelReference
from src.contracts.orchestration import ClarificationPolicy

DRAFT = ConfigurationStatus.DRAFT
SEEDED = InferenceParameters(max_output_tokens=64, seed=5)


def mixed_parameters(first=MODEL_A, second=MODEL_B):
    """Two agents with their own temperature, on the given models."""
    return (
        agent_assignment("introduction", first, InferenceParameters(0.1, max_output_tokens=8)),
        agent_assignment("development", second, InferenceParameters(0.9, max_output_tokens=8)),
        agent_assignment("conclusion", first, InferenceParameters(0.1, max_output_tokens=8)),
    )


# --- completeness -------------------------------------------------------------------


def test_a_draft_lists_what_is_open():
    draft = condition(
        configuration_status=DRAFT,
        budget=None,
        conversation=None,
        dataset=None,
        repetition=None,
        compatibility=None,
    )
    assert draft.unresolved() == (
        "budget",
        "conversation",
        "dataset",
        "repetition",
        "compatibility",
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"budget": None},
        {"conversation": None},
        {"dataset": None},
        {"repetition": None},
        {"compatibility": None},
        {"budget": equivalent_budget(matched_dimensions=())},
        {"architecture": multi_agent(orchestrator=None)},
    ],
)
def test_ready_rejects_every_open_requirement(changes):
    with pytest.raises(ValueError, match="unresolved requirements"):
        condition(**changes)


def test_every_consumer_needs_an_output_limit_but_other_parameters_stay_optional():
    unlimited = multi_agent(
        agent_assignments=assignments(parameters=InferenceParameters(temperature=0.2))
    )
    with pytest.raises(ValueError, match="max_output_tokens.introduction"):
        condition(architecture=unlimited)
    bare = multi_agent(
        agent_assignments=assignments(parameters=InferenceParameters(max_output_tokens=1))
    )
    assert condition(architecture=bare).unresolved() == ()
    coordinated = multi_agent(
        orchestrator=llm_based(parameters=InferenceParameters()),
        execution_policy=policy(max_coordination_inferences=1),
    )
    draft = condition(configuration_status=DRAFT, architecture=coordinated)
    assert draft.unresolved() == ("max_output_tokens.orchestrator",)


def test_clarification_policies_must_agree():
    waiting = conversation(clarification_policy=ClarificationPolicy.WAIT_FOR_CLARIFICATION)
    with pytest.raises(ValueError, match="clarification policies differ"):
        condition(conversation=waiting)


# --- parameter overrides ------------------------------------------------------------


def test_roles_on_different_models_may_use_their_own_parameters():
    architecture = multi_model(agent_assignments=mixed_parameters())
    for status in ConfigurationStatus:
        declared = condition(architecture=architecture, configuration_status=status)
        assert declared.unresolved() == ()
    temperatures = [item.parameters.temperature for item in architecture.generation_assignments]
    assert temperatures == [0.1, 0.9, 0.1]


def test_role_specific_parameters_on_one_model_are_not_a_model_override():
    architecture = multi_agent(agent_assignments=mixed_parameters(MODEL_A, MODEL_A))
    assert condition(architecture=architecture).unresolved() == ()


def test_a_fixed_coordination_configuration_is_outside_the_shared_parameters():
    architecture = multi_agent(
        orchestrator=llm_based(parameters=InferenceParameters(0.0, max_output_tokens=16)),
        execution_policy=policy(max_coordination_inferences=3),
    )
    assert condition(architecture=architecture).unresolved() == ()
    assert architecture.coordination_assignment.parameters != PARAMETERS


def test_authorized_overrides_require_a_declared_selection():
    overrides = compatibility(model_overrides=True)
    with pytest.raises(ValueError, match="parameter_selection"):
        condition(compatibility=overrides)
    open_selection = selection(authorization_reference=None, max_trials_per_model=None)
    draft = condition(
        configuration_status=DRAFT, compatibility=overrides, parameter_selection=open_selection
    )
    assert draft.unresolved() == (
        "parameter_selection.authorization_reference",
        "parameter_selection.max_trials_per_model",
    )
    with pytest.raises(ValueError, match="requires authorized model overrides"):
        condition(parameter_selection=selection())


@pytest.mark.parametrize("name", ["search_method", "objective_metric"])
def test_selection_method_and_objective_are_required_only_when_ready(name):
    overrides = compatibility(model_overrides=True)
    incomplete = selection(**{name: None})
    draft = condition(
        configuration_status=DRAFT, compatibility=overrides, parameter_selection=incomplete
    )
    assert draft.unresolved() == (f"parameter_selection.{name}",)
    with pytest.raises(ValueError, match=f"parameter_selection.{name}"):
        condition(compatibility=overrides, parameter_selection=incomplete)


@pytest.mark.parametrize("name", ["search_method", "objective_metric"])
@pytest.mark.parametrize(
    "value, error", [("", ValueError), ("  ", ValueError), (" padded", ValueError), (1, TypeError)]
)
def test_malformed_selection_identifiers_are_rejected(name, value, error):
    with pytest.raises(error):
        selection(**{name: value})


def test_complete_selection_metadata_is_preserved():
    declared = condition(
        compatibility=compatibility(model_overrides=True), parameter_selection=selection()
    ).parameter_selection
    assert (declared.search_method, declared.objective_metric) == (
        "synthetic_search",
        "synthetic_metric",
    )
    assert declared.authorization_reference == "decision-1"
    with pytest.raises(ValueError, match="must be positive"):
        selection(max_trials_per_model=0)


def test_ready_single_and_multi_model_conditions_need_identity_evidence():
    unrevised = ModelReference("synthetic", "model-a")
    for architecture in (
        multi_agent(agent_assignments=assignments(*(unrevised,) * 3)),
        multi_model(agent_assignments=assignments(*(unrevised,) * 3)),
    ):
        draft = condition(configuration_status=DRAFT, architecture=architecture)
        assert all(item.endswith(".model.revision") for item in draft.unresolved())
        assert draft.unresolved()
        with pytest.raises(ValueError, match="model.revision"):
            condition(architecture=architecture)


def test_selection_uses_validation_data_and_evaluation_uses_held_out_test_data():
    with pytest.raises(ValueError, match="validation split"):
        selection(selection_dataset=TEST_SPLIT)
    with pytest.raises(ValueError, match="held-out test split"):
        condition(
            dataset=VALIDATION_SPLIT,
            compatibility=compatibility(model_overrides=True),
            parameter_selection=selection(),
        )
    with pytest.raises(ValueError, match="frozen"):
        selection(freeze_selected_parameters=False)
    with pytest.raises(ValueError, match="equal search budget"):
        selection(equal_search_budget=False)


# --- seeds and datasets -------------------------------------------------------------


@pytest.mark.parametrize(
    "changes, error",
    [
        ({"seeds": ()}, ValueError),
        ({"seeds": (1, 1)}, ValueError),
        ({"seeds": (True,)}, TypeError),
        ({"repetitions_per_seed": 0}, ValueError),
        ({"repetitions_per_seed": True}, TypeError),
    ],
)
def test_seeds_and_repetitions_are_explicit_and_valid(changes, error):
    with pytest.raises(error):
        repetition(**changes)


def test_experiment_and_inference_seeds_stay_distinct():
    seeded = multi_agent(agent_assignments=assignments(parameters=SEEDED))
    kept = condition(architecture=seeded)
    assert kept.repetition.seeds == (1, 2)
    assert kept.architecture.generation_assignments[0].parameters.seed == 5
    for application in (SeedApplication.REPORT_GENERATION, SeedApplication.ALL_MODEL_CONSUMERS):
        with pytest.raises(ValueError, match="states an inference seed"):
            condition(architecture=seeded, repetition=repetition(seed_application=application))


def test_the_seed_rule_states_whether_it_reaches_the_coordinator():
    architecture = multi_agent(
        orchestrator=llm_based(parameters=SEEDED),
        execution_policy=policy(max_coordination_inferences=1),
    )
    only_generation = repetition(seed_application=SeedApplication.REPORT_GENERATION)
    condition(architecture=architecture, repetition=only_generation)
    everyone = repetition(seed_application=SeedApplication.ALL_MODEL_CONSUMERS)
    with pytest.raises(ValueError, match="'orchestrator' states an inference seed"):
        condition(architecture=architecture, repetition=everyone)


def test_only_synthetic_datasets_can_be_referenced():
    with pytest.raises(ValueError, match="synthetic"):
        SyntheticDatasetReference("cases", "1", None, False)
    with pytest.raises(TypeError):
        SyntheticDatasetReference("cases", "1", None, 1)


def test_conditions_are_immutable():
    declared = condition()
    with pytest.raises(FrozenInstanceError):
        declared.condition_id = "other"
    with pytest.raises(FrozenInstanceError):
        declared.architecture.agent_assignments[0].instructions = "changed"
    assert declared.architecture.agent_ids == AGENTS
