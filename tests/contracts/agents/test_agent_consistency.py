"""Contract tests for request-to-result consistency (synthetic data only)."""

import pytest

from src.contracts.agents import (
    AgentFailure,
    AgentFailureCategory,
    AgentOutcome,
    validate_agent_result,
)
from src.contracts.models import (
    InferenceFailure,
    InferenceFailureCategory,
    InferenceParameters,
    ModelAssignment,
    ModelReference,
    ParameterOutcome,
    ParameterStatus,
)
from src.contracts.skills import SkillReference
from synthetic_agents import (
    INCOMPLETE,
    MODEL,
    PARAMETERS,
    REFERENCES,
    TIMEOUT,
    failed_response,
    failed_result,
    request,
    response,
    result,
    section,
)


def partial(**changes):
    return result(**({"outcome": AgentOutcome.PARTIAL, "failure": INCOMPLETE} | changes))


def rejected(item, match, agent_request=None):
    with pytest.raises(ValueError, match=match):
        validate_agent_result(agent_request or request(), item)


def test_a_consistent_result_passes():
    assert validate_agent_result(request(), result()) is None


def test_ablated_request_and_result_are_consistent():
    validate_agent_result(request(skills=()), result(used_skills=()))


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"request_id": "other"}, "request_id"),
        ({"agent_id": "other"}, "identity"),
        ({"agent_version": "2.0.0"}, "version"),
        ({"section": section(section_type="other")}, "section_type"),
        ({"section": section(source_fact_ids=("fact-9",))}, "unassigned fact"),
        ({"used_skills": (*REFERENCES, SkillReference("extra", "1.0.0"))}, "not assigned"),
        (
            {"used_skills": (SkillReference("skill_one", "9.9.9"), *REFERENCES[1:])},
            "not assigned",
        ),
        ({"used_skills": REFERENCES[::-1]}, "order"),
        ({"used_skills": REFERENCES[:2]}, "every assigned skill"),
    ],
)
def test_identity_fact_and_skill_inconsistencies(changes, match):
    rejected(result(**changes), match)


def test_partial_and_failed_results_may_use_an_ordered_subset():
    subset = (REFERENCES[0], REFERENCES[2])
    validate_agent_result(request(), partial(used_skills=subset))
    validate_agent_result(request(), failed_result(used_skills=subset))
    rejected(partial(used_skills=subset[::-1]), "order")


def test_a_different_requested_model_is_rejected():
    other = ModelReference("synthetic", "model-a", "rev-2")
    rejected(result(inference_responses=(response(model=other),)), "requested model")


@pytest.mark.parametrize(
    "parameters",
    [
        InferenceParameters(temperature=0.6, provider_options={"beam": 1}),
        InferenceParameters(temperature=0.3),
        InferenceParameters(temperature=0.3, provider_options={"beam": True}),
        InferenceParameters(temperature=0.3, seed=1, provider_options={"beam": 1}),
    ],
)
def test_different_requested_parameters_are_rejected(parameters):
    rejected(result(inference_responses=(response(parameters=parameters),)), "requested")


def test_nested_booleans_do_not_pass_as_integers():
    assigned = InferenceParameters(provider_options={"nested": {"flags": [1]}})
    recorded = InferenceParameters(provider_options={"nested": {"flags": [True]}})
    agent_request = request(model_assignment=ModelAssignment("example_agent", MODEL, assigned))
    assert assigned == recorded  # Python equality alone would accept it.
    rejected(
        result(inference_responses=(response(parameters=recorded),)),
        "provider_options",
        agent_request,
    )


def test_effective_differences_are_preserved_not_rejected():
    adjusted = response(
        effective_model=ModelReference("synthetic", "model-b"),
        effective_parameters=InferenceParameters(temperature=0.5),
        parameter_outcomes=[
            ParameterOutcome("temperature", ParameterStatus.ADJUSTED, 0.3, 0.5),
            ParameterOutcome(
                "beam", ParameterStatus.UNCONFIRMED, 1, provider_specific=True
            ),
        ],
    )
    validate_agent_result(request(), result(inference_responses=(adjusted,)))


def unavailable(skill):
    return failed_result(
        failure=AgentFailure(AgentFailureCategory.SKILL_UNAVAILABLE, "x", skill=skill)
    )


def missing(skill, name="synthetic_location"):
    return failed_result(
        failure=AgentFailure(
            AgentFailureCategory.SKILL_INPUT_MISSING, "x", skill=skill, missing_input=name
        )
    )


@pytest.mark.parametrize("build", [unavailable, missing])
def test_skill_failures_name_an_assigned_skill_and_exact_version(build):
    validate_agent_result(request(), build(REFERENCES[0]))
    rejected(build(SkillReference("extra", "1.0.0")), "assigned skill")
    rejected(build(SkillReference("skill_one", "9.9.9")), "assigned skill")


@pytest.mark.parametrize("build", [unavailable, missing])
def test_without_assigned_skills_no_skill_failure_is_valid(build):
    rejected(build(REFERENCES[0]), "assigned skill", request(skills=()))


def test_a_missing_input_must_be_a_declared_required_input():
    rejected(missing(REFERENCES[0], "undeclared"), "required input")
    rejected(missing(REFERENCES[0], "report_type"), "required input")


def model_failure(request_id=None, inference_failure=TIMEOUT):
    return AgentFailure(
        AgentFailureCategory.MODEL_FAILURE,
        "Synthetic model failure.",
        inference_failure=inference_failure,
        inference_request_id=request_id,
    )


def test_model_failures_agree_with_the_preserved_response():
    validate_agent_result(
        request(),
        failed_result(
            inference_responses=(failed_response(),), failure=model_failure("inference-2")
        ),
    )


def test_a_capability_lookup_failure_needs_no_response():
    lookup = InferenceFailure(InferenceFailureCategory.MODEL_UNAVAILABLE, "Synthetic.")
    validate_agent_result(
        request(), failed_result(failure=model_failure(inference_failure=lookup))
    )


@pytest.mark.parametrize(
    ("responses", "failure", "match"),
    [
        ((), model_failure("inference-2"), "preserved"),
        ((response("inference-2"),), model_failure("inference-2"), "successful"),
        (
            (failed_response(),),
            model_failure(
                "inference-2",
                InferenceFailure(InferenceFailureCategory.PROVIDER_ERROR, "Synthetic."),
            ),
            "differs",
        ),
    ],
)
def test_inconsistent_model_failure_attribution(responses, failure, match):
    rejected(failed_result(inference_responses=responses, failure=failure), match)


def attributed_failure(category, request_id):
    attribution = {
        AgentFailureCategory.SKILL_UNAVAILABLE: {"skill": REFERENCES[0]},
        AgentFailureCategory.SKILL_INPUT_MISSING: {
            "skill": REFERENCES[0],
            "missing_input": "synthetic_location",
        },
        AgentFailureCategory.MODEL_FAILURE: {"inference_failure": TIMEOUT},
    }
    return AgentFailure(
        category, "x", inference_request_id=request_id, **attribution.get(category, {})
    )


@pytest.mark.parametrize("category", list(AgentFailureCategory))
def test_every_inference_reference_must_name_a_preserved_response(category):
    validate_agent_result(request(), failed_result(failure=attributed_failure(category, None)))
    rejected(
        failed_result(
            inference_responses=(response(),),
            failure=attributed_failure(category, "missing"),
        ),
        "preserved",
    )


def test_an_invalid_output_may_reference_a_successful_inference():
    failure = attributed_failure(AgentFailureCategory.INVALID_OUTPUT, "inference-1")
    validate_agent_result(
        request(), failed_result(inference_responses=(response(),), failure=failure)
    )


def test_wrong_argument_types():
    with pytest.raises(TypeError):
        validate_agent_result(None, result())
    with pytest.raises(TypeError):
        validate_agent_result(request(), PARAMETERS)
