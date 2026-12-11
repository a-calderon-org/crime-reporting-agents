"""Requested and effective model identities, parameters and inference outcomes."""

from dataclasses import fields, replace

import pytest
from synthetic_trace import (
    COORDINATOR,
    MODEL_A,
    ORCHESTRATOR,
    PARAMETERS,
    authorized,
    failed,
    inference,
    llm_based,
    multi_agent,
    record,
    repetition,
    response,
)
from synthetic_configuration import agent_assignment, catalog, policy

from src.contracts.errors import ErrorOrigin, ExecutionError, OperationKind
from src.contracts.experiments import SeedApplication
from src.contracts.models import (
    FinishReason,
    InferenceFailure,
    InferenceFailureCategory,
    InferenceOutcome,
    InferenceParameters,
    ModelReference,
    ParameterOutcome,
    ParameterStatus,
)
from src.contracts.trace import (
    ConsumerRole,
    DeviationCode,
    ExecutionIdentity,
    InferenceEvidence,
    find_deviations,
)


def codes(subject):
    return {item.code for item in find_deviations(subject)}


def test_metadata_is_kept_and_content_is_discarded():
    evidence = InferenceEvidence.from_response(
        response(),
        run_id="run-1",
        consumer_id="introduction",
        role=ConsumerRole.REPORT_GENERATION,
    )
    assert evidence.finish_reason is FinishReason.UNKNOWN
    assert evidence.outcome is InferenceOutcome.SUCCESS
    assert evidence.failure is None
    names = {item.name for item in fields(InferenceEvidence)}
    assert not names & {"content", "messages", "prompt"}
    assert "Synthetic generated text." not in repr(evidence)


def test_effective_identity_is_never_inferred_and_unknown_revisions_stay_unknown():
    unknown = inference()
    assert unknown.effective_model is None
    assert "inferences.inf-1.effective_model" in record().unavailable_evidence()

    observed = inference(effective_model=ModelReference("synthetic", "model-a"))
    subject = record(inferences=(observed,))
    assert observed.effective_model.revision is None
    assert "inferences.inf-1.effective_model.revision" in subject.unavailable_evidence()
    assert DeviationCode.EFFECTIVE_MODEL_DIFFERS not in codes(subject)


@pytest.mark.parametrize(
    "effective",
    [
        ModelReference("synthetic", "model-z", "rev-1"),
        ModelReference("synthetic", "model-a", "rev-2"),
        ModelReference("other", "model-a", "rev-1"),
    ],
)
def test_effective_mismatch_is_preserved_as_evidence(effective):
    subject = record(inferences=(inference(effective_model=effective),))
    assert subject.inferences[0].effective_model == effective
    assert DeviationCode.EFFECTIVE_MODEL_DIFFERS in codes(subject)


def test_requested_values_survive_adjustment_and_rejection():
    adjusted = inference(
        parameters=InferenceParameters(temperature=0.2),
        effective_parameters=InferenceParameters(temperature=0.5),
        parameter_outcomes=(
            ParameterOutcome("temperature", ParameterStatus.ADJUSTED, 0.2, 0.5),
        ),
    )
    assert adjusted.requested_parameters.temperature == 0.2
    assert adjusted.effective_parameters.temperature == 0.5

    rejected = inference(
        "inf-2",
        outcome=InferenceOutcome.UNSUPPORTED,
        parameters=InferenceParameters(top_k=5),
        parameter_outcomes=(ParameterOutcome("top_k", ParameterStatus.UNSUPPORTED, 5),),
        failure=InferenceFailure(
            InferenceFailureCategory.UNSUPPORTED_PARAMETER, "Synthetic.", "top_k"
        ),
    )
    assert rejected.requested_parameters.top_k == 5
    assert rejected.effective_parameters.top_k is None
    found = codes(failed(inferences=(adjusted, rejected)))
    assert {DeviationCode.PARAMETER_ADJUSTED, DeviationCode.PARAMETER_UNSUPPORTED} <= found
    assert DeviationCode.REQUESTED_PARAMETERS_DIFFER in found


def test_fabricated_effective_parameters_are_rejected():
    with pytest.raises(ValueError, match="no outcome"):
        inference(effective_parameters=InferenceParameters(top_k=1))


def test_outcome_rules_are_those_of_the_response_contract():
    assert inference(outcome=InferenceOutcome.FAILED).failure is not None
    with pytest.raises(ValueError, match="requires a failure"):
        inference(outcome=InferenceOutcome.FAILED, failure=None)
    with pytest.raises(ValueError, match="success requires content and a finish_reason"):
        inference(finish_reason=None)


def test_duplicate_identities_and_other_runs_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        failed(inferences=(inference(), inference()))
    with pytest.raises(ValueError, match="another run"):
        failed(inferences=(inference(run_id="run-2"),))


def test_roles_cannot_be_swapped_between_generation_and_coordination():
    with pytest.raises(ValueError, match="attributes the role"):
        failed(inferences=(inference(role=ConsumerRole.COORDINATION),))
    held = authorized(
        multi_agent(
            orchestrator=llm_based(), execution_policy=policy(max_coordination_inferences=1)
        )
    )
    with pytest.raises(ValueError, match="attributes the role"):
        failed(
            configuration=held,
            inferences=(inference(consumer_id=ORCHESTRATOR, requested_model=COORDINATOR),),
        )


def test_departures_from_the_assignment_are_recorded_not_rejected():
    stranger = inference("inf-2", consumer_id="unknown-consumer")
    other_model = inference(requested_model=ModelReference("synthetic", "model-z"))
    subject = failed(inferences=(other_model, stranger))
    assert {
        DeviationCode.REQUESTED_MODEL_DIFFERS,
        DeviationCode.UNAUTHORIZED_CONSUMER,
    } <= codes(subject)


def test_a_catalog_alias_must_name_the_requested_model():
    held = authorized(model_catalog=catalog())
    assert record(configuration=held, inferences=(inference(model_alias="a"),))
    with pytest.raises(ValueError, match="does not name the requested model"):
        record(configuration=held, inferences=(inference(model_alias="b"),))


def test_the_experiment_seed_is_expected_where_the_policy_applies_it():
    held = authorized(
        repetition=repetition(seed_application=SeedApplication.REPORT_GENERATION)
    )
    identity = ExecutionIdentity("run-1", "case-1", "experiment", "1", "base", None, 2, 0)
    seeded = inference(parameters=replace(PARAMETERS, seed=2))
    subject = record(identity=identity, configuration=held, inferences=(seeded,))
    assert find_deviations(subject) == ()
    unseeded = record(identity=identity, configuration=held)
    assert DeviationCode.REQUESTED_PARAMETERS_DIFFER in codes(unseeded)


NESTED_OPTIONS = {
    "reasoning": {"effort": "low"},
    "generation": {"constraints": {"enabled": True, "order": ["b", "a"]}},
}


def test_nested_provider_options_are_recorded_unchanged():
    parameters = InferenceParameters(provider_options=NESTED_OPTIONS)
    evidence = inference(parameters=parameters)
    options = evidence.requested_parameters.provider_options
    assert options["reasoning"]["effort"] == "low"
    assert options["generation"]["constraints"]["order"] == ("b", "a")
    assert record(inferences=(evidence,)).inferences[0].requested_parameters == parameters


@pytest.mark.parametrize("role_name", ["INPUT_PROCESSING", "CONVERSATION_HANDLING"])
def test_input_and_conversation_inferences_are_representable(role_name):
    role = ConsumerRole[role_name]
    extra = inference("inf-extra", "auxiliary-consumer", role=role)
    subject = record(inferences=(inference(), extra))
    assert subject.inference_calls(role).value == 1


def test_nested_provider_options_are_deeply_immutable():
    source = {"generation": {"constraints": {"order": ["b", "a"]}}}
    evidence = inference(parameters=InferenceParameters(provider_options=source))
    source["generation"]["constraints"]["order"].append("c")
    constraints = evidence.requested_parameters.provider_options["generation"]["constraints"]
    assert constraints["order"] == ("b", "a")
    with pytest.raises(TypeError):
        constraints["order"] = ()


def test_flat_large_and_authorized_nested_options_are_preserved():
    options = {"beam": 1, "grammar": "root ::= item\n" * 100, "levels": list(range(100))}
    flat = inference(parameters=InferenceParameters(provider_options=options))
    assert len(flat.requested_parameters.provider_options["levels"]) == 100
    nested = InferenceParameters(max_output_tokens=64, provider_options=NESTED_OPTIONS)
    held = authorized(
        multi_agent(
            agent_assignments=tuple(
                agent_assignment(a, parameters=nested)
                for a in ("introduction", "development", "conclusion")
            )
        )
    )
    assert held.architecture.agent_assignments[0].model_assignment.parameters == nested


@pytest.mark.parametrize(
    "options",
    [
        {"outer": {"inner": {"api_key": "x"}}},
        {"outer": {"X-Auth-Token": "x"}},
        {"outer": {"raw_response": "x"}},
        {"outer": [{"traceback": "x"}]},
        {"outer": {"hf_" + "a" * 30: 1}},
        {"outer": {"inner": "sk-" + "a" * 24}},
        {"outer": [["safe", ["Bearer abcdefgh12345678"]]]},
        {"outer": {"headers": [["Authorization", "Basic c3ludGhldGljOnZhbHVl"]]}},
        {"outer": {"inner": RuntimeError("synthetic")}},
    ],
)
def test_nested_credentials_and_unsupported_objects_are_rejected(options):
    with pytest.raises((TypeError, ValueError)):
        inference(parameters=InferenceParameters(provider_options=options))


def test_requested_and_effective_nested_options_stay_distinct():
    requested = {"effort": "high", "budget": {"steps": 4}}
    effective = {"effort": "high", "budget": {"steps": 2}}
    adjusted = inference(
        parameters=InferenceParameters(provider_options={"reasoning": requested}),
        effective_parameters=InferenceParameters(provider_options={"reasoning": effective}),
        parameter_outcomes=(
            ParameterOutcome(
                "reasoning",
                ParameterStatus.ADJUSTED,
                requested,
                effective,
                provider_specific=True,
            ),
        ),
    )
    assert adjusted.requested_parameters.provider_options["reasoning"]["budget"]["steps"] == 4
    assert adjusted.effective_parameters.provider_options["reasoning"]["budget"]["steps"] == 2
    assert DeviationCode.PARAMETER_ADJUSTED in codes(failed(inferences=(adjusted,)))


AUXILIARY = (ConsumerRole.INPUT_PROCESSING, ConsumerRole.CONVERSATION_HANDLING)
OTHER_MODEL = ModelReference("synthetic", "model-aux")


def auxiliary(role, request_id="inf-aux", **changes):
    values = {"role": role, "requested_model": OTHER_MODEL}
    return inference(request_id, "auxiliary-consumer", **{**values, **changes})


@pytest.mark.parametrize("role", AUXILIARY)
def test_auxiliary_calls_keep_models_and_parameters_without_agents_or_decisions(role):
    effective = ModelReference("synthetic", "model-aux", "rev-9")
    extra = auxiliary(role, effective_model=effective)
    subject = failed(inferences=(extra,))
    assert subject.agents == () and subject.orchestration is None
    assert subject.inferences[0].requested_model == OTHER_MODEL
    assert subject.inferences[0].effective_model == effective
    assert subject.inferences[0].requested_parameters == extra.requested_parameters


@pytest.mark.parametrize("role", AUXILIARY)
def test_auxiliary_failures_stay_attributable_to_their_role(role):
    broken = auxiliary(role, outcome=InferenceOutcome.FAILED)
    attributed = ExecutionError(
        "error-aux",
        "run-1",
        ErrorOrigin.MODEL_INFERENCE,
        "timeout",
        "Synthetic failure.",
        OperationKind.INFERENCE,
        "inf-aux",
        broken.failure,
    )
    subject = failed(inferences=(broken,), errors=(attributed,))
    assert subject.inference(attributed.operation_id).role is role
    assert subject.inference_calls(role, unsuccessful_only=True).value == 1
    assert subject.inference_calls(ConsumerRole.REPORT_GENERATION).value == 0


@pytest.mark.parametrize("role", AUXILIARY)
def test_missing_authorization_is_neither_compliance_nor_a_violation(role):
    subject = record(inferences=(inference(), auxiliary(role)))
    assert "inferences.inf-aux.authorization" in subject.unavailable_evidence()
    assert "inferences.inf-1.authorization" not in subject.unavailable_evidence()
    assert not codes(subject) & {
        DeviationCode.UNAUTHORIZED_CONSUMER,
        DeviationCode.REQUESTED_MODEL_DIFFERS,
    }
    assert subject.configuration.assignment_for("auxiliary-consumer") is None


@pytest.mark.parametrize("role", AUXILIARY)
def test_auxiliary_models_do_not_change_the_architecture_classification(role):
    plain, extended = record(), record(inferences=(inference(), auxiliary(role)))
    assert extended.configuration.architecture == plain.configuration.architecture
    assert {a.model for a in extended.configuration.architecture.model_assignments} == {MODEL_A}


def test_auxiliary_calls_cannot_pose_as_other_consumers_or_reuse_identities():
    for role in AUXILIARY:
        with pytest.raises(ValueError, match="attributes the role"):
            failed(inferences=(inference(role=role),))
        with pytest.raises(ValueError, match="duplicate"):
            failed(inferences=(inference(), auxiliary(role, "inf-1")))
        with pytest.raises(ValueError, match="another consumer"):
            record(
                inferences=(inference(consumer_id="introduction-input", role=role),),
            )
