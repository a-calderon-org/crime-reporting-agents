"""Contract tests for inference responses (synthetic data only)."""

from dataclasses import FrozenInstanceError

import pytest

from src.contracts.models import (
    DurationMeasurement,
    FinishReason,
    InferenceFailure,
    InferenceFailureCategory,
    InferenceOutcome,
    InferenceParameters,
    InferenceUsage,
    MeasurementScope,
    MeasurementSource,
    ModelReference,
    ModelResponse,
    ParameterOutcome,
    ParameterStatus,
)

REQUESTED = ModelReference("synthetic", "model-a", "rev-1")
TIMEOUT = InferenceFailure(InferenceFailureCategory.TIMEOUT, "Synthetic timeout.")
SEED_UNSUPPORTED = InferenceFailure(
    InferenceFailureCategory.UNSUPPORTED_PARAMETER,
    "Synthetic: seed is not supported.",
    unsupported_parameter="seed",
)


def response(**changes):
    arguments = {
        "request_id": "req-1",
        "requested_model": REQUESTED,
        "outcome": InferenceOutcome.SUCCESS,
        "requested_parameters": InferenceParameters(),
        "content": "Synthetic output.",
        "finish_reason": FinishReason.STOP,
    }
    return ModelResponse(**(arguments | changes))


def test_outcomes_and_finish_reasons_have_stable_values():
    assert [item.value for item in InferenceOutcome] == ["success", "unsupported", "failed"]
    assert [item.value for item in FinishReason] == ["stop", "length", "content_filter", "unknown"]


def test_nothing_effective_is_inferred_from_the_request():
    result = response(
        requested_parameters=InferenceParameters(temperature=0.3),
        parameter_outcomes=[
            ParameterOutcome("temperature", ParameterStatus.UNCONFIRMED, 0.3)
        ],
    )
    assert result.effective_model is None
    assert result.effective_parameters.temperature is None
    assert result.parameter_outcomes[0].status is ParameterStatus.UNCONFIRMED


def test_requested_and_effective_conditions_are_kept_apart():
    effective_model = ModelReference("synthetic", "model-a", "rev-2")
    result = response(
        effective_model=effective_model,
        requested_parameters=InferenceParameters(
            temperature=0.0, provider_options={"beam": 4}
        ),
        effective_parameters=InferenceParameters(
            temperature=0.01, top_p=1.0, provider_options={"beam": 4}
        ),
        parameter_outcomes=[
            ParameterOutcome("temperature", ParameterStatus.ADJUSTED, 0.0, 0.01),
            ParameterOutcome("top_p", ParameterStatus.APPLIED, None, 1.0),
            ParameterOutcome("beam", ParameterStatus.APPLIED, 4, 4, provider_specific=True),
        ],
    )
    assert result.requested_model.revision == "rev-1"
    assert result.effective_model.revision == "rev-2"
    assert result.requested_parameters.top_p is None
    assert result.effective_parameters.top_p == 1.0


@pytest.mark.parametrize("reason", list(FinishReason))
def test_a_successful_execution_may_end_for_any_reason(reason):
    assert response(finish_reason=reason).finish_reason is reason


@pytest.mark.parametrize("content", ["", "  **Narrativa**\n text \n"])
def test_content_is_preserved_exactly(content):
    assert response(content=content).content == content


@pytest.mark.parametrize(
    "changes",
    [
        {"content": None},
        {"finish_reason": None},
        {"failure": TIMEOUT},
    ],
)
def test_invalid_successful_responses(changes):
    with pytest.raises(ValueError):
        response(**changes)


def test_success_cannot_hide_an_unsupported_parameter():
    with pytest.raises(ValueError, match="unsupported"):
        response(
            requested_parameters=InferenceParameters(seed=42),
            parameter_outcomes=[ParameterOutcome("seed", ParameterStatus.UNSUPPORTED, 42)],
        )


def test_every_requested_parameter_is_accounted_for_when_there_is_output():
    for changes in (
        {},
        {"outcome": InferenceOutcome.FAILED, "failure": TIMEOUT},
    ):
        with pytest.raises(ValueError, match="no outcome"):
            response(requested_parameters=InferenceParameters(seed=42), **changes)


@pytest.mark.parametrize(
    "changes",
    [
        # Effective value without an outcome.
        {"effective_parameters": InferenceParameters(top_p=1.0)},
        # Outcome effective value missing from the effective record.
        {"parameter_outcomes": [ParameterOutcome("top_p", ParameterStatus.APPLIED, None, 1.0)]},
        # Outcome requested value that was never requested.
        {"parameter_outcomes": [ParameterOutcome("seed", ParameterStatus.UNCONFIRMED, 1)]},
        # Outcome contradicting the requested record.
        {
            "requested_parameters": InferenceParameters(seed=2),
            "parameter_outcomes": [ParameterOutcome("seed", ParameterStatus.UNCONFIRMED, 1)],
        },
        # Duplicate identifiers.
        {
            "parameter_outcomes": [
                ParameterOutcome("seed", ParameterStatus.UNCONFIRMED),
                ParameterOutcome("seed", ParameterStatus.NOT_APPLICABLE),
            ]
        },
    ],
)
def test_inconsistent_parameter_records_are_rejected(changes):
    with pytest.raises(ValueError):
        response(**changes)


def test_an_unsupported_response_identifies_the_condition():
    result = response(
        outcome=InferenceOutcome.UNSUPPORTED,
        content=None,
        finish_reason=None,
        requested_parameters=InferenceParameters(seed=42, temperature=0.3),
        parameter_outcomes=[ParameterOutcome("seed", ParameterStatus.UNSUPPORTED, 42)],
        failure=SEED_UNSUPPORTED,
    )
    assert result.failure.unsupported_parameter == "seed"
    assert result.content is None


def test_an_unsupported_capability_needs_no_parameter_records():
    failure = InferenceFailure(
        InferenceFailureCategory.UNSUPPORTED_CAPABILITY,
        "Synthetic: system role is not supported.",
        unsupported_capability="message_role:system",
    )
    result = response(
        outcome=InferenceOutcome.UNSUPPORTED,
        content=None,
        finish_reason=None,
        failure=failure,
    )
    assert result.failure.unsupported_capability == "message_role:system"


@pytest.mark.parametrize(
    "changes",
    [
        {"outcome": InferenceOutcome.FAILED},
        {"outcome": InferenceOutcome.UNSUPPORTED},
        {"outcome": InferenceOutcome.UNSUPPORTED, "failure": TIMEOUT},
        {"outcome": InferenceOutcome.FAILED, "failure": SEED_UNSUPPORTED},
        # The named parameter has no unsupported outcome.
        {"outcome": InferenceOutcome.UNSUPPORTED, "failure": SEED_UNSUPPORTED},
    ],
)
def test_invalid_unsuccessful_responses(changes):
    with pytest.raises(ValueError):
        response(**changes)


def test_partial_content_and_measurements_survive_a_failure():
    usage = InferenceUsage(
        duration=DurationMeasurement(
            30.0, MeasurementSource.LOCALLY_OBSERVED, MeasurementScope.END_TO_END_REQUEST
        )
    )
    result = response(
        outcome=InferenceOutcome.FAILED,
        content="Synthetic partial",
        finish_reason=None,
        usage=usage,
        failure=TIMEOUT,
    )
    assert result.content == "Synthetic partial"
    assert result.usage.duration.seconds == 30.0
    assert result.failure.category is InferenceFailureCategory.TIMEOUT


def test_absent_and_empty_content_stay_distinct():
    absent = response(
        outcome=InferenceOutcome.FAILED, content=None, finish_reason=None, failure=TIMEOUT
    )
    assert absent.content is None
    assert response(content="").content == ""


def test_unavailable_usage_is_the_default():
    usage = response().usage
    assert usage == InferenceUsage()
    assert usage.input_tokens is None and usage.duration is None


@pytest.mark.parametrize(
    "changes",
    [
        {"requested_model": "model-a"},
        {"effective_model": "model-a"},
        {"outcome": "success"},
        {"finish_reason": "stop"},
        {"content": b"bytes"},
        {"requested_parameters": None},
        {"effective_parameters": None},
        {"parameter_outcomes": ["seed"]},
        {"usage": None},
        {"failure": "timeout"},
    ],
)
def test_invalid_types_are_rejected(changes):
    with pytest.raises(TypeError):
        response(**changes)


def test_a_response_is_immutable_and_copies_its_outcomes():
    outcomes = [ParameterOutcome("seed", ParameterStatus.UNCONFIRMED)]
    result = response(parameter_outcomes=outcomes)
    outcomes.clear()
    assert len(result.parameter_outcomes) == 1
    with pytest.raises(FrozenInstanceError):
        result.content = "changed"
    hash(result)
