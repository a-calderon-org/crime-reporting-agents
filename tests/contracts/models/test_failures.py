"""Contract tests for inference failures (synthetic data only)."""

from dataclasses import FrozenInstanceError

import pytest

from src.contracts.models import InferenceFailure, InferenceFailureCategory

PARAMETER = InferenceFailureCategory.UNSUPPORTED_PARAMETER
CAPABILITY = InferenceFailureCategory.UNSUPPORTED_CAPABILITY


def test_categories_have_stable_values():
    assert [item.value for item in InferenceFailureCategory] == [
        "unsupported_capability",
        "unsupported_parameter",
        "context_limit_exceeded",
        "model_unavailable",
        "timeout",
        "resource_exhausted",
        "provider_error",
        "unknown",
    ]


def test_structured_information_is_kept():
    failure = InferenceFailure(
        InferenceFailureCategory.PROVIDER_ERROR,
        "Synthetic provider error.",
        provider_error_code="E-100",
    )
    assert failure.provider_error_code == "E-100"
    assert failure.unsupported_parameter is None
    with pytest.raises(FrozenInstanceError):
        failure.description = "changed"


def test_unsupported_failures_name_what_is_unsupported():
    assert InferenceFailure(PARAMETER, "x", unsupported_parameter="seed").unsupported_parameter
    assert InferenceFailure(CAPABILITY, "x", unsupported_capability="audio").unsupported_capability


@pytest.mark.parametrize(
    "arguments",
    [
        {"category": PARAMETER},
        {"category": CAPABILITY},
        {"category": PARAMETER, "unsupported_capability": "audio"},
        {"category": InferenceFailureCategory.TIMEOUT, "unsupported_parameter": "seed"},
        {"category": InferenceFailureCategory.UNKNOWN, "unsupported_capability": "audio"},
    ],
)
def test_invalid_identifier_combinations(arguments):
    with pytest.raises(ValueError):
        InferenceFailure(description="Synthetic.", **arguments)


@pytest.mark.parametrize(
    "description",
    [
        "",
        "   ",
        "Authorization: Basic c3ludGhldGlj",
        "Request failed with Bearer synthetic-token-value",
        "Cannot reach https://user:synthetic@example.invalid",
    ],
)
def test_blank_or_credential_bearing_descriptions_are_rejected(description):
    with pytest.raises(ValueError):
        InferenceFailure(InferenceFailureCategory.UNKNOWN, description)


@pytest.mark.parametrize(
    "arguments",
    [
        {"category": "timeout", "description": "x"},
        {"category": InferenceFailureCategory.TIMEOUT, "description": RuntimeError("x")},
        {
            "category": InferenceFailureCategory.TIMEOUT,
            "description": "x",
            "provider_error_code": RuntimeError("x"),
        },
    ],
)
def test_exception_objects_and_wrong_types_are_rejected(arguments):
    with pytest.raises(TypeError):
        InferenceFailure(**arguments)
