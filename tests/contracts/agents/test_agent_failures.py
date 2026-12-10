"""Contract tests for agent failures (synthetic data only)."""

from dataclasses import FrozenInstanceError

import pytest

from src.contracts.agents import AgentFailure, AgentFailureCategory
from synthetic_agents import REFERENCES, TIMEOUT

UNAVAILABLE = AgentFailureCategory.SKILL_UNAVAILABLE
MISSING = AgentFailureCategory.SKILL_INPUT_MISSING
MODEL_FAILURE = AgentFailureCategory.MODEL_FAILURE
OTHER = (
    AgentFailureCategory.INVALID_CONTEXT,
    AgentFailureCategory.INVALID_OUTPUT,
    AgentFailureCategory.EXECUTION_FAILURE,
    AgentFailureCategory.UNKNOWN,
)


def test_categories_have_stable_values():
    assert [item.value for item in AgentFailureCategory] == [
        "invalid_context",
        "skill_unavailable",
        "skill_input_missing",
        "model_failure",
        "invalid_output",
        "execution_failure",
        "unknown",
    ]


def test_skill_failures_are_attributed():
    assert AgentFailure(UNAVAILABLE, "x", skill=REFERENCES[0]).skill == REFERENCES[0]
    missing = AgentFailure(MISSING, "x", skill=REFERENCES[0], missing_input="synthetic_location")
    assert missing.missing_input == "synthetic_location"


def test_model_failures_keep_the_inference_failure_with_or_without_a_request():
    lookup = AgentFailure(MODEL_FAILURE, "Capability lookup failed.", inference_failure=TIMEOUT)
    assert lookup.inference_failure is TIMEOUT and lookup.inference_request_id is None
    call = AgentFailure(
        MODEL_FAILURE, "x", inference_failure=TIMEOUT, inference_request_id="inference-1"
    )
    assert call.inference_request_id == "inference-1"


@pytest.mark.parametrize("category", OTHER)
def test_other_categories_need_no_attribution(category):
    failure = AgentFailure(category, "x", inference_request_id="inference-1")
    assert failure.skill is None and failure.inference_failure is None


@pytest.mark.parametrize(
    "arguments",
    [
        {"category": UNAVAILABLE},
        {"category": MISSING, "skill": REFERENCES[0]},
        {"category": MISSING, "missing_input": "x"},
        {"category": UNAVAILABLE, "skill": REFERENCES[0], "missing_input": "x"},
        {"category": MODEL_FAILURE},
        {"category": AgentFailureCategory.UNKNOWN, "skill": REFERENCES[0]},
        {"category": AgentFailureCategory.UNKNOWN, "inference_failure": TIMEOUT},
    ],
)
def test_invalid_attribution(arguments):
    with pytest.raises(ValueError):
        AgentFailure(description="Synthetic.", **arguments)


@pytest.mark.parametrize(
    "description",
    ["", "  ", "Authorization: Basic c3ludGhldGlj", "see https://u:synthetic@example.invalid"],
)
def test_blank_or_credential_bearing_descriptions_are_rejected(description):
    with pytest.raises(ValueError):
        AgentFailure(AgentFailureCategory.UNKNOWN, description)


@pytest.mark.parametrize(
    "arguments",
    [
        {"category": "unknown", "description": "x"},
        {"category": AgentFailureCategory.UNKNOWN, "description": RuntimeError("x")},
        {"category": MODEL_FAILURE, "description": "x", "inference_failure": RuntimeError("x")},
        {"category": UNAVAILABLE, "description": "x", "skill": "skill_one"},
    ],
)
def test_exception_objects_and_wrong_types_are_rejected(arguments):
    with pytest.raises(TypeError):
        AgentFailure(**arguments)


def test_failures_are_immutable():
    with pytest.raises(FrozenInstanceError):
        AgentFailure(AgentFailureCategory.UNKNOWN, "x").description = "y"
