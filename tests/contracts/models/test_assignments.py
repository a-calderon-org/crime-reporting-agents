"""Contract tests for model assignments (synthetic data only)."""

from dataclasses import FrozenInstanceError

import pytest

from src.contracts.models import InferenceParameters, ModelAssignment, ModelReference

MODEL_A = ModelReference("synthetic", "model-a")
MODEL_B = ModelReference("synthetic", "model-b")
CONSUMERS = ("introduction", "development", "conclusion", "orchestrator", "monolithic_baseline")


def test_one_model_can_serve_every_consumer():
    shared = InferenceParameters(temperature=0.3)
    assignments = [ModelAssignment(consumer, MODEL_A, shared) for consumer in CONSUMERS]
    assert {item.model for item in assignments} == {MODEL_A}
    assert [item.consumer_id for item in assignments] == list(CONSUMERS)


def test_consumers_can_have_different_models_and_conditions():
    first = ModelAssignment("introduction", MODEL_A, InferenceParameters(temperature=0.3))
    second = ModelAssignment("development", MODEL_B, InferenceParameters(temperature=0.6))
    assert first.model != second.model
    assert first.parameters.temperature == 0.3
    assert second.parameters.temperature == 0.6


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        (("", MODEL_A, InferenceParameters()), ValueError),
        ((1, MODEL_A, InferenceParameters()), TypeError),
        (("agent", "model-a", InferenceParameters()), TypeError),
        (("agent", MODEL_A, None), TypeError),
    ],
)
def test_invalid_assignments_are_rejected(arguments, error):
    with pytest.raises(error):
        ModelAssignment(*arguments)


def test_an_assignment_is_immutable():
    assignment = ModelAssignment("agent", MODEL_A, InferenceParameters())
    with pytest.raises(FrozenInstanceError):
        assignment.model = MODEL_B
