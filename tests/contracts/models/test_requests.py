"""Contract tests for inference requests (synthetic data only)."""

from dataclasses import FrozenInstanceError

import pytest

from src.contracts.models import (
    InferenceParameters,
    MessageRole,
    ModelMessage,
    ModelReference,
    ModelRequest,
)

MODEL = ModelReference("synthetic", "model-a", "rev-1")
MESSAGES = (
    ModelMessage(MessageRole.SYSTEM, "Synthetic instruction."),
    ModelMessage(MessageRole.USER, "  Synthetic question?  "),
    ModelMessage(MessageRole.ASSISTANT, ""),
    ModelMessage(MessageRole.USER, "Follow-up."),
)


def test_order_identity_and_conditions_are_preserved():
    parameters = InferenceParameters(temperature=0.3)
    request = ModelRequest("req-1", MODEL, MESSAGES, parameters)
    assert request.messages == MESSAGES
    assert request.model == MODEL
    assert request.parameters is parameters


def test_the_message_list_is_copied():
    source = list(MESSAGES)
    request = ModelRequest("req-1", MODEL, source, InferenceParameters())
    source.reverse()
    source.pop()
    assert request.messages == MESSAGES
    with pytest.raises(FrozenInstanceError):
        request.messages = ()


def test_at_least_one_message_is_required():
    with pytest.raises(ValueError):
        ModelRequest("req-1", MODEL, [], InferenceParameters())


@pytest.mark.parametrize(
    "changes",
    [
        {"request_id": 1},
        {"model": "model-a"},
        {"messages": "text"},
        {"messages": [{"role": "user", "content": "x"}]},
        {"parameters": {}},
        {"parameters": None},
    ],
)
def test_invalid_nested_types_are_rejected(changes):
    arguments = {
        "request_id": "req-1",
        "model": MODEL,
        "messages": MESSAGES,
        "parameters": InferenceParameters(),
    }
    with pytest.raises(TypeError):
        ModelRequest(**(arguments | changes))


def test_parameters_must_be_stated_explicitly():
    with pytest.raises(TypeError):
        ModelRequest("req-1", MODEL, MESSAGES)
