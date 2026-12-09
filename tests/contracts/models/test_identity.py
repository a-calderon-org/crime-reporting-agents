"""Contract tests for model identity (synthetic data only)."""

from dataclasses import FrozenInstanceError

import pytest

from src.contracts.models import ModelReference


def test_identifiers_are_extensible_strings():
    reference = ModelReference("synthetic-provider", "synthetic-org/model-7b", "rev-1")
    assert reference.provider_id == "synthetic-provider"
    assert reference.model_id == "synthetic-org/model-7b"
    assert reference.revision == "rev-1"


def test_an_unknown_revision_stays_unknown():
    assert ModelReference("p", "m").revision is None


@pytest.mark.parametrize("value", [None, 3, b"p", True])
@pytest.mark.parametrize("position", [0, 1])
def test_provider_and_model_require_strings(position, value):
    arguments = ["p", "m"]
    arguments[position] = value
    with pytest.raises(TypeError):
        ModelReference(*arguments)


@pytest.mark.parametrize("value", ["", "  ", " padded", "line\nbreak"])
def test_blank_or_malformed_identifiers_are_rejected(value):
    for arguments in ((value, "m"), ("p", value), ("p", "m", value)):
        with pytest.raises(ValueError):
            ModelReference(*arguments)


def test_a_reference_is_immutable_and_hashable():
    reference = ModelReference("p", "m")
    with pytest.raises(FrozenInstanceError):
        reference.revision = "rev-2"
    assert {reference, ModelReference("p", "m")} == {reference}
