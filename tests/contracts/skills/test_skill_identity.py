"""Contract tests for skill identity (synthetic data only)."""

from dataclasses import FrozenInstanceError

import pytest

from src.contracts.skills import SkillReference


def test_identity_and_version_are_explicit():
    reference = SkillReference("example_skill", "1.0.0")
    assert (reference.skill_id, reference.version) == ("example_skill", "1.0.0")
    with pytest.raises(TypeError):
        SkillReference("example_skill")


def test_versions_distinguish_references():
    assert SkillReference("a", "1.0.0") != SkillReference("a", "1.0.1")
    assert len({SkillReference("a", "1"), SkillReference("a", "1")}) == 1


@pytest.mark.parametrize("value", ["", " ", " x", "a\nb"])
def test_blank_identifiers_are_rejected(value):
    with pytest.raises(ValueError):
        SkillReference(value, "1")
    with pytest.raises(ValueError):
        SkillReference("a", value)


@pytest.mark.parametrize("value", [None, 1, 1.0])
def test_versions_are_not_coerced(value):
    with pytest.raises(TypeError):
        SkillReference("a", value)


def test_references_are_immutable():
    with pytest.raises(FrozenInstanceError):
        SkillReference("a", "1").version = "2"
