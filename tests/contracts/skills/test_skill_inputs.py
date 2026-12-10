"""Contract tests for skill input requirements (synthetic data only)."""

from dataclasses import FrozenInstanceError

import pytest

from src.contracts.skills import SkillInputKind, SkillInputRequirement


def requirement(**changes):
    values = {
        "name": "synthetic_location",
        "kind": SkillInputKind.CASE_FACT,
        "description": "Declared input.",
        "required": True,
    }
    return SkillInputRequirement(**(values | changes))


def test_kinds_have_stable_values():
    assert [item.value for item in SkillInputKind] == [
        "case_fact",
        "context_field",
        "previous_section",
    ]


@pytest.mark.parametrize("required", [True, False])
@pytest.mark.parametrize("kind", list(SkillInputKind))
def test_required_and_optional_stay_distinct(kind, required):
    item = requirement(kind=kind, required=required)
    assert item.kind is kind and item.required is required


def test_requirement_must_be_stated():
    with pytest.raises(TypeError):
        SkillInputRequirement("a", SkillInputKind.CASE_FACT, "d")


@pytest.mark.parametrize("changes", [{"name": ""}, {"description": "  "}])
def test_blank_values_are_rejected(changes):
    with pytest.raises(ValueError):
        requirement(**changes)


@pytest.mark.parametrize(
    "changes", [{"kind": "case_fact"}, {"required": 1}, {"required": None}, {"name": 3}]
)
def test_wrong_types_are_rejected(changes):
    with pytest.raises(TypeError):
        requirement(**changes)


def test_requirements_are_immutable():
    with pytest.raises(FrozenInstanceError):
        requirement().required = False
