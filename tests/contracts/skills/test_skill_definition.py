"""Contract tests for skill definitions (synthetic data only)."""

from dataclasses import FrozenInstanceError, fields

import pytest

from src.contracts.skills import (
    SkillDefinition,
    SkillInputKind,
    SkillInputRequirement,
    SkillReference,
)

INPUT = SkillInputRequirement("a", SkillInputKind.CASE_FACT, "Declared.", required=True)


def definition(**changes):
    values = {
        "reference": SkillReference("example_skill", "1.0.0"),
        "name": "Example Skill",
        "description": "Illustrative descriptor.",
        "responsibilities": ("Declared responsibility.",),
        "inputs": (INPUT,),
        "instructions": "Declarative instruction content.",
    }
    return SkillDefinition(**(values | changes))


def test_there_is_no_model_tool_credential_or_enabled_field():
    assert [item.name for item in fields(SkillDefinition)] == [
        "reference",
        "name",
        "description",
        "responsibilities",
        "inputs",
        "instructions",
    ]


def test_instructions_are_preserved_exactly_as_data():
    text = "\n# Instructions\n\n  {{ not_a_template }}  \n```python\nraise SystemExit\n```\n"
    assert definition(instructions=text).instructions == text


def test_inputs_may_be_empty():
    assert definition(inputs=()).inputs == ()


def test_definitions_are_immutable_and_copy_their_collections():
    responsibilities, inputs = ["First."], [INPUT]
    item = definition(responsibilities=responsibilities, inputs=inputs)
    responsibilities.append("Second.")
    inputs.clear()
    assert item.responsibilities == ("First.",) and item.inputs == (INPUT,)
    with pytest.raises(FrozenInstanceError):
        item.instructions = "changed"
    hash(item)


@pytest.mark.parametrize(
    "changes",
    [
        {"name": " "},
        {"description": ""},
        {"instructions": " \n "},
        {"responsibilities": ()},
        {"responsibilities": ("",)},
        {
            "inputs": (
                INPUT,
                SkillInputRequirement("a", SkillInputKind.PREVIOUS_SECTION, "d", required=False),
            )
        },
    ],
)
def test_structurally_invalid_definitions(changes):
    with pytest.raises(ValueError):
        definition(**changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"reference": "example_skill"},
        {"instructions": None},
        {"instructions": lambda: None},
        {"responsibilities": "one"},
        {"inputs": ("a",)},
        {"inputs": None},
    ],
)
def test_wrong_types_are_rejected(changes):
    with pytest.raises(TypeError):
        definition(**changes)
