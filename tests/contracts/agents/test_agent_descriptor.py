"""Contract tests for agent descriptors (synthetic data only)."""

from dataclasses import FrozenInstanceError, fields

import pytest

from src.contracts.agents import AgentDescriptor
from synthetic_agents import descriptor


@pytest.mark.parametrize(
    ("agent_id", "section_type"),
    [
        ("introduction", "introduction"),
        ("development", "development"),
        ("conclusion", "conclusion"),
        ("future-agent", "annex_of_evidence"),
    ],
)
def test_one_contract_fits_every_agent_definition(agent_id, section_type):
    item = descriptor(agent_id=agent_id, section_type=section_type)
    assert (item.agent_id, item.section_type, item.version) == (agent_id, section_type, "1.0.0")


def test_the_descriptor_holds_no_assignment():
    assert [item.name for item in fields(AgentDescriptor)] == [
        "agent_id",
        "name",
        "version",
        "responsibilities",
        "section_type",
    ]


@pytest.mark.parametrize(
    "changes",
    [
        {"agent_id": ""},
        {"version": " 1.0 "},
        {"name": "   "},
        {"section_type": ""},
        {"responsibilities": ()},
        {"responsibilities": ("ok", " ")},
    ],
)
def test_blank_metadata_is_rejected(changes):
    with pytest.raises(ValueError):
        descriptor(**changes)


@pytest.mark.parametrize(
    "changes",
    [{"agent_id": None}, {"version": 1}, {"responsibilities": "one"}, {"responsibilities": (1,)}],
)
def test_wrong_types_are_rejected(changes):
    with pytest.raises(TypeError):
        descriptor(**changes)


def test_descriptors_are_immutable_and_copy_their_input():
    responsibilities = ["First."]
    item = descriptor(responsibilities=responsibilities)
    responsibilities.append("Second.")
    assert item.responsibilities == ("First.",)
    with pytest.raises(FrozenInstanceError):
        item.version = "2.0.0"
    hash(item)
