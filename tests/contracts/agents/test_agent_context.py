"""Contract tests for the assigned context projection (synthetic data only)."""

from dataclasses import FrozenInstanceError, fields

import pytest

from src.contracts.agents import AgentContext
from src.domain import EvidenceStatus, InformationStatus
from synthetic_agents import context, previous_section, supplied_fact, unknown_fact


def test_the_projection_has_no_case_context_or_artifacts():
    assert [item.name for item in fields(AgentContext)] == [
        "case_id",
        "context_revision",
        "report_type",
        "facts",
        "previous_sections",
    ]


def test_status_observations_and_provenance_are_preserved():
    fact, missing = context().facts
    observation = fact.observations[0]
    assert fact == supplied_fact()
    assert observation.source_artifact_id == "artifact-1"
    assert observation.source_locator == "line 3"
    assert observation.evidence_status is EvidenceStatus.REPORTED
    assert missing.status is InformationStatus.UNKNOWN and missing.observations == ()


def test_previous_sections_stay_apart_from_facts_and_keep_their_order():
    sections = [previous_section("b"), previous_section("a")]
    item = context(facts=(), previous_sections=sections)
    assert item.facts == ()
    assert [section.section_id for section in item.previous_sections] == ["b", "a"]


def test_empty_assignments_are_allowed_but_must_be_explicit():
    item = context(facts=[], previous_sections=[])
    assert item.facts == () and item.previous_sections == ()
    with pytest.raises(TypeError):
        AgentContext("case-1", 0, "synthetic_report")


def test_the_collections_are_copied_and_immutable():
    facts = [supplied_fact()]
    item = context(facts=facts)
    facts.append(unknown_fact())
    assert len(item.facts) == 1
    with pytest.raises(FrozenInstanceError):
        item.facts = ()
    hash(item)


@pytest.mark.parametrize(
    "changes",
    [
        {"context_revision": -1},
        {"case_id": ""},
        {"facts": (supplied_fact("f", "a"), unknown_fact("f", "b"))},
        {"facts": (supplied_fact("f1", "a"), unknown_fact("f2", "a"))},
        {"previous_sections": (previous_section("s"), previous_section("s"))},
    ],
)
def test_structurally_invalid_projections(changes):
    with pytest.raises(ValueError):
        context(**changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"context_revision": True},
        {"context_revision": 1.0},
        {"facts": ("fact-1",)},
        {"previous_sections": (supplied_fact(),)},
        {"facts": (previous_section(),)},
    ],
)
def test_wrong_types_are_rejected(changes):
    with pytest.raises(TypeError):
        context(**changes)
