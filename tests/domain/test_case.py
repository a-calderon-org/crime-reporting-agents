"""Contract tests for CaseContext (synthetic data only)."""

import dataclasses

import pytest

from src.domain import (
    CaseContext,
    CaseFact,
    EvidenceStatus,
    FactObservation,
    InformationStatus,
    InputArtifact,
    InputKind,
)


def text(artifact_id, derived_from=()):
    return InputArtifact(
        artifact_id, InputKind.TEXT, "synthetic-source", content=f"Text of {artifact_id}.",
        derived_from=list(derived_from),
    )


def audio(artifact_id):
    return InputArtifact(artifact_id, InputKind.AUDIO, "synthetic-recorder", content_reference="store://a")


def observation(observation_id, source, value="v"):
    return FactObservation(observation_id, value, source, EvidenceStatus.REPORTED)


def supplied(fact_id, key, source="art-1", value="v"):
    return CaseFact(fact_id, key, InformationStatus.SUPPLIED, [observation(f"obs-{fact_id}", source, value)])


def context(artifacts=(), facts=(), **overrides):
    fields = dict(case_id="case-1", report_type="theft", revision=1, artifacts=list(artifacts), facts=list(facts))
    fields.update(overrides)
    return CaseContext(**fields)


def test_empty_initial_snapshot_is_valid():
    ctx = context(revision=0)
    assert ctx.artifacts == () and ctx.facts == ()


def test_report_types_and_fact_keys_are_extensible():
    for report_type in ("theft", "traffic-incident", "custom type 42"):
        ctx = context([text("art-1")], [supplied("f1", f"{report_type}.field")], report_type=report_type)
        assert ctx.report_type == report_type


def test_no_crime_specific_field_is_mandatory():
    assert context([text("art-1")], [supplied("f1", "anything.at.all")])


def test_all_supplied_artifacts_and_facts_are_preserved_in_order():
    artifacts = [text("art-2"), text("art-1"), audio("art-3")]
    facts = [supplied("f2", "b", "art-2"), supplied("f1", "a", "art-1")]
    ctx = context(artifacts, facts)
    assert ctx.artifacts == tuple(artifacts)
    assert ctx.facts == tuple(facts)


def test_unresolved_and_contradictory_facts_are_preserved():
    contradictory = CaseFact(
        "f-contra", "plate", InformationStatus.CONTRADICTORY,
        [observation("o1", "art-1", "AAA"), observation("o2", "art-2", "BBB")],
    )
    unknown = CaseFact("f-unknown", "witness", InformationStatus.UNKNOWN)
    pending = CaseFact("f-pending", "time", InformationStatus.PENDING_CLARIFICATION)
    not_applicable = CaseFact("f-na", "injuries", InformationStatus.NOT_APPLICABLE)
    ctx = context([text("art-1"), text("art-2")], [contradictory, unknown, pending, not_applicable])
    assert [f.status for f in ctx.facts] == [
        InformationStatus.CONTRADICTORY,
        InformationStatus.UNKNOWN,
        InformationStatus.PENDING_CLARIFICATION,
        InformationStatus.NOT_APPLICABLE,
    ]
    assert len(ctx.facts[0].observations) == 2


def test_duplicate_artifact_identifiers_are_rejected():
    with pytest.raises(ValueError):
        context([text("art-1"), text("art-1")])


def test_duplicate_fact_identifiers_are_rejected():
    with pytest.raises(ValueError):
        context([text("art-1")], [supplied("f1", "a"), supplied("f1", "b")])


def test_duplicate_semantic_fact_keys_are_rejected():
    with pytest.raises(ValueError):
        context([text("art-1")], [supplied("f1", "same"), supplied("f2", "same")])


def test_observation_sources_must_resolve_within_the_context():
    with pytest.raises(ValueError):
        context([text("art-1")], [supplied("f1", "a", source="art-missing")])
    with pytest.raises(ValueError):
        context([], [supplied("f1", "a", source="art-1")])


def test_every_observation_of_a_fact_must_resolve():
    fact = CaseFact(
        "f1", "a", InformationStatus.PENDING_CLARIFICATION,
        [observation("o1", "art-1"), observation("o2", "art-missing")],
    )
    with pytest.raises(ValueError):
        context([text("art-1")], [fact])


def test_derivation_references_must_resolve_within_the_context():
    with pytest.raises(ValueError):
        context([text("art-2", derived_from=["art-1"])])
    ctx = context([audio("art-1"), text("art-2", derived_from=["art-1"])])
    assert ctx.artifacts[1].derived_from == ("art-1",)


def test_original_artifacts_are_preserved_beside_derived_ones():
    original, transcript = audio("art-1"), text("art-2", derived_from=["art-1"])
    ctx = context([original, transcript], [supplied("f1", "a", source="art-2")])
    assert original in ctx.artifacts and transcript in ctx.artifacts


def test_two_artifact_derivation_cycles_are_rejected():
    with pytest.raises(ValueError, match="cyclic"):
        context([text("a", ["b"]), text("b", ["a"])])


def test_longer_derivation_cycles_are_rejected():
    with pytest.raises(ValueError, match="cyclic"):
        context([text("a", ["b"]), text("b", ["c"]), text("c", ["d"]), text("d", ["b"]), text("e")])


def test_acyclic_diamond_derivations_are_accepted():
    ctx = context(
        [audio("root"), text("left", ["root"]), text("right", ["root"]), text("merged", ["left", "right"])]
    )
    assert len(ctx.artifacts) == 4


def test_revision_must_be_a_non_negative_integer():
    for bad in (-1,):
        with pytest.raises(ValueError):
            context(revision=bad)
    for bad in (True, 1.0, "1", None):
        with pytest.raises(TypeError):
            context(revision=bad)


def test_identifiers_must_not_be_blank():
    with pytest.raises(ValueError):
        context(case_id="")
    with pytest.raises(ValueError):
        context(report_type="  ")


def test_collections_must_hold_the_right_entities():
    with pytest.raises(TypeError):
        context(["not an artifact"])
    with pytest.raises(TypeError):
        CaseContext("case-1", "theft", 1, facts=[text("art-1")])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        CaseContext("case-1", "theft", 1, artifacts="art-1")  # type: ignore[arg-type]


def test_snapshot_is_immutable():
    ctx = context([text("art-1")], [supplied("f1", "a")])
    with pytest.raises(dataclasses.FrozenInstanceError):
        ctx.revision = 2  # type: ignore[misc]
    with pytest.raises(AttributeError):
        ctx.artifacts.append(text("art-2"))  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        ctx.facts.append(supplied("f2", "b"))  # type: ignore[attr-defined]


def test_constructor_inputs_cannot_modify_a_snapshot_later():
    artifacts = [text("art-1")]
    facts = [supplied("f1", "a")]
    ctx = context(artifacts, facts)
    artifacts.append(text("art-2"))
    facts.clear()
    assert len(ctx.artifacts) == 1 and len(ctx.facts) == 1


def test_nested_values_are_isolated_from_the_original_input():
    form = {"people": [{"name": "Synthetic Person"}]}
    artifact = InputArtifact("art-1", InputKind.FORM, "form", content=form)
    ctx = context([artifact])
    form["people"][0]["name"] = "changed"
    assert ctx.artifacts[0].content["people"][0]["name"] == "Synthetic Person"


def test_replacement_snapshot_leaves_the_earlier_one_untouched():
    first = context([text("art-1")], [supplied("f1", "a")], revision=1)
    second = context(
        list(first.artifacts) + [text("art-2")],
        list(first.facts) + [supplied("f2", "b", source="art-2")],
        revision=2,
    )
    assert first.revision == 1 and len(first.artifacts) == 1 and len(first.facts) == 1
    assert second.revision == 2 and len(second.artifacts) == 2 and len(second.facts) == 2
    assert first != second


def test_equal_snapshots_are_equal_and_hashable():
    first = context([text("art-1")], [supplied("f1", "a")])
    second = context([text("art-1")], [supplied("f1", "a")])
    assert first == second
    assert len({first, second}) == 1
