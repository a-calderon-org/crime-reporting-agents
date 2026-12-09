"""Contract tests for FactObservation and CaseFact (synthetic data only)."""

import dataclasses

import pytest

from src.domain import CaseFact, EvidenceStatus, FactObservation, FrozenMap, InformationStatus


def observation(observation_id="obs-1", value="blue car", source="art-1", **overrides):
    fields = dict(
        observation_id=observation_id,
        value=value,
        source_artifact_id=source,
        evidence_status=EvidenceStatus.REPORTED,
    )
    fields.update(overrides)
    return FactObservation(**fields)


def fact(status, observations=(), **overrides):
    fields = dict(fact_id="fact-1", key="vehicle.color", status=status, observations=list(observations))
    fields.update(overrides)
    return CaseFact(**fields)


# --- FactObservation ---------------------------------------------------------


def test_observation_retains_its_source_and_locator():
    obs = observation(source="art-9", source_locator="line 4")
    assert obs.source_artifact_id == "art-9"
    assert obs.source_locator == "line 4"


def test_observation_requires_a_source_artifact():
    with pytest.raises(TypeError):
        observation(source=None)
    with pytest.raises(ValueError):
        observation(source="")


@pytest.mark.parametrize("value", [False, 0, 0.0, "", (), FrozenMap()])
def test_falsy_values_are_valid_observed_values(value):
    stored = observation(value=value).value
    assert stored == value
    assert type(stored) is type(value)


def test_empty_mutable_collections_are_valid_observed_values():
    assert observation(value=[]).value == ()
    assert observation(value={}).value == FrozenMap()


def test_top_level_null_value_is_rejected_but_nested_null_is_kept():
    with pytest.raises(ValueError):
        observation(value=None)
    assert observation(value={"middle_name": None}).value["middle_name"] is None


def test_observation_value_is_deeply_immutable_and_isolated():
    source = {"plates": ["AAA-000"]}
    obs = observation(value=source)
    source["plates"].append("BBB-111")
    assert isinstance(obs.value, FrozenMap)
    assert obs.value["plates"] == ("AAA-000",)
    with pytest.raises(dataclasses.FrozenInstanceError):
        obs.value = "other"  # type: ignore[misc]


def test_observation_rejects_unsupported_values():
    with pytest.raises(TypeError):
        observation(value=object())
    with pytest.raises(ValueError):
        observation(value=float("inf"))


def test_reported_and_unverified_are_distinct_from_verified():
    assert observation(evidence_status=EvidenceStatus.REPORTED).evidence_status is EvidenceStatus.REPORTED
    assert observation(evidence_status=EvidenceStatus.UNVERIFIED).evidence_status is EvidenceStatus.UNVERIFIED
    verified = observation(
        evidence_status=EvidenceStatus.VERIFIED, verification_reference="records-check-7"
    )
    assert verified.evidence_status is EvidenceStatus.VERIFIED
    assert verified.verification_reference == "records-check-7"


def test_verified_requires_explicit_attribution():
    with pytest.raises(ValueError):
        observation(evidence_status=EvidenceStatus.VERIFIED)
    with pytest.raises(ValueError):
        observation(evidence_status=EvidenceStatus.VERIFIED, verification_reference="  ")


@pytest.mark.parametrize("status", [EvidenceStatus.REPORTED, EvidenceStatus.UNVERIFIED])
def test_only_verified_observations_may_carry_a_verification_reference(status):
    with pytest.raises(ValueError):
        observation(evidence_status=status, verification_reference="records-check-7")


def test_evidence_status_is_required_and_never_coerced():
    with pytest.raises(TypeError):
        observation(evidence_status="verified")
    with pytest.raises(TypeError):
        FactObservation("obs-1", "x", "art-1")  # type: ignore[call-arg]


def test_observation_identifiers_must_not_be_blank():
    with pytest.raises(ValueError):
        observation(observation_id="")
    with pytest.raises(ValueError):
        observation(source="  ")


# --- CaseFact: the five information states ------------------------------------


def test_supplied_fact_with_one_observation_is_unambiguous():
    obs = observation()
    supplied = fact(InformationStatus.SUPPLIED, [obs])
    assert supplied.selected_observation == obs
    assert supplied.selected_observation_id is None


def test_supplied_fact_requires_an_observation():
    with pytest.raises(ValueError):
        fact(InformationStatus.SUPPLIED)


def test_supplied_fact_with_a_resolved_conflict_keeps_all_observations():
    first, second = observation("obs-1", "blue car"), observation("obs-2", "green car", source="art-2")
    resolved = fact(
        InformationStatus.SUPPLIED,
        [first, second],
        selected_observation_id="obs-2",
        resolution_reference="clarification-3",
    )
    assert resolved.observations == (first, second)
    assert resolved.selected_observation == second


def test_several_observations_never_resolve_silently():
    first, second = observation("obs-1"), observation("obs-2", "green car")
    with pytest.raises(ValueError):
        fact(InformationStatus.SUPPLIED, [first, second])
    with pytest.raises(ValueError):
        fact(InformationStatus.SUPPLIED, [first, second], selected_observation_id="obs-1")
    with pytest.raises(ValueError):
        fact(InformationStatus.SUPPLIED, [first, second], resolution_reference="clarification-3")


def test_identical_values_are_not_treated_as_agreement():
    first, second = observation("obs-1", "blue car"), observation("obs-2", "blue car", source="art-2")
    with pytest.raises(ValueError):
        fact(InformationStatus.SUPPLIED, [first, second])


def test_unknown_fact_has_no_value_source_or_selection():
    unknown = fact(InformationStatus.UNKNOWN)
    assert unknown.observations == ()
    assert unknown.selected_observation is None
    with pytest.raises(ValueError):
        fact(InformationStatus.UNKNOWN, [observation()])


def test_not_applicable_is_distinct_from_unknown():
    not_applicable = fact(InformationStatus.NOT_APPLICABLE)
    assert not_applicable.status is InformationStatus.NOT_APPLICABLE
    assert not_applicable.status is not InformationStatus.UNKNOWN
    assert not_applicable.selected_observation is None
    with pytest.raises(ValueError):
        fact(InformationStatus.NOT_APPLICABLE, [observation()])


def test_contradictory_fact_preserves_every_observation_and_selects_none():
    first, second = observation("obs-1", "blue car"), observation("obs-2", "green car", source="art-2")
    contradictory = fact(InformationStatus.CONTRADICTORY, [first, second])
    assert contradictory.observations == (first, second)
    assert contradictory.selected_observation_id is None
    assert contradictory.selected_observation is None


def test_contradictory_fact_needs_two_observations_and_no_selection():
    with pytest.raises(ValueError):
        fact(InformationStatus.CONTRADICTORY)
    with pytest.raises(ValueError):
        fact(InformationStatus.CONTRADICTORY, [observation()])
    first, second = observation("obs-1"), observation("obs-2", "green car")
    with pytest.raises(ValueError):
        fact(InformationStatus.CONTRADICTORY, [first, second], selected_observation_id="obs-1")


@pytest.mark.parametrize("count", [0, 1, 2])
def test_pending_clarification_keeps_prior_observations(count):
    observations = [observation(f"obs-{i}", f"value {i}") for i in range(count)]
    pending = fact(InformationStatus.PENDING_CLARIFICATION, observations)
    assert pending.observations == tuple(observations)
    assert pending.selected_observation is None


def test_pending_clarification_does_not_select_an_observation():
    with pytest.raises(ValueError):
        fact(InformationStatus.PENDING_CLARIFICATION, [observation()], selected_observation_id="obs-1")


def test_status_is_required_and_never_coerced():
    with pytest.raises(TypeError):
        fact("supplied", [observation()])


# --- CaseFact: references and identifiers --------------------------------------


def test_selected_observation_must_resolve():
    with pytest.raises(ValueError):
        fact(
            InformationStatus.SUPPLIED,
            [observation()],
            selected_observation_id="missing",
        )


def test_resolution_reference_requires_a_selection():
    with pytest.raises(ValueError):
        fact(InformationStatus.SUPPLIED, [observation()], resolution_reference="clarification-3")


def test_observation_identifiers_must_be_unique_within_a_fact():
    with pytest.raises(ValueError):
        fact(InformationStatus.PENDING_CLARIFICATION, [observation("obs-1"), observation("obs-1", "other")])


def test_observations_must_be_fact_observations():
    with pytest.raises(TypeError):
        fact(InformationStatus.PENDING_CLARIFICATION, ["not an observation"])
    with pytest.raises(TypeError):
        CaseFact("fact-1", "k", InformationStatus.UNKNOWN, observations="obs")  # type: ignore[arg-type]


def test_fact_identifier_and_key_must_not_be_blank():
    with pytest.raises(ValueError):
        fact(InformationStatus.UNKNOWN, fact_id="")
    with pytest.raises(ValueError):
        fact(InformationStatus.UNKNOWN, key=" ")


def test_fact_keys_are_extensible_strings():
    assert fact(InformationStatus.UNKNOWN, key="custom.domain-specific/field 7").key


def test_observation_order_is_preserved_and_input_is_copied():
    observations = [observation("obs-2", "b"), observation("obs-1", "a")]
    pending = fact(InformationStatus.PENDING_CLARIFICATION, observations)
    observations.append(observation("obs-3", "c"))
    assert [o.observation_id for o in pending.observations] == ["obs-2", "obs-1"]
    assert isinstance(pending.observations, tuple)


def test_facts_are_immutable():
    unknown = fact(InformationStatus.UNKNOWN)
    with pytest.raises(dataclasses.FrozenInstanceError):
        unknown.status = InformationStatus.SUPPLIED  # type: ignore[misc]


def test_evidence_status_is_not_derived_from_information_status():
    obs = observation()
    for status in (InformationStatus.SUPPLIED, InformationStatus.PENDING_CLARIFICATION):
        assert fact(status, [obs]).observations[0].evidence_status is EvidenceStatus.REPORTED
