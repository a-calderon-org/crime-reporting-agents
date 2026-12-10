"""Processing results, candidate observations and request-to-result validation."""

import pytest
from synthetic_inputs import (
    AUDIO,
    FAILURE,
    candidate,
    derived,
    processing_request,
    processing_result,
)

from src.contracts.inputs import (
    InputProcessingFailure,
    InputProcessingFailureCategory,
    InputProcessingOutcome,
    InputProcessingResult,
    InputProcessor,
    validate_input_processing_result,
)
from src.domain import EvidenceStatus, FrozenMap

_OUTCOME = InputProcessingOutcome


def check(**changes):
    validate_input_processing_result(processing_request(), processing_result(**changes))


def test_multi_level_lineage_keeps_every_step():
    # Listed leaf first: validation does not depend on the order.
    artifacts = (derived("normalized-001", "transcript-001"), derived())
    candidates = (
        candidate("obs-1", source="audio-001", source_locator="00:01"),
        candidate("obs-2", source="normalized-001"),
    )
    check(derived_artifacts=artifacts, candidate_observations=candidates)
    assert AUDIO.derived_from == ()


def test_derivative_in_another_language_is_allowed():
    check(derived_artifacts=(derived(language="de"),))


def test_success_may_produce_nothing():
    check(derived_artifacts=(), candidate_observations=())


@pytest.mark.parametrize(
    ("artifacts", "message"),
    [
        ((derived("audio-001", "transcript-9"),), "reuses the original identifier"),
        ((derived("transcript-001", "unknown-1"),), "neither the request artifact"),
        ((derived(), derived("other-1", "audio-001", "audio-999")), "neither the request"),
        ((derived("a-1", "b-1"), derived("b-1", "a-1")), "cyclic"),
        ((derived("a-1", "audio-001", "b-1"), derived("b-1", "a-1")), "cyclic"),
    ],
)
def test_invalid_lineage_is_rejected(artifacts, message):
    with pytest.raises(ValueError, match=message):
        check(derived_artifacts=artifacts, candidate_observations=())


def test_duplicate_derivatives_and_underived_artifacts_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        processing_result(derived_artifacts=(derived(), derived()))
    with pytest.raises(ValueError, match="no derivation source"):
        processing_result(derived_artifacts=(AUDIO,))


def test_request_identity_must_match():
    with pytest.raises(ValueError, match="request_id"):
        check(request_id="processing-2")


def test_candidate_must_cite_the_original_or_a_derivative():
    with pytest.raises(ValueError, match="unauthorized artifact"):
        check(candidate_observations=(candidate(source="unrelated-1"),))


def test_verified_candidates_are_rejected():
    with pytest.raises(ValueError, match="VERIFIED"):
        candidate(status=EvidenceStatus.VERIFIED, verification_reference="synthetic-check")
    assert candidate(status=EvidenceStatus.UNVERIFIED)


def test_contradictory_candidates_are_preserved_independently():
    candidates = (candidate("obs-1", value=True), candidate("obs-2", value=1))
    result = processing_result(candidate_observations=list(candidates))
    assert result.candidate_observations == candidates
    assert [type(c.observation.value) for c in result.candidate_observations] == [bool, int]


def test_candidate_values_are_immutable():
    value = {"items": [1]}
    item = candidate(value=value)
    value["items"].append(2)
    assert item.observation.value == FrozenMap({"items": [1]})


def test_duplicate_observation_identifiers_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        processing_result(candidate_observations=(candidate(), candidate(key="other_key")))


@pytest.mark.parametrize(
    ("outcome", "artifacts", "candidates", "failure"),
    [
        (_OUTCOME.PARTIAL, (derived(),), (), FAILURE),
        (_OUTCOME.PARTIAL, (), (candidate(source="audio-001"),), FAILURE),
        (_OUTCOME.FAILED, (), (), FAILURE),
    ],
)
def test_valid_unsuccessful_results(outcome, artifacts, candidates, failure):
    check(
        outcome=outcome,
        derived_artifacts=artifacts,
        candidate_observations=candidates,
        failure=failure,
    )


@pytest.mark.parametrize(
    ("outcome", "artifacts", "candidates", "failure"),
    [
        (_OUTCOME.SUCCESS, (), (), FAILURE),
        (_OUTCOME.PARTIAL, (), (), FAILURE),
        (_OUTCOME.PARTIAL, (derived(),), (), None),
        (_OUTCOME.FAILED, (), (), None),
        (_OUTCOME.FAILED, (derived(),), (), FAILURE),
        (_OUTCOME.FAILED, (), (candidate(),), FAILURE),
    ],
)
def test_invalid_outcome_combinations(outcome, artifacts, candidates, failure):
    with pytest.raises(ValueError):
        InputProcessingResult("processing-1", outcome, artifacts, candidates, failure)


@pytest.mark.parametrize("description", [" ", "password=synthetic"])
def test_failure_description_is_checked(description):
    with pytest.raises(ValueError):
        InputProcessingFailure(InputProcessingFailureCategory.UNKNOWN, description)


def test_processor_protocol_is_structural():
    class StandIn:
        """Test-only stand-in returning a prebuilt result; it processes nothing."""

        def process(self, request):
            return processing_result()

    processor: InputProcessor = StandIn()
    request = processing_request()
    validate_input_processing_result(request, processor.process(request))
