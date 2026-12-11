"""INT-01 and INT-02: input processing, domain case context and conversation state."""

from dataclasses import replace

import pytest
from synthetic_integration import (
    ASKED,
    AUDIO,
    CASE,
    CLARIFICATION,
    COLLECTED,
    LANGUAGES,
    PROCESSING_REQUEST,
    PROCESSING_RESULT,
    QUESTION_MESSAGE,
    REVISION,
    STATEMENT_MESSAGE,
    conversation_snapshot,
    replace_fact,
    section,
)

from src.contracts.conversation import (
    ConversationMessage,
    ConversationRole,
    validate_conversation_progression,
)
from src.contracts.inputs import (
    CandidateObservation,
    InputProcessingRequest,
    validate_input_processing_result,
)
from src.domain import (
    CaseContext,
    ClarificationStatus,
    ConversationStage,
    EvidenceStatus,
    FactObservation,
    InformationStatus,
    InputArtifact,
    InputKind,
)


def _lineage(case, artifact_id):
    """Original artifacts that ``artifact_id`` derives from, following the case."""
    by_id = {artifact.artifact_id: artifact for artifact in case.artifacts}
    pending, originals = [artifact_id], set()
    while pending:
        artifact = by_id[pending.pop()]
        if artifact.derived_from:
            pending.extend(artifact.derived_from)
        else:
            originals.add(artifact.artifact_id)
    return originals


# --- INT-01: input and domain compatibility ------------------------------------------


def test_processed_input_becomes_attributable_case_facts():
    validate_input_processing_result(PROCESSING_REQUEST, PROCESSING_RESULT)

    # The derived artifacts and candidate observations of the processing result are
    # exactly what the consolidated case context holds.
    assert set(PROCESSING_RESULT.derived_artifacts) <= set(CASE.artifacts)
    candidates = {c.key: c.observation for c in PROCESSING_RESULT.candidate_observations}
    for fact in CASE.facts:
        for observation in fact.observations:
            assert candidates[fact.key] == observation
            # Every observation traces back to the original authorized input.
            assert _lineage(CASE, observation.source_artifact_id) == {AUDIO.artifact_id}


def test_processing_rejects_observation_without_authorized_source():
    unrelated = CandidateObservation(
        "synthetic_location",
        FactObservation("obs-x", "Synthetic", "unrelated-artifact", EvidenceStatus.REPORTED),
    )
    result = replace(PROCESSING_RESULT, candidate_observations=(unrelated,))
    with pytest.raises(ValueError, match="unauthorized artifact"):
        validate_input_processing_result(PROCESSING_REQUEST, result)


def test_processing_result_must_belong_to_the_processed_artifact():
    other_audio = replace(AUDIO, artifact_id="audio-2", content_reference="synthetic://audio-2")
    other = InputProcessingRequest("processing-1", CASE.case_id, other_audio, LANGUAGES)
    with pytest.raises(ValueError, match="neither the request artifact"):
        validate_input_processing_result(other, PROCESSING_RESULT)


def test_case_rejects_observation_whose_source_is_not_a_case_artifact():
    orphan = FactObservation("obs-x", "Synthetic", "missing-artifact", EvidenceStatus.REPORTED)
    with pytest.raises(ValueError, match="cites unknown artifact"):
        replace_fact(CASE, "fact-location", observations=(orphan,))


def test_generated_narrative_cannot_become_source_evidence():
    produced = section("introduction")
    # A generated section is not an input artifact, so an observation citing it as
    # its source is unattributable within the case.
    cited = FactObservation(
        "obs-x", "Synthetic", produced.section_id, EvidenceStatus.REPORTED
    )
    with pytest.raises(ValueError, match="cites unknown artifact"):
        replace_fact(CASE, "fact-location", observations=(cited,))
    # Promotion to verified evidence requires an explicit verification reference.
    with pytest.raises(ValueError, match="verification_reference"):
        FactObservation("obs-y", produced.content, "transcript-1", EvidenceStatus.VERIFIED)


# --- INT-02: domain and conversation compatibility -----------------------------------


def test_conversation_refers_to_its_case_and_revision():
    for snapshot in (COLLECTED, ASKED):
        assert snapshot.state.case_id == snapshot.case_context.case_id == CASE.case_id
        assert snapshot.state.context_revision == snapshot.case_context.revision == REVISION
    assert ASKED.state.open_requests == (CLARIFICATION,)
    target_ids = set(CLARIFICATION.target_fact_ids)
    assert target_ids <= {fact.fact_id for fact in ASKED.case_context.facts}


def test_conversation_progression_accepts_extension_and_rejects_rewriting():
    validate_conversation_progression(COLLECTED, ASKED)
    with pytest.raises(ValueError, match="unchanged prefix"):
        validate_conversation_progression(ASKED, COLLECTED)


def test_snapshot_rejects_state_for_another_case_revision():
    with pytest.raises(ValueError, match="context_revision does not match"):
        conversation_snapshot(
            (STATEMENT_MESSAGE,),
            (),
            ConversationStage.COLLECTING_INPUT,
            0,
            revision=REVISION + 1,
        )


def test_snapshot_rejects_message_with_unknown_clarification_reference():
    question = replace(QUESTION_MESSAGE, clarification_request_ids=("clar-unknown",))
    with pytest.raises(ValueError, match="unknown clarification request"):
        conversation_snapshot(
            (STATEMENT_MESSAGE, question),
            (CLARIFICATION,),
            ConversationStage.CLARIFYING,
            1,
        )


def test_unavailable_information_stays_distinct_from_supplied_information():
    """The user cannot answer: the vehicle becomes explicitly unknown, not supplied."""
    answer = InputArtifact(
        "answer-1", InputKind.TEXT, "synthetic-officer", "es", "Sin información sintética."
    )
    unable = ConversationMessage("m-3", ConversationRole.USER, None, ("answer-1",), ("clar-1",))
    revised = CaseContext(
        CASE.case_id,
        CASE.report_type,
        REVISION + 1,
        CASE.artifacts + (answer,),
        tuple(
            replace(fact, status=InformationStatus.UNKNOWN)
            if fact.fact_id == "fact-vehicle"
            else fact
            for fact in CASE.facts
        ),
    )
    closed = replace(
        CLARIFICATION,
        status=ClarificationStatus.UNRESOLVED,
        response_artifact_ids=("answer-1",),
    )
    after = conversation_snapshot(
        (STATEMENT_MESSAGE, QUESTION_MESSAGE, unable),
        (closed,),
        ConversationStage.CONSOLIDATING_CONTEXT,
        1,
        revision=REVISION + 1,
        case=revised,
    )
    validate_conversation_progression(ASKED, after)

    statuses = {fact.key: fact.status for fact in after.case_context.facts}
    assert statuses["synthetic_location"] is InformationStatus.SUPPLIED
    assert statuses["synthetic_time"] is InformationStatus.UNKNOWN
    assert statuses["synthetic_vehicle"] is InformationStatus.UNKNOWN
    assert all(
        not fact.observations
        for fact in after.case_context.facts
        if fact.status is InformationStatus.UNKNOWN
    )
    assert after.state.open_requests == ()
