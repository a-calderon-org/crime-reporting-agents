"""Synthetic builders shared by the input contract tests. No real data."""

from src.contracts.inputs import (
    CandidateObservation,
    InputProcessingFailure,
    InputProcessingFailureCategory,
    InputProcessingOutcome,
    InputProcessingRequest,
    InputProcessingResult,
    LanguagePolicy,
)
from src.domain import EvidenceStatus, FactObservation, InputArtifact, InputKind

POLICY = LanguagePolicy(("es", "en"), "es", "en")
FAILURE = InputProcessingFailure(
    InputProcessingFailureCategory.PROCESSING_FAILURE, "Synthetic: processing was incomplete."
)
AUDIO = InputArtifact(
    "audio-001",
    InputKind.AUDIO,
    "synthetic-officer",
    "es",
    content_reference="synthetic://audio-001",
    media_type="audio/wav",
)


def derived(artifact_id="transcript-001", *sources, language="es"):
    return InputArtifact(
        artifact_id,
        InputKind.TEXT,
        "synthetic-processor",
        language,
        "Texto sintético.",
        derived_from=sources or ("audio-001",),
    )


def candidate(
    observation_id="obs-1",
    key="synthetic_location",
    value="Synthetic street",
    source="transcript-001",
    status=EvidenceStatus.REPORTED,
    **changes,
):
    return CandidateObservation(
        key, FactObservation(observation_id, value, source, status, **changes)
    )


def processing_request(**changes):
    values = {
        "request_id": "processing-1",
        "case_id": "case-1",
        "artifact": AUDIO,
        "language_policy": POLICY,
    }
    return InputProcessingRequest(**(values | changes))


def processing_result(**changes):
    values = {
        "request_id": "processing-1",
        "outcome": InputProcessingOutcome.SUCCESS,
        "derived_artifacts": (derived(),),
        "candidate_observations": (candidate(),),
        "failure": None,
    }
    return InputProcessingResult(**(values | changes))
