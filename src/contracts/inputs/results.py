"""Input processing results."""

from dataclasses import dataclass

from ...domain import InputArtifact
from ._validation import freeze_instances, require_identifier, require_instance, require_unique
from .enums import InputProcessingOutcome
from .failures import InputProcessingFailure
from .observations import CandidateObservation


@dataclass(frozen=True)
class InputProcessingResult:
    """What processing one original artifact produced.

    The original artifact is not part of the result and is never replaced:
    transcripts, extracted text, translations and normalized forms are new
    artifacts with their own identifiers and ``derived_from`` sources. Lineage
    back to the request is checked by ``validate_input_processing_result``.

    Outcome rules:

    - ``SUCCESS``: no failure; zero or more derivatives and candidates.
    - ``PARTIAL``: at least one derivative or candidate, and a failure
      explaining what is incomplete.
    - ``FAILED``: a failure and no derivative or candidate.

    Attributes:
        request_id: Identifier of the processing request.
        outcome: Structural outcome.
        derived_artifacts: Derived artifacts with unique identifiers.
        candidate_observations: Proposed observations with unique observation
            identifiers. Keys may repeat.
        failure: Failure, or ``None``.
    """

    request_id: str
    outcome: InputProcessingOutcome
    derived_artifacts: tuple[InputArtifact, ...]
    candidate_observations: tuple[CandidateObservation, ...]
    failure: InputProcessingFailure | None

    def __post_init__(self) -> None:
        require_identifier(self.request_id, "request_id")
        require_instance(self.outcome, InputProcessingOutcome, "outcome")
        derived = freeze_instances(self.derived_artifacts, InputArtifact, "derived_artifacts")
        candidates = freeze_instances(
            self.candidate_observations, CandidateObservation, "candidate_observations"
        )
        if self.failure is not None:
            require_instance(self.failure, InputProcessingFailure, "failure")

        require_unique([a.artifact_id for a in derived], "derived artifact identifiers")
        for artifact in derived:
            if not artifact.derived_from:
                raise ValueError(
                    f"derived artifact {artifact.artifact_id!r} names no derivation source"
                )
        require_unique(
            [c.observation.observation_id for c in candidates], "candidate observation identifiers"
        )

        if self.outcome is InputProcessingOutcome.SUCCESS:
            if self.failure is not None:
                raise ValueError("success results must not carry a failure")
        else:
            if self.failure is None:
                raise ValueError(f"{self.outcome.value} results require a failure")
            usable = bool(derived or candidates)
            if self.outcome is InputProcessingOutcome.PARTIAL and not usable:
                raise ValueError("partial results require a derived artifact or a candidate")
            if self.outcome is InputProcessingOutcome.FAILED and usable:
                raise ValueError("failed results must not carry derived artifacts or candidates")

        object.__setattr__(self, "derived_artifacts", derived)
        object.__setattr__(self, "candidate_observations", candidates)
