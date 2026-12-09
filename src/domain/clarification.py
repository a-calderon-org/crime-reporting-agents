"""Clarification requests: representation of a request for additional information."""

from dataclasses import dataclass

from ._validation import (
    freeze_identifiers,
    optional_text,
    require_identifier,
    require_instance,
    require_text,
)
from .enums import ClarificationStatus


@dataclass(frozen=True)
class ClarificationRequest:
    """A request for additional information about specific case facts.

    This is a representation only: nothing here generates questions, runs a
    clarification loop or changes status. Source observations of the targeted
    facts are never touched by a clarification.

    Attributes:
        request_id: Stable, externally assigned identifier.
        case_id: Case the request belongs to.
        target_fact_ids: At least one targeted fact, without duplicates.
        question: The requested information, preserved verbatim, not blank.
        status: ``OPEN``, ``RESOLVED``, ``UNRESOLVED`` or ``CANCELLED``.
            ``UNRESOLVED`` (clarification ended without an answer) is distinct
            from ``CANCELLED``.
        response_artifact_ids: Artifacts that supplied answers. Required for
            ``RESOLVED``.
        resolution_note: Optional attributed resolution information. Not
            allowed while the request is ``OPEN``.
    """

    request_id: str
    case_id: str
    target_fact_ids: tuple[str, ...]
    question: str
    status: ClarificationStatus
    response_artifact_ids: tuple[str, ...] = ()
    resolution_note: str | None = None

    def __post_init__(self) -> None:
        require_identifier(self.request_id, "request_id")
        require_identifier(self.case_id, "case_id")
        require_text(self.question, "question")
        require_instance(self.status, ClarificationStatus, "status")
        optional_text(self.resolution_note, "resolution_note")

        targets = freeze_identifiers(self.target_fact_ids, "target_fact_ids", allow_empty=False)
        responses = freeze_identifiers(self.response_artifact_ids, "response_artifact_ids")

        if self.status is ClarificationStatus.RESOLVED and not responses:
            raise ValueError("RESOLVED requests require at least one response artifact")
        if self.status is ClarificationStatus.OPEN and self.resolution_note is not None:
            raise ValueError("OPEN requests must not carry a resolution_note")

        object.__setattr__(self, "target_fact_ids", targets)
        object.__setattr__(self, "response_artifact_ids", responses)

    @property
    def is_open(self) -> bool:
        """Whether the request is still awaiting a response."""
        return self.status is ClarificationStatus.OPEN
