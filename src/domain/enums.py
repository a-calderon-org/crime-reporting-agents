"""Controlled categories of the domain contracts.

All members carry stable lowercase string values suitable for future
serialization. Report types, fact keys and section identifiers are deliberately
not enumerated here: they remain extensible strings.
"""

from enum import StrEnum


class InformationStatus(StrEnum):
    """Availability of one piece of case information."""

    SUPPLIED = "supplied"
    UNKNOWN = "unknown"
    CONTRADICTORY = "contradictory"
    PENDING_CLARIFICATION = "pending_clarification"
    NOT_APPLICABLE = "not_applicable"


class EvidenceStatus(StrEnum):
    """Explicitly attributed characterization of an observation.

    It is declared by whoever supplies the observation. No constructor infers
    or establishes it.
    """

    REPORTED = "reported"
    VERIFIED = "verified"
    UNVERIFIED = "unverified"


class InputKind(StrEnum):
    """Modality of an input artifact."""

    TEXT = "text"
    AUDIO = "audio"
    FORM = "form"
    DOCUMENT = "document"


class ClarificationStatus(StrEnum):
    """Resolution state of a clarification request."""

    OPEN = "open"
    RESOLVED = "resolved"
    UNRESOLVED = "unresolved"
    CANCELLED = "cancelled"


class ConversationStage(StrEnum):
    """Stage of an interaction.

    ``COMPLETED`` refers to completion of the structured report workflow.
    Export execution is outside this stage model.
    """

    COLLECTING_INPUT = "collecting_input"
    CONSOLIDATING_CONTEXT = "consolidating_context"
    CLARIFYING = "clarifying"
    GENERATING_SECTIONS = "generating_sections"
    ASSEMBLING_REPORT = "assembling_report"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ReportStatus(StrEnum):
    """Structural completeness declared for a report document."""

    PARTIAL = "partial"
    COMPLETE = "complete"
