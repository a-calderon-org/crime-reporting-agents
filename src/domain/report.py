"""Structured report representation, independent of any output format."""

from dataclasses import dataclass

from ._validation import (
    freeze_identifiers,
    freeze_instances,
    require_identifier,
    require_instance,
    require_revision,
    require_text,
    require_unique,
)
from .enums import ReportStatus


@dataclass(frozen=True)
class ReportSection:
    """Generated narrative for one section, kept apart from its source facts.

    The entity names no agent, model or provider, so monolithic and multi-agent
    generation share it. Execution attribution belongs to later trace contracts.
    Generated narrative never becomes a source observation by being stored here.

    Attributes:
        section_id: Stable, externally assigned identifier.
        section_type: Extensible, configurable section type (an open string).
        content: Narrative preserved verbatim. May be empty for an unwritten
            section; whitespace-only counts as empty for completeness.
        source_fact_ids: Case facts the narrative draws on, without duplicates.
    """

    section_id: str
    section_type: str
    content: str
    source_fact_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        require_identifier(self.section_id, "section_id")
        require_identifier(self.section_type, "section_type")
        require_text(self.content, "content", allow_blank=True)
        object.__setattr__(
            self, "source_fact_ids", freeze_identifiers(self.source_fact_ids, "source_fact_ids")
        )

    @property
    def has_content(self) -> bool:
        """Whether the narrative contains anything besides whitespace."""
        return bool(self.content.strip())


@dataclass(frozen=True)
class ReportDocument:
    """Ordered, structured report, independent of JSON, PDF and DOCX.

    Completeness is explicit and structural only: ``COMPLETE`` requires a
    non-empty ``required_section_types`` and, for every required type, at least
    one section of that type, all with non-empty narrative. It says nothing
    about factual, linguistic or legal correctness. ``PARTIAL`` permits missing
    or empty required sections. No section type is mandatory for every report.

    Attributes:
        report_id: Stable, externally assigned identifier.
        case_id: Associated case.
        context_revision: Revision of the case snapshot used for generation.
        report_type: Extensible report type (an open string).
        language: Output language identifier.
        sections: Sections in report order, with unique identifiers.
        required_section_types: Explicit completeness requirements.
        status: Declared completeness, validated against the sections.
    """

    report_id: str
    case_id: str
    context_revision: int
    report_type: str
    language: str
    sections: tuple[ReportSection, ...]
    required_section_types: tuple[str, ...]
    status: ReportStatus

    def __post_init__(self) -> None:
        require_identifier(self.report_id, "report_id")
        require_identifier(self.case_id, "case_id")
        require_revision(self.context_revision, "context_revision")
        require_identifier(self.report_type, "report_type")
        require_identifier(self.language, "language")
        require_instance(self.status, ReportStatus, "status")
        sections = freeze_instances(self.sections, ReportSection, "sections")
        required = freeze_identifiers(self.required_section_types, "required_section_types")
        require_unique([s.section_id for s in sections], "section identifiers")

        if self.status is ReportStatus.COMPLETE:
            if not required:
                raise ValueError("COMPLETE reports require explicit required_section_types")
            for section_type in required:
                matching = [s for s in sections if s.section_type == section_type]
                if not matching:
                    raise ValueError(f"COMPLETE report lacks the required section type {section_type!r}")
                if not all(s.has_content for s in matching):
                    raise ValueError(
                        f"COMPLETE report has empty narrative in required section type {section_type!r}"
                    )

        object.__setattr__(self, "sections", sections)
        object.__setattr__(self, "required_section_types", required)
