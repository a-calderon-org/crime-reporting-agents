"""The context explicitly assigned to an agent."""

from dataclasses import dataclass

from ...domain import CaseFact, ReportSection
from ._validation import freeze_instances, require_identifier, require_unique


@dataclass(frozen=True)
class AgentContext:
    """An immutable projection of case information for one agent execution.

    It carries only what was assigned: no complete case context, input artifact,
    audio or document, and nothing is retrieved or selected here. Facts keep
    their observations, status and provenance.

    Previous sections are generated narrative, not verified evidence. Their text
    can reveal information outside the assigned facts, which context
    distribution experiments have to account for.

    Attributes:
        case_id: Associated case.
        context_revision: Revision of the case snapshot projected from.
        report_type: Extensible report type.
        facts: Assigned facts with unique identifiers and keys; may be empty.
        previous_sections: Earlier sections in report order; may be empty.
    """

    case_id: str
    context_revision: int
    report_type: str
    facts: tuple[CaseFact, ...]
    previous_sections: tuple[ReportSection, ...]

    def __post_init__(self) -> None:
        require_identifier(self.case_id, "case_id")
        if type(self.context_revision) is not int:
            raise TypeError(
                f"context_revision must be an int, got {type(self.context_revision).__name__}"
            )
        if self.context_revision < 0:
            raise ValueError("context_revision must not be negative")
        require_identifier(self.report_type, "report_type")

        facts = freeze_instances(self.facts, CaseFact, "facts")
        require_unique([fact.fact_id for fact in facts], "fact identifiers")
        require_unique([fact.key for fact in facts], "fact keys")
        object.__setattr__(self, "facts", facts)

        sections = freeze_instances(self.previous_sections, ReportSection, "previous_sections")
        require_unique([section.section_id for section in sections], "section identifiers")
        object.__setattr__(self, "previous_sections", sections)
