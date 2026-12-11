"""Evidence that report sections were produced, without their narrative."""

from dataclasses import dataclass

from ..errors import reject_sensitive_content
from ._validation import freeze_identifiers, optional_identifier, require_identifier


@dataclass(frozen=True)
class SectionEvidence:
    """One produced report section and the generation it came from.

    It states that a section of a type was produced, not what it says or whether
    it is correct. Nothing is read from a report to establish it.

    Attributes:
        run_id: Run identifier.
        section_id: Section identifier, unique within the run.
        section_type: Open section type, as in ``required_section_types``.
        inference_request_ids: Successful report-generation inferences the
            section came from, at least one.
        agent_request_id: Agent execution that produced it; ``None`` for a
            generation without agents.
    """

    run_id: str
    section_id: str
    section_type: str
    inference_request_ids: tuple[str, ...]
    agent_request_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("run_id", "section_id", "section_type"):
            require_identifier(getattr(self, name), name)
        inferences = freeze_identifiers(self.inference_request_ids, "inference_request_ids")
        if not inferences:
            raise ValueError("a section names the inference it came from")
        object.__setattr__(self, "inference_request_ids", inferences)
        optional_identifier(self.agent_request_id, "agent_request_id")
        reject_sensitive_content(self, "SectionEvidence")
