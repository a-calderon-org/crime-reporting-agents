"""Input processing requests."""

from dataclasses import dataclass

from ...domain import InputArtifact
from ._validation import require_identifier, require_instance
from .languages import LanguagePolicy


@dataclass(frozen=True)
class InputProcessingRequest:
    """A request to process one original input artifact.

    It is data only: no external content is read, resolved or decoded. A
    declared artifact language must be accepted by the language policy; an
    unknown language stays unknown.

    Attributes:
        request_id: Externally assigned identifier.
        case_id: Case the input belongs to.
        artifact: One original artifact (no ``derived_from``).
        language_policy: Language configuration of the interaction.
    """

    request_id: str
    case_id: str
    artifact: InputArtifact
    language_policy: LanguagePolicy

    def __post_init__(self) -> None:
        require_identifier(self.request_id, "request_id")
        require_identifier(self.case_id, "case_id")
        require_instance(self.artifact, InputArtifact, "artifact")
        require_instance(self.language_policy, LanguagePolicy, "language_policy")
        if self.artifact.derived_from:
            raise ValueError("artifact must be an original artifact, not a derived one")
        if not self.language_policy.accepts_input_language(self.artifact.language):
            raise ValueError(
                f"artifact language {self.artifact.language!r} is not an accepted input language"
            )
