"""Provider-independent model identity."""

from dataclasses import dataclass

from ._validation import optional_identifier, require_identifier


@dataclass(frozen=True)
class ModelReference:
    """Identity of a model, as requested or as observed.

    Nothing is resolved, looked up or inferred from the identifiers.

    Attributes:
        provider_id: Extensible provider identifier.
        model_id: Extensible model identifier within the provider.
        revision: Exact revision, or ``None`` when it is not known. A requested
            revision is not evidence of the effective revision.
    """

    provider_id: str
    model_id: str
    revision: str | None = None

    def __post_init__(self) -> None:
        require_identifier(self.provider_id, "provider_id")
        require_identifier(self.model_id, "model_id")
        optional_identifier(self.revision, "revision")
