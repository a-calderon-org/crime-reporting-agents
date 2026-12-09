"""Input artifacts: original or derived inputs to a case."""

from dataclasses import dataclass

from ._validation import (
    freeze_identifiers,
    optional_identifier,
    reject_credentials,
    require_identifier,
    require_instance,
    require_media_type,
    require_text,
)
from .enums import InputKind
from .values import FrozenMap, StructuredValue, freeze_value


@dataclass(frozen=True)
class InputArtifact:
    """One original or derived input artifact.

    Text and form artifacts carry their content directly. Audio and document
    artifacts carry only a reference to externally represented content; no
    binary content is embedded and nothing is read, resolved or processed here.

    Attributes:
        artifact_id: Stable, externally assigned identifier.
        kind: Input modality.
        source_reference: Attributed origin of the input.
        language: Language identifier, when known. It never alters ``content``.
        content: Verbatim ``str`` for ``TEXT``; a :class:`FrozenMap` for
            ``FORM``; ``None`` for ``AUDIO`` and ``DOCUMENT``.
        content_reference: Reference to external content. Required for
            ``AUDIO`` and ``DOCUMENT``, not allowed for ``TEXT`` and ``FORM``.
        media_type: Optional ``type/subtype`` media type.
        derived_from: Identifiers of the source artifacts, when this artifact
            is derived (for example a transcript of an audio artifact).

    Raises:
        TypeError: when a field has the wrong type.
        ValueError: for blank identifiers, invalid modality/content
            combinations, credentials in references, duplicate or
            self-referencing derivation sources.
    """

    artifact_id: str
    kind: InputKind
    source_reference: str
    language: str | None = None
    content: StructuredValue = None
    content_reference: str | None = None
    media_type: str | None = None
    derived_from: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        require_identifier(self.artifact_id, "artifact_id")
        require_instance(self.kind, InputKind, "kind")
        reject_credentials(require_text(self.source_reference, "source_reference"), "source_reference")
        optional_identifier(self.language, "language")
        if self.media_type is not None:
            require_media_type(self.media_type, "media_type")
        if self.content_reference is not None:
            reject_credentials(
                require_text(self.content_reference, "content_reference"), "content_reference"
            )

        content = freeze_value(self.content, "content")
        if self.kind is InputKind.TEXT:
            require_text(content, "content")
        elif self.kind is InputKind.FORM:
            require_instance(content, FrozenMap, "content")
        elif content is not None:
            raise ValueError(f"{self.kind.value} artifacts must not embed content; use content_reference")

        if self.kind in (InputKind.TEXT, InputKind.FORM):
            if self.content_reference is not None:
                raise ValueError(f"{self.kind.value} artifacts carry direct content, not content_reference")
        elif self.content_reference is None:
            raise ValueError(f"{self.kind.value} artifacts require a content_reference")

        derived_from = freeze_identifiers(self.derived_from, "derived_from")
        if self.artifact_id in derived_from:
            raise ValueError("an artifact must not be derived from itself")

        object.__setattr__(self, "content", content)
        object.__setattr__(self, "derived_from", derived_from)
