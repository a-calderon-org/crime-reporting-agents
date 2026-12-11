"""References to generated artifacts, independent of any storage layout."""

import re
from dataclasses import dataclass

from ..errors import reject_sensitive_content
from ._validation import optional_identifier, require_identifier, require_instance
from .enums import ArtifactFormat

# Absolute or home paths, backslashes, URLs, query strings, fragments and "..".
_NOT_LOGICAL = re.compile(r"^[/~]|\\|://|[?#]|(?:^|/)\.\.(?:/|$)")
_DIGEST = re.compile(r"[a-z0-9-]+:[0-9a-f]{32,128}")


@dataclass(frozen=True)
class ArtifactReference:
    """A logical reference to one generated artifact.

    A valid reference does not show that the artifact exists. Nothing is
    created, resolved, read or hashed.

    Attributes:
        artifact_id: Identifier, unique within the run.
        run_id: Run that generated it.
        format: ``PDF``, ``DOCX`` or ``JSON``.
        reference: Logical name. Absolute paths, URLs, query strings and parent
            references are rejected.
        report_id: Associated report, if any.
        section_id: Associated section, if any.
        digest: Integrity value as ``algorithm:hex``, only when supplied.
    """

    artifact_id: str
    run_id: str
    format: ArtifactFormat
    reference: str
    report_id: str | None = None
    section_id: str | None = None
    digest: str | None = None

    def __post_init__(self) -> None:
        require_identifier(self.artifact_id, "artifact_id")
        require_identifier(self.run_id, "run_id")
        require_instance(self.format, ArtifactFormat, "format")
        require_identifier(self.reference, "reference")
        if _NOT_LOGICAL.search(self.reference):
            raise ValueError("reference must be a logical, storage-independent name")
        optional_identifier(self.report_id, "report_id")
        optional_identifier(self.section_id, "section_id")
        if optional_identifier(self.digest, "digest") is not None:
            if not _DIGEST.fullmatch(self.digest):
                raise ValueError("digest must be written as algorithm:hex")
        reject_sensitive_content(self, "ArtifactReference")
