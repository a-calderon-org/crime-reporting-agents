"""Software and execution-environment provenance."""

import re
from dataclasses import dataclass

from ..errors import reject_sensitive_content
from ._validation import freeze_identifiers, optional_identifier

_COMMIT = re.compile(r"[0-9a-f]{7,64}")
# Environment assignments, local paths, IP and MAC addresses.
_PRIVATE_REFERENCE = re.compile(
    r"=|\\|^[/~]|(?:\d{1,3}\.){3}\d{1,3}|(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}"
)


@dataclass(frozen=True)
class SoftwareProvenance:
    """Which software ran, as declared by the caller.

    Nothing is read from the machine or discovered. ``None`` means unavailable.
    A software version or commit does not guarantee an identical environment:
    dependencies, hardware, drivers and remote services can differ.

    Attributes:
        software_version: Declared software version.
        git_commit: Lowercase hexadecimal commit reference. At least one of
            ``software_version`` and ``git_commit`` is required.
        runtime_name: Runtime identity, for example a language implementation.
        runtime_version: Runtime version; requires ``runtime_name``.
        environment_references: Non-sensitive logical references to the
            environment, such as a lock file or image identifier. Environment
            variable assignments, local paths and network or hardware addresses
            are rejected.
    """

    software_version: str | None
    git_commit: str | None
    runtime_name: str | None = None
    runtime_version: str | None = None
    environment_references: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("software_version", "git_commit", "runtime_name", "runtime_version"):
            optional_identifier(getattr(self, name), name)
        if self.software_version is None and self.git_commit is None:
            raise ValueError("a software version or a git commit is required")
        if self.git_commit is not None and not _COMMIT.fullmatch(self.git_commit):
            raise ValueError("git_commit must be a lowercase hexadecimal commit reference")
        if self.runtime_version is not None and self.runtime_name is None:
            raise ValueError("runtime_version requires runtime_name")
        references = freeze_identifiers(self.environment_references, "environment_references")
        if any(_PRIVATE_REFERENCE.search(item) for item in references):
            raise ValueError("environment_references must be non-sensitive logical references")
        object.__setattr__(self, "environment_references", references)
        reject_sensitive_content(self, "SoftwareProvenance")
