"""The skill lookup boundary."""

from typing import Protocol

from ._validation import require_instance
from .definition import SkillDefinition
from .identity import SkillReference


class SkillLookupError(Exception):
    """No definition exists for exactly the requested identity and version."""

    def __init__(self, reference: SkillReference) -> None:
        require_instance(reference, SkillReference, "reference")
        super().__init__(
            f"no skill definition for {reference.skill_id!r} version {reference.version!r}"
        )
        self.reference = reference


class SkillRegistry(Protocol):
    """Structural interface that resolves exact skill versions."""

    def resolve(self, reference: SkillReference) -> SkillDefinition:
        """Return the definition whose reference equals ``reference``.

        Implementations never substitute another version or skill.

        Raises:
            SkillLookupError: when that exact version is not available.
        """
        ...
