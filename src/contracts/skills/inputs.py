"""Declared skill inputs."""

from dataclasses import dataclass

from ._validation import require_identifier, require_instance, require_text
from .enums import SkillInputKind


@dataclass(frozen=True)
class SkillInputRequirement:
    """One input a skill declares.

    This is a declaration only: no value is resolved and availability is not
    inferred. A required skill input is not a mandatory report field, and
    missing or contradictory information is never to be invented to satisfy it.

    Attributes:
        name: Identifier whose meaning depends on ``kind``
            (see :class:`SkillInputKind`).
        kind: What ``name`` refers to.
        description: Explanation of the input.
        required: Whether the skill declares the input as required.
    """

    name: str
    kind: SkillInputKind
    description: str
    required: bool

    def __post_init__(self) -> None:
        require_identifier(self.name, "name")
        require_instance(self.kind, SkillInputKind, "kind")
        require_text(self.description, "description")
        require_instance(self.required, bool, "required")
