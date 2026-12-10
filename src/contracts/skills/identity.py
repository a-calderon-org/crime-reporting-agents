"""Skill identity."""

from dataclasses import dataclass

from ._validation import require_identifier


@dataclass(frozen=True)
class SkillReference:
    """Identity of one specific declared skill version.

    The version is an opaque, externally supplied string. Nothing resolves a
    "latest" version, reads a file or hashes content.
    """

    skill_id: str
    version: str

    def __post_init__(self) -> None:
        require_identifier(self.skill_id, "skill_id")
        require_identifier(self.version, "version")
