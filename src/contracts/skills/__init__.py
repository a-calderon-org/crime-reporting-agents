"""Skill contracts: declarative, versioned, non-executable skills.

Depends only on the Python standard library. It does not depend on the agent
contracts, and it reads no file and parses no Markdown.
"""

from .definition import SkillDefinition
from .enums import SkillInputKind
from .identity import SkillReference
from .inputs import SkillInputRequirement
from .registry import SkillLookupError, SkillRegistry

__all__ = [
    "SkillDefinition",
    "SkillInputKind",
    "SkillInputRequirement",
    "SkillLookupError",
    "SkillReference",
    "SkillRegistry",
]
