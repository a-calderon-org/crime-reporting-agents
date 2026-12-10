"""Agent descriptors."""

from dataclasses import dataclass

from ._validation import freeze_sequence, require_identifier, require_text


@dataclass(frozen=True)
class AgentDescriptor:
    """Identity and responsibilities of one declared agent version.

    The descriptor names no model, provider, parameter or skill; those are
    assigned per request.

    Attributes:
        agent_id: Extensible agent identifier.
        name: Human-readable name.
        version: Externally supplied version.
        responsibilities: Declared responsibilities, at least one.
        section_type: Extensible type of the section the agent produces.
    """

    agent_id: str
    name: str
    version: str
    responsibilities: tuple[str, ...]
    section_type: str

    def __post_init__(self) -> None:
        require_identifier(self.agent_id, "agent_id")
        require_text(self.name, "name")
        require_identifier(self.version, "version")
        responsibilities = freeze_sequence(self.responsibilities, "responsibilities")
        if not responsibilities:
            raise ValueError("responsibilities must declare at least one responsibility")
        for item in responsibilities:
            require_text(item, "responsibilities item")
        object.__setattr__(self, "responsibilities", responsibilities)
        require_identifier(self.section_type, "section_type")
