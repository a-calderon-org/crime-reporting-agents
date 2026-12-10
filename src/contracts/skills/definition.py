"""Declarative skill definitions."""

from dataclasses import dataclass

from ._validation import freeze_sequence, require_instance, require_text
from .identity import SkillReference
from .inputs import SkillInputRequirement


@dataclass(frozen=True)
class SkillDefinition:
    """One declarative, reusable skill version.

    Instructions are data, preserved exactly. The contract has no executable
    behavior, model, provider, tool or credential field. Structural validation
    does not analyze instruction text and does not show that it is safe.

    Attributes:
        reference: Identity and version.
        name: Human-readable name.
        description: What the skill is for.
        responsibilities: Declared responsibilities, at least one.
        inputs: Declared inputs with unique names; may be empty.
        instructions: Instruction body.
    """

    reference: SkillReference
    name: str
    description: str
    responsibilities: tuple[str, ...]
    inputs: tuple[SkillInputRequirement, ...]
    instructions: str

    def __post_init__(self) -> None:
        require_instance(self.reference, SkillReference, "reference")
        require_text(self.name, "name")
        require_text(self.description, "description")

        responsibilities = freeze_sequence(self.responsibilities, "responsibilities")
        if not responsibilities:
            raise ValueError("responsibilities must declare at least one responsibility")
        for item in responsibilities:
            require_text(item, "responsibilities item")
        object.__setattr__(self, "responsibilities", responsibilities)

        inputs = freeze_sequence(self.inputs, "inputs")
        names: set[str] = set()
        for item in inputs:
            require_instance(item, SkillInputRequirement, "inputs item")
            if item.name in names:
                raise ValueError(f"inputs contains the duplicate name {item.name!r}")
            names.add(item.name)
        object.__setattr__(self, "inputs", inputs)

        require_text(self.instructions, "instructions")
