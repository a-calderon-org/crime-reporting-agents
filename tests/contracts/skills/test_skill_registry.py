"""Registry protocol tests with a test-only registry: no files or parsing."""

import pytest

from src.contracts.skills import (
    SkillDefinition,
    SkillLookupError,
    SkillReference,
    SkillRegistry,
)


class MemoryRegistry:
    """Holds synthetic definitions. It does not inherit from the protocol."""

    def __init__(self, *definitions: SkillDefinition) -> None:
        self._definitions = {item.reference: item for item in definitions}

    def resolve(self, reference: SkillReference) -> SkillDefinition:
        try:
            return self._definitions[reference]
        except KeyError:
            raise SkillLookupError(reference) from None


def definition(version):
    return SkillDefinition(
        SkillReference("example_skill", version),
        "Example",
        "Synthetic.",
        ("Declared.",),
        (),
        f"Instructions {version}.",
    )


REGISTRY: SkillRegistry = MemoryRegistry(definition("1.0.0"), definition("2.0.0"))


@pytest.mark.parametrize("version", ["1.0.0", "2.0.0"])
def test_the_exact_version_is_resolved(version):
    reference = SkillReference("example_skill", version)
    assert REGISTRY.resolve(reference).reference == reference


@pytest.mark.parametrize(
    "reference",
    [
        SkillReference("example_skill", "3.0.0"),
        SkillReference("example_skill", "1.0"),
        SkillReference("example_skill", "latest"),
        SkillReference("other_skill", "1.0.0"),
    ],
)
def test_nothing_is_substituted(reference):
    with pytest.raises(SkillLookupError) as error:
        REGISTRY.resolve(reference)
    assert error.value.reference == reference
    assert reference.version in str(error.value)


def test_the_lookup_error_is_structured():
    with pytest.raises(TypeError):
        SkillLookupError("example_skill")
