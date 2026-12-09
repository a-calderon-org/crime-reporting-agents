"""Contract tests for inference messages (synthetic data only)."""

from dataclasses import FrozenInstanceError

import pytest

from src.contracts.models import MessageRole, ModelMessage


def test_roles_have_stable_lowercase_values():
    assert [role.value for role in MessageRole] == ["system", "user", "assistant"]


@pytest.mark.parametrize("role", list(MessageRole))
@pytest.mark.parametrize("content", ["Synthetic text.", "  padded \n\n**Narrativa** ", ""])
def test_content_is_preserved_exactly(role, content):
    message = ModelMessage(role, content)
    assert message.role is role
    assert message.content == content


@pytest.mark.parametrize("role", ["user", None, 1])
def test_roles_are_never_coerced(role):
    with pytest.raises(TypeError):
        ModelMessage(role, "text")


@pytest.mark.parametrize("content", [None, 5, b"text", ["text"]])
def test_content_must_be_a_string(content):
    with pytest.raises(TypeError):
        ModelMessage(MessageRole.USER, content)


def test_a_message_is_immutable():
    message = ModelMessage(MessageRole.USER, "text")
    with pytest.raises(FrozenInstanceError):
        message.content = "changed"
