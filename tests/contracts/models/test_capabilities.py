"""Contract tests for declared model capabilities (synthetic data only)."""

from dataclasses import fields

import pytest

from src.contracts.models import (
    MessageRole,
    Modality,
    ModalitySupport,
    ModelCapabilities,
    ParameterSupport,
    RoleSupport,
    SupportStatus,
)


def test_support_statuses_have_stable_values():
    assert [status.value for status in SupportStatus] == ["supported", "unsupported", "unknown"]


def test_missing_declarations_read_as_unknown():
    capabilities = ModelCapabilities()
    assert capabilities.input_modality_support(Modality.TEXT) is SupportStatus.UNKNOWN
    assert capabilities.output_modality_support(Modality.TEXT) is SupportStatus.UNKNOWN
    assert capabilities.role_support(MessageRole.SYSTEM) is SupportStatus.UNKNOWN
    assert capabilities.parameter_support("seed") is SupportStatus.UNKNOWN
    assert capabilities.token_usage_reporting is SupportStatus.UNKNOWN
    assert capabilities.max_context_tokens is None
    assert capabilities.max_output_tokens is None


def test_supported_and_unsupported_stay_distinct():
    capabilities = ModelCapabilities(
        input_modalities=[
            ModalitySupport(Modality.TEXT, SupportStatus.SUPPORTED),
            ModalitySupport(Modality.AUDIO, SupportStatus.SUPPORTED),
        ],
        output_modalities=[ModalitySupport(Modality.IMAGE, SupportStatus.UNSUPPORTED)],
        message_roles=[RoleSupport(MessageRole.SYSTEM, SupportStatus.UNSUPPORTED)],
        parameters=[
            ParameterSupport("seed", SupportStatus.UNSUPPORTED),
            ParameterSupport("beam", SupportStatus.SUPPORTED, provider_specific=True),
        ],
        max_context_tokens=4096,
        max_output_tokens=1024,
        token_usage_reporting=SupportStatus.SUPPORTED,
    )
    assert capabilities.input_modality_support(Modality.AUDIO) is SupportStatus.SUPPORTED
    assert capabilities.output_modality_support(Modality.IMAGE) is SupportStatus.UNSUPPORTED
    assert capabilities.role_support(MessageRole.SYSTEM) is SupportStatus.UNSUPPORTED
    assert capabilities.role_support(MessageRole.USER) is SupportStatus.UNKNOWN
    assert capabilities.parameter_support("seed") is SupportStatus.UNSUPPORTED
    assert (
        capabilities.parameter_support("beam", provider_specific=True) is SupportStatus.SUPPORTED
    )


def test_seed_support_has_a_single_source():
    assert not any("seed" in item.name for item in fields(ModelCapabilities))


@pytest.mark.parametrize("name", ["max_context_tokens", "max_output_tokens"])
@pytest.mark.parametrize(("value", "error"), [(0, ValueError), (-1, ValueError), (True, TypeError), (1.5, TypeError)])
def test_token_limits_are_positive_integers(name, value, error):
    with pytest.raises(error):
        ModelCapabilities(**{name: value})


def test_contradictory_declarations_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        ModelCapabilities(
            parameters=[
                ParameterSupport("seed", SupportStatus.SUPPORTED),
                ParameterSupport("seed", SupportStatus.UNSUPPORTED),
            ]
        )


def test_declarations_are_typed_and_copied():
    declarations = [ParameterSupport("seed", SupportStatus.SUPPORTED)]
    capabilities = ModelCapabilities(parameters=declarations)
    declarations.clear()
    assert len(capabilities.parameters) == 1
    with pytest.raises(TypeError):
        ModelCapabilities(parameters=["seed"])
    with pytest.raises(TypeError):
        ParameterSupport("seed", "supported")
    with pytest.raises(TypeError):
        capabilities.role_support("user")
    with pytest.raises(ValueError):
        ParameterSupport("temperature", SupportStatus.SUPPORTED, provider_specific=True)
