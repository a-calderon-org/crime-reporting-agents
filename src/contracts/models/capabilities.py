"""Declared technical capabilities of a model.

A declaration describes functionality, not quality or benchmark performance.
Anything not declared is ``UNKNOWN``, never supported.
"""

from dataclasses import dataclass

from ._validation import freeze_instances, require_instance, require_int, require_unique
from .enums import MessageRole, Modality, SupportStatus
from .parameters import require_parameter_name


@dataclass(frozen=True)
class ModalitySupport:
    """Declared support for one modality."""

    modality: Modality
    status: SupportStatus

    def __post_init__(self) -> None:
        require_instance(self.modality, Modality, "modality")
        require_instance(self.status, SupportStatus, "status")


@dataclass(frozen=True)
class RoleSupport:
    """Declared support for one message role."""

    role: MessageRole
    status: SupportStatus

    def __post_init__(self) -> None:
        require_instance(self.role, MessageRole, "role")
        require_instance(self.status, SupportStatus, "status")


@dataclass(frozen=True)
class ParameterSupport:
    """Declared support for one common parameter or provider-specific option."""

    name: str
    status: SupportStatus
    provider_specific: bool = False

    def __post_init__(self) -> None:
        require_parameter_name(self.name, self.provider_specific)
        require_instance(self.status, SupportStatus, "status")


@dataclass(frozen=True)
class ModelCapabilities:
    """What a provider declares about one model.

    Seed support is the declaration for the ``seed`` parameter; there is no
    separate field for it.

    Attributes:
        input_modalities: Declarations of accepted input modalities.
        output_modalities: Declarations of produced output modalities.
        message_roles: Declarations of accepted message roles.
        parameters: Declarations of common and provider-specific parameters.
        max_context_tokens: Context limit, or ``None`` when not known.
        max_output_tokens: Output limit, or ``None`` when not known.
        token_usage_reporting: Whether token usage is reported.
    """

    input_modalities: tuple[ModalitySupport, ...] = ()
    output_modalities: tuple[ModalitySupport, ...] = ()
    message_roles: tuple[RoleSupport, ...] = ()
    parameters: tuple[ParameterSupport, ...] = ()
    max_context_tokens: int | None = None
    max_output_tokens: int | None = None
    token_usage_reporting: SupportStatus = SupportStatus.UNKNOWN

    def __post_init__(self) -> None:
        for label, cls, key in (
            ("input_modalities", ModalitySupport, "modality"),
            ("output_modalities", ModalitySupport, "modality"),
            ("message_roles", RoleSupport, "role"),
            ("parameters", ParameterSupport, "name"),
        ):
            items = freeze_instances(getattr(self, label), cls, label)
            require_unique([getattr(item, key) for item in items], label)
            object.__setattr__(self, label, items)

        for label in ("max_context_tokens", "max_output_tokens"):
            value = getattr(self, label)
            if value is not None and require_int(value, label) <= 0:
                raise ValueError(f"{label} must be positive")
        require_instance(self.token_usage_reporting, SupportStatus, "token_usage_reporting")

    def input_modality_support(self, modality: Modality) -> SupportStatus:
        """Return the declared support for an input modality."""
        require_instance(modality, Modality, "modality")
        return next(
            (d.status for d in self.input_modalities if d.modality is modality),
            SupportStatus.UNKNOWN,
        )

    def output_modality_support(self, modality: Modality) -> SupportStatus:
        """Return the declared support for an output modality."""
        require_instance(modality, Modality, "modality")
        return next(
            (d.status for d in self.output_modalities if d.modality is modality),
            SupportStatus.UNKNOWN,
        )

    def role_support(self, role: MessageRole) -> SupportStatus:
        """Return the declared support for a message role."""
        require_instance(role, MessageRole, "role")
        return next(
            (d.status for d in self.message_roles if d.role is role), SupportStatus.UNKNOWN
        )

    def parameter_support(self, name: str, *, provider_specific: bool = False) -> SupportStatus:
        """Return the declared support for a parameter or provider option."""
        require_parameter_name(name, provider_specific)
        return next(
            (d.status for d in self.parameters if d.name == name), SupportStatus.UNKNOWN
        )
