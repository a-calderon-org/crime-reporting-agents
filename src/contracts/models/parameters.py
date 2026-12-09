"""Requested inference parameters and their application outcomes.

``None`` always means "not specified" (in a request) or "not known" (as an
effective value). It never means disabled, zero or neutral.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from ...domain import FrozenMap, StructuredValue, freeze_value
from ._validation import (
    reject_credential_options,
    require_description,
    require_identifier,
    require_instance,
    require_int,
    require_number,
    values_match,
)
from .enums import ParameterStatus


def _temperature(value: Any, name: str) -> StructuredValue:
    if require_number(value, name) < 0:
        raise ValueError(f"{name} must not be negative")
    return value


def _top_p(value: Any, name: str) -> StructuredValue:
    if not 0 < require_number(value, name) <= 1:
        raise ValueError(f"{name} must be greater than 0 and at most 1")
    return value


def _top_k(value: Any, name: str) -> StructuredValue:
    if require_int(value, name) < 0:
        raise ValueError(f"{name} must not be negative")
    return value


def _repetition_penalty(value: Any, name: str) -> StructuredValue:
    if require_number(value, name) <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _max_output_tokens(value: Any, name: str) -> StructuredValue:
    if require_int(value, name) <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _do_sample(value: Any, name: str) -> StructuredValue:
    return require_instance(value, bool, name)


def _stop_sequences(value: Any, name: str) -> StructuredValue:
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple, got {type(value).__name__}")
    for item in value:
        if type(item) is not str:
            raise TypeError(f"{name} items must be str, got {type(item).__name__}")
        if not item:
            raise ValueError(f"{name} items must not be empty")
    return tuple(value)


_VALIDATORS: dict[str, Callable[[Any, str], StructuredValue]] = {
    "temperature": _temperature,
    "top_p": _top_p,
    "top_k": _top_k,
    "repetition_penalty": _repetition_penalty,
    "frequency_penalty": require_number,
    "presence_penalty": require_number,
    "max_output_tokens": _max_output_tokens,
    "seed": require_int,
    "do_sample": _do_sample,
    "stop_sequences": _stop_sequences,
}

COMMON_PARAMETER_NAMES: tuple[str, ...] = tuple(_VALIDATORS)


def require_parameter_name(name: Any, provider_specific: Any) -> str:
    """Check a parameter name against the namespace it is declared in.

    Common names and provider-specific names are disjoint, so a provider option
    cannot redefine a common parameter. The comparison ignores case and treats
    ``-`` as ``_``. Provider-native synonyms are not detected.
    """
    require_identifier(name, "parameter name")
    require_instance(provider_specific, bool, "provider_specific")
    if provider_specific:
        if name.lower().replace("-", "_") in _VALIDATORS:
            raise ValueError(f"provider option {name!r} redefines a common parameter")
    elif name not in _VALIDATORS:
        raise ValueError(f"{name!r} is not a common parameter; set provider_specific=True")
    return name


@dataclass(frozen=True)
class InferenceParameters:
    """Explicitly stated inference conditions.

    Ranges are only the universally structural ones; a provider may accept less.
    Nothing is defaulted, substituted or derived from another parameter: for
    example ``temperature=0`` does not set ``do_sample``.

    The same type describes requested conditions and known effective conditions.

    Attributes:
        provider_options: Provider-specific extensions. Names must not be common
            parameter names, values must not be ``None`` (omit the option), and
            visibly credential-bearing entries are rejected.
    """

    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    max_output_tokens: int | None = None
    seed: int | None = None
    do_sample: bool | None = None
    stop_sequences: tuple[str, ...] | None = None
    provider_options: FrozenMap = field(default_factory=FrozenMap)

    def __post_init__(self) -> None:
        for name, validate in _VALIDATORS.items():
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, validate(value, name))

        require_instance(self.provider_options, Mapping, "provider_options")
        options = freeze_value(self.provider_options, "provider_options")
        for name, value in options.items():
            require_parameter_name(name, True)
            if value is None:
                raise ValueError(f"provider option {name!r} must not be None; omit it instead")
        reject_credential_options(options, "provider_options")
        object.__setattr__(self, "provider_options", options)

    def value_of(self, name: str, *, provider_specific: bool = False) -> StructuredValue:
        """Return the stated value of a parameter, or ``None`` when not stated."""
        require_parameter_name(name, provider_specific)
        return self.provider_options.get(name) if provider_specific else getattr(self, name)

    def stated(self) -> tuple[tuple[str, bool], ...]:
        """Return ``(name, provider_specific)`` for every stated parameter."""
        common = tuple(
            (name, False) for name in COMMON_PARAMETER_NAMES if getattr(self, name) is not None
        )
        return common + tuple((name, True) for name in self.provider_options)


@dataclass(frozen=True)
class ParameterOutcome:
    """What happened to one parameter during an inference.

    Rules by status (``requested`` and ``effective`` are the two values):

    ================  ===================  ==================================
    status            requested            effective
    ================  ===================  ==================================
    APPLIED           optional             required; equals requested if both
    ADJUSTED          required             required; differs from requested
    UNSUPPORTED       required             absent
    UNCONFIRMED       optional             absent
    NOT_APPLICABLE    optional             absent
    ================  ===================  ==================================

    ``APPLIED`` without a requested value records a known provider default.

    Attributes:
        name: Parameter identifier.
        status: Application status.
        requested_value: Value asked for, or ``None`` when none was.
        effective_value: Value known to have been used, or ``None``.
        detail: Optional explanation, free of credentials.
        provider_specific: ``True`` for a provider-specific option name.
    """

    name: str
    status: ParameterStatus
    requested_value: StructuredValue = None
    effective_value: StructuredValue = None
    detail: str | None = None
    provider_specific: bool = False

    def __post_init__(self) -> None:
        require_parameter_name(self.name, self.provider_specific)
        require_instance(self.status, ParameterStatus, "status")
        if self.detail is not None:
            require_description(self.detail, "detail")

        for label in ("requested_value", "effective_value"):
            value = getattr(self, label)
            if value is None:
                continue
            if self.provider_specific:
                value = freeze_value(value, label)
                reject_credential_options(FrozenMap({self.name: value}), label)
            else:
                value = _VALIDATORS[self.name](value, label)
            object.__setattr__(self, label, value)

        requested, effective = self.requested_value, self.effective_value
        status = self.status
        if status in (ParameterStatus.ADJUSTED, ParameterStatus.UNSUPPORTED) and requested is None:
            raise ValueError(f"{status.value} requires a requested_value")
        if status in (ParameterStatus.APPLIED, ParameterStatus.ADJUSTED):
            if effective is None:
                raise ValueError(f"{status.value} requires an effective_value")
        elif effective is not None:
            raise ValueError(f"{status.value} must not carry an effective_value")
        if status is ParameterStatus.APPLIED:
            if requested is not None and not values_match(requested, effective):
                raise ValueError("applied values differ; use the adjusted status")
        if status is ParameterStatus.ADJUSTED and values_match(requested, effective):
            raise ValueError("adjusted requires effective_value to differ from requested_value")
