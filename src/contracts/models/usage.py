"""Observable usage and duration measurements.

An unavailable measurement is ``None``. Zero is an observed value. Nothing is
estimated or computed here, and equal token counts do not imply equal
computational work across models.
"""

from dataclasses import dataclass

from ._validation import require_instance, require_int, require_number
from .enums import MeasurementScope, MeasurementSource


def _require_provenance(source: object, scope: object) -> None:
    require_instance(source, MeasurementSource, "source")
    require_instance(scope, MeasurementScope, "scope")


@dataclass(frozen=True)
class TokenMeasurement:
    """One token count with its provenance and scope."""

    count: int
    source: MeasurementSource
    scope: MeasurementScope

    def __post_init__(self) -> None:
        if require_int(self.count, "count") < 0:
            raise ValueError("count must not be negative")
        _require_provenance(self.source, self.scope)


@dataclass(frozen=True)
class DurationMeasurement:
    """One duration in seconds with its provenance and scope."""

    seconds: float
    source: MeasurementSource
    scope: MeasurementScope

    def __post_init__(self) -> None:
        if require_number(self.seconds, "seconds") < 0:
            raise ValueError("seconds must not be negative")
        _require_provenance(self.source, self.scope)


@dataclass(frozen=True)
class InferenceUsage:
    """Measurements observed for one inference.

    ``total_tokens`` is an independent observation; it need not equal the sum of
    input and output tokens.
    """

    input_tokens: TokenMeasurement | None = None
    output_tokens: TokenMeasurement | None = None
    total_tokens: TokenMeasurement | None = None
    duration: DurationMeasurement | None = None

    def __post_init__(self) -> None:
        for label in ("input_tokens", "output_tokens", "total_tokens"):
            value = getattr(self, label)
            if value is not None:
                require_instance(value, TokenMeasurement, label)
        if self.duration is not None:
            require_instance(self.duration, DurationMeasurement, "duration")
