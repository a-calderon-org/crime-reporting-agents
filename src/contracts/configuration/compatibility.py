"""Parameter compatibility and override policy."""

from dataclasses import dataclass

from ._validation import require_instance
from .enums import UnsupportedParameterAction


@dataclass(frozen=True)
class CompatibilityPolicy:
    """What is permitted for requested inference parameters.

    The field names are those of the ``compatibility`` block of the experiment
    declarations. The policy states requirements; it queries no provider,
    merges no parameter and resolves no override.

    Attributes:
        unsupported_parameters: What an unsupported parameter must lead to.
        silent_adjustments: Always ``False``: silent adjustment is not
            configurable.
        model_overrides: Whether report-generation parameters may differ
            because of the model they are assigned to.
    """

    unsupported_parameters: UnsupportedParameterAction
    silent_adjustments: bool
    model_overrides: bool

    def __post_init__(self) -> None:
        require_instance(
            self.unsupported_parameters, UnsupportedParameterAction, "unsupported_parameters"
        )
        require_instance(self.silent_adjustments, bool, "silent_adjustments")
        require_instance(self.model_overrides, bool, "model_overrides")
        if self.silent_adjustments:
            raise ValueError("silent parameter adjustments are not permitted")
