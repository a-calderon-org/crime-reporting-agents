"""Structured failures of the inference boundary.

This is not a system-wide error model. It holds no exception object, raw
provider response or authentication data.
"""

from dataclasses import dataclass

from ._validation import (
    optional_identifier,
    reject_credential_text,
    require_description,
    require_instance,
)
from .enums import InferenceFailureCategory


@dataclass(frozen=True)
class InferenceFailure:
    """One inference failure.

    Attributes:
        category: Failure category.
        description: Sanitized, human-readable description. The caller sanitizes
            it; only visibly embedded credentials are rejected here.
        unsupported_parameter: Required for, and only for,
            ``UNSUPPORTED_PARAMETER``.
        unsupported_capability: Required for, and only for,
            ``UNSUPPORTED_CAPABILITY``.
        provider_error_code: Optional non-sensitive provider error identifier.
    """

    category: InferenceFailureCategory
    description: str
    unsupported_parameter: str | None = None
    unsupported_capability: str | None = None
    provider_error_code: str | None = None

    def __post_init__(self) -> None:
        require_instance(self.category, InferenceFailureCategory, "category")
        require_description(self.description, "description")
        for label, category in (
            ("unsupported_parameter", InferenceFailureCategory.UNSUPPORTED_PARAMETER),
            ("unsupported_capability", InferenceFailureCategory.UNSUPPORTED_CAPABILITY),
        ):
            value = optional_identifier(getattr(self, label), label)
            if (value is not None) != (self.category is category):
                raise ValueError(f"{label} is required for, and only for, {category.value}")
        if optional_identifier(self.provider_error_code, "provider_error_code") is not None:
            reject_credential_text(self.provider_error_code, "provider_error_code")
