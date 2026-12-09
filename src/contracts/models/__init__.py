"""Model abstraction contracts: the common inference boundary.

Immutable, structurally validated data contracts and a synchronous provider
protocol. The package depends only on the Python standard library and the
structured values of ``src.domain``. It imports no provider SDK and no legacy
model module, and it runs no inference.
"""

from .assignments import ModelAssignment
from .capabilities import ModalitySupport, ModelCapabilities, ParameterSupport, RoleSupport
from .enums import (
    FinishReason,
    InferenceFailureCategory,
    InferenceOutcome,
    MeasurementScope,
    MeasurementSource,
    MessageRole,
    Modality,
    ParameterStatus,
    SupportStatus,
)
from .failures import InferenceFailure
from .identity import ModelReference
from .messages import ModelMessage
from .parameters import COMMON_PARAMETER_NAMES, InferenceParameters, ParameterOutcome
from .provider import CapabilityLookupError, ModelProvider
from .requests import ModelRequest
from .responses import ModelResponse
from .usage import DurationMeasurement, InferenceUsage, TokenMeasurement

__all__ = [
    "COMMON_PARAMETER_NAMES",
    "CapabilityLookupError",
    "DurationMeasurement",
    "FinishReason",
    "InferenceFailure",
    "InferenceFailureCategory",
    "InferenceOutcome",
    "InferenceParameters",
    "InferenceUsage",
    "MeasurementScope",
    "MeasurementSource",
    "MessageRole",
    "ModalitySupport",
    "Modality",
    "ModelAssignment",
    "ModelCapabilities",
    "ModelMessage",
    "ModelProvider",
    "ModelReference",
    "ModelRequest",
    "ModelResponse",
    "ParameterOutcome",
    "ParameterStatus",
    "ParameterSupport",
    "RoleSupport",
    "SupportStatus",
    "TokenMeasurement",
]
