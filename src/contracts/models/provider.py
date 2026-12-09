"""The synchronous inference boundary implemented by model providers."""

from typing import Protocol

from ._validation import require_instance
from .capabilities import ModelCapabilities
from .failures import InferenceFailure
from .identity import ModelReference
from .requests import ModelRequest
from .responses import ModelResponse


class CapabilityLookupError(Exception):
    """Capabilities could not be looked up.

    Carries only a structured :class:`InferenceFailure`. Implementations raise
    it ``from None`` so that provider exception objects are not retained.
    """

    def __init__(self, failure: InferenceFailure) -> None:
        require_instance(failure, InferenceFailure, "failure")
        super().__init__(failure.description)
        self.failure = failure


class ModelProvider(Protocol):
    """Structural interface shared by local and remote providers.

    No inheritance is required: any object with these methods conforms.
    """

    def get_capabilities(self, model: ModelReference) -> ModelCapabilities:
        """Return the declared capabilities of ``model``.

        What the provider cannot determine is left undeclared, which reads as
        ``UNKNOWN``.

        Raises:
            CapabilityLookupError: when the lookup itself cannot be carried out,
                for example because the model is unavailable.
        """
        ...

    def generate(self, request: ModelRequest) -> ModelResponse:
        """Run one inference and return its result.

        Execution failures and incompatible conditions are returned as a
        :class:`ModelResponse` carrying an :class:`InferenceFailure`, not raised.
        No retry or fallback is implied.
        """
        ...
