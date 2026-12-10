"""The common input processor protocol."""

from typing import Protocol

from .requests import InputProcessingRequest
from .results import InputProcessingResult


class InputProcessor(Protocol):
    """Structural interface of one input processor; no inheritance is required.

    An implementation processes one original artifact. How it reaches external
    content is fixed when it is constructed, never through the request.
    """

    def process(self, request: InputProcessingRequest) -> InputProcessingResult:
        """Process one request synchronously and return a structured result."""
        ...
