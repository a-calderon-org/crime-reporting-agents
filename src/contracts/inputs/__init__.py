"""Input contracts: the boundary between supplied inputs and case information.

Depends only on the Python standard library and ``src.domain``; artifacts and
observations are the domain entities. It implements no processor and reads,
transcribes, extracts, translates or detects nothing.
"""

from .consistency import validate_input_processing_result
from .enums import InputProcessingFailureCategory, InputProcessingOutcome
from .failures import InputProcessingFailure
from .languages import LanguagePolicy
from .observations import CandidateObservation
from .processor import InputProcessor
from .requests import InputProcessingRequest
from .results import InputProcessingResult

__all__ = [
    "CandidateObservation",
    "InputProcessingFailure",
    "InputProcessingFailureCategory",
    "InputProcessingOutcome",
    "InputProcessingRequest",
    "InputProcessingResult",
    "InputProcessor",
    "LanguagePolicy",
    "validate_input_processing_result",
]
