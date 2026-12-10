"""Candidate observations: information proposed by input processing."""

from dataclasses import dataclass

from ...domain import EvidenceStatus, FactObservation
from ._validation import require_identifier, require_instance


@dataclass(frozen=True)
class CandidateObservation:
    """Proposed information about one semantic field, not accepted case information.

    The value and its provenance are the domain ``FactObservation``. Several
    candidates may share a ``key``, including contradictory ones; none is
    preferred, merged or turned into a ``CaseFact`` here. Extraction is not
    independent verification, so ``VERIFIED`` observations are rejected.

    Attributes:
        key: Extensible semantic field identifier (an open string).
        observation: Value, source artifact, locator and evidence status
            (``REPORTED`` or ``UNVERIFIED``).
    """

    key: str
    observation: FactObservation

    def __post_init__(self) -> None:
        require_identifier(self.key, "key")
        require_instance(self.observation, FactObservation, "observation")
        if self.observation.evidence_status is EvidenceStatus.VERIFIED:
            raise ValueError("candidate observations must not be VERIFIED")
