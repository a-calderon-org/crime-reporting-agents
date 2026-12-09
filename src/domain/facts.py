"""Case facts and the source-attributed observations that support them."""

from dataclasses import dataclass

from ._validation import (
    freeze_instances,
    optional_identifier,
    optional_text,
    require_identifier,
    require_instance,
    require_unique,
)
from .enums import EvidenceStatus, InformationStatus
from .values import StructuredValue, freeze_value


@dataclass(frozen=True)
class FactObservation:
    """One piece of information attributed to one source artifact.

    The evidence status is declared by the caller and never inferred. A
    verification reference records attribution only; it does not show that any
    verification took place.

    Attributes:
        observation_id: Stable, externally assigned identifier.
        value: Structured value. Top-level ``None`` is rejected: missing
            information is expressed through ``InformationStatus``.
        source_artifact_id: The artifact that supports the observation.
        evidence_status: ``REPORTED``, ``VERIFIED`` or ``UNVERIFIED``.
        source_locator: Optional location within the source artifact.
        verification_reference: Attribution for verification. Required for
            ``VERIFIED`` and not allowed otherwise.
    """

    observation_id: str
    value: StructuredValue
    source_artifact_id: str
    evidence_status: EvidenceStatus
    source_locator: str | None = None
    verification_reference: str | None = None

    def __post_init__(self) -> None:
        require_identifier(self.observation_id, "observation_id")
        require_identifier(self.source_artifact_id, "source_artifact_id")
        require_instance(self.evidence_status, EvidenceStatus, "evidence_status")
        optional_text(self.source_locator, "source_locator")
        optional_text(self.verification_reference, "verification_reference")

        value = freeze_value(self.value, "value")
        if value is None:
            raise ValueError("value must not be None; express missing information with InformationStatus")

        if self.evidence_status is EvidenceStatus.VERIFIED:
            if self.verification_reference is None:
                raise ValueError("VERIFIED observations require a verification_reference")
        elif self.verification_reference is not None:
            raise ValueError("only VERIFIED observations may carry a verification_reference")

        object.__setattr__(self, "value", value)


@dataclass(frozen=True)
class CaseFact:
    """One extensible piece of case information and its availability.

    Observations are always preserved. Conflicts are neither detected nor
    resolved here, and raw value equality is never treated as agreement.

    Structural rules per ``status``:

    * ``SUPPLIED``: at least one observation. A single observation is the
      unambiguous value. Two or more require an explicit
      ``selected_observation_id`` and a ``resolution_reference``, and all
      observations are retained.
    * ``UNKNOWN``: no observations and no selection.
    * ``CONTRADICTORY``: at least two observations, none selected.
    * ``PENDING_CLARIFICATION``: any number of observations, none selected.
    * ``NOT_APPLICABLE``: no observations and no selection. This is distinct
      from ``UNKNOWN``.

    Attributes:
        fact_id: Stable, externally assigned identifier.
        key: Extensible semantic field identifier (an open string).
        status: Information status.
        observations: Immutable collection with unique observation identifiers.
        selected_observation_id: Explicitly selected observation, if any.
        resolution_reference: Attribution for an explicit conflict resolution.
    """

    fact_id: str
    key: str
    status: InformationStatus
    observations: tuple[FactObservation, ...] = ()
    selected_observation_id: str | None = None
    resolution_reference: str | None = None

    def __post_init__(self) -> None:
        require_identifier(self.fact_id, "fact_id")
        require_identifier(self.key, "key")
        require_instance(self.status, InformationStatus, "status")
        optional_identifier(self.selected_observation_id, "selected_observation_id")
        optional_text(self.resolution_reference, "resolution_reference")

        observations = freeze_instances(self.observations, FactObservation, "observations")
        require_unique([o.observation_id for o in observations], "observation identifiers")

        selected = self.selected_observation_id
        if selected is not None and selected not in {o.observation_id for o in observations}:
            raise ValueError(f"selected_observation_id {selected!r} matches no observation")
        if self.resolution_reference is not None and selected is None:
            raise ValueError("resolution_reference requires a selected_observation_id")

        status = self.status
        if status is InformationStatus.SUPPLIED:
            if not observations:
                raise ValueError("SUPPLIED facts require at least one observation")
            if len(observations) > 1 and (selected is None or self.resolution_reference is None):
                raise ValueError(
                    "SUPPLIED facts with several observations require a selected_observation_id "
                    "and a resolution_reference"
                )
        else:
            if selected is not None:
                raise ValueError(f"{status.name} facts must not select an observation")
            if status in (InformationStatus.UNKNOWN, InformationStatus.NOT_APPLICABLE):
                if observations:
                    raise ValueError(f"{status.name} facts must not carry observations")
            elif status is InformationStatus.CONTRADICTORY and len(observations) < 2:
                raise ValueError("CONTRADICTORY facts require at least two observations")

        object.__setattr__(self, "observations", observations)

    @property
    def selected_observation(self) -> FactObservation | None:
        """The explicitly selected observation, or the only one of a ``SUPPLIED`` fact."""
        if self.status is not InformationStatus.SUPPLIED:
            return None
        if self.selected_observation_id is None:
            return self.observations[0]
        return next(o for o in self.observations if o.observation_id == self.selected_observation_id)
