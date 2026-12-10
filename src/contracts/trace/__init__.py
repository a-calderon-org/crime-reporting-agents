"""Execution trace contracts: immutable evidence about one execution.

Depends on the Python standard library, ``src.domain``, the error contracts and
the public contracts of the other boundaries; no other package depends on this
one. It collects, emits, serializes and stores nothing, and it influences no
model, prompt, skill, orchestration or experimental configuration. The
orchestration ``OrchestrationTraceSink`` is unchanged.
"""

from .agents import AgentEvidence
from .artifacts import ArtifactReference
from .budgets import BudgetAssessment
from .configuration import AuthorizedConfiguration
from .consistency import validate_execution_identity, validate_execution_record
from .context import ContextEvidence
from .deviations import Deviation, find_deviations
from .enums import (
    ArtifactFormat,
    BudgetCompliance,
    ConsumerRole,
    DeviationCode,
    ExecutionOutcome,
    MeasurementCoverage,
    TokenDimension,
    TotalBasis,
)
from .identity import ExecutionIdentity
from .inference import InferenceEvidence
from .measurements import ExecutionDuration, ObservedCount, ResourceEvidence, TokenTotal
from .orchestration import OrchestrationEvidence
from .record import ExecutionRecord
from .sections import SectionEvidence
from .software import SoftwareProvenance

__all__ = [
    "AgentEvidence",
    "ArtifactFormat",
    "ArtifactReference",
    "AuthorizedConfiguration",
    "BudgetAssessment",
    "BudgetCompliance",
    "ConsumerRole",
    "ContextEvidence",
    "Deviation",
    "DeviationCode",
    "ExecutionDuration",
    "ExecutionIdentity",
    "ExecutionOutcome",
    "ExecutionRecord",
    "InferenceEvidence",
    "MeasurementCoverage",
    "ObservedCount",
    "OrchestrationEvidence",
    "ResourceEvidence",
    "SectionEvidence",
    "SoftwareProvenance",
    "TokenDimension",
    "TokenTotal",
    "TotalBasis",
    "validate_execution_identity",
    "validate_execution_record",
    "find_deviations",
]
