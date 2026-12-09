"""Domain contracts of Crime Reporting Agents.

Immutable, structurally validated entities for inputs, case information,
clarification, conversation state and report structure. The package depends only
on the Python standard library and on no provider, agent, orchestrator,
evaluator, exporter or legacy model module.
"""

from .artifacts import InputArtifact
from .case import CaseContext
from .clarification import ClarificationRequest
from .conversation import TERMINAL_STAGES, ConversationState
from .enums import (
    ClarificationStatus,
    ConversationStage,
    EvidenceStatus,
    InformationStatus,
    InputKind,
    ReportStatus,
)
from .facts import CaseFact, FactObservation
from .report import ReportDocument, ReportSection
from .values import FrozenMap, StructuredValue, freeze_value

__all__ = [
    "TERMINAL_STAGES",
    "CaseContext",
    "CaseFact",
    "ClarificationRequest",
    "ClarificationStatus",
    "ConversationStage",
    "ConversationState",
    "EvidenceStatus",
    "FactObservation",
    "FrozenMap",
    "InformationStatus",
    "InputArtifact",
    "InputKind",
    "ReportDocument",
    "ReportSection",
    "ReportStatus",
    "StructuredValue",
    "freeze_value",
]
