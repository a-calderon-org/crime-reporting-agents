"""The common structured error of one execution."""

from dataclasses import dataclass, fields, is_dataclass

from ..agents import AgentFailure, AgentFailureCategory
from ..conversation import ConversationFailure
from ..inputs import InputProcessingFailure
from ..models import InferenceFailure
from ..orchestration import OrchestrationFailure, OrchestrationFailureCategory
from ..skills import SkillReference
from ._validation import freeze_identifiers, require_identifier, require_instance
from .enums import ErrorOrigin, OperationKind
from .security import reject_sensitive_content, require_summary

ComponentFailure = (
    InferenceFailure
    | AgentFailure
    | OrchestrationFailure
    | ConversationFailure
    | InputProcessingFailure
)

_ORIGIN_OF = {
    InferenceFailure: ErrorOrigin.MODEL_INFERENCE,
    AgentFailure: ErrorOrigin.AGENT_EXECUTION,
    OrchestrationFailure: ErrorOrigin.ORCHESTRATION,
    ConversationFailure: ErrorOrigin.CONVERSATION,
    InputProcessingFailure: ErrorOrigin.INPUT_PROCESSING,
}
# Component failures that report a skill which could not be resolved.
_SKILL_FAILURES = (
    AgentFailureCategory.SKILL_UNAVAILABLE,
    OrchestrationFailureCategory.SKILL_LOOKUP_FAILURE,
)
_OPERATIONS = {
    ErrorOrigin.CONFIGURATION: (),
    ErrorOrigin.INPUT_PROCESSING: (OperationKind.INPUT_PROCESSING,),
    ErrorOrigin.CONVERSATION: (OperationKind.CONVERSATION,),
    ErrorOrigin.MODEL_INFERENCE: (OperationKind.INFERENCE,),
    ErrorOrigin.SKILL_RESOLUTION: (OperationKind.AGENT_EXECUTION,),
    ErrorOrigin.AGENT_EXECUTION: (OperationKind.AGENT_EXECUTION,),
    ErrorOrigin.ORCHESTRATION: (OperationKind.ORCHESTRATION_DECISION,),
    ErrorOrigin.REPORT_ASSEMBLY: (OperationKind.REPORT_ASSEMBLY,),
    ErrorOrigin.DOCUMENT_EXPORT: (OperationKind.EXPORT,),
    ErrorOrigin.EXPERIMENT_EXECUTION: (),
    ErrorOrigin.TRACE_HANDLING: tuple(OperationKind),
    ErrorOrigin.UNKNOWN: tuple(OperationKind),
}


@dataclass(frozen=True)
class ExecutionError:
    """One failure of one execution, attributed to where it originated.

    No exception object, stack trace, provider response or diagnostic payload
    can be carried. A component failure is kept as it is; its descriptions must
    also satisfy the bounded summary rule.

    Rules:

    - A component failure fits only its own origin. A failure that reports an
      unresolved skill may instead originate in ``SKILL_RESOLUTION``.
    - With a component failure, ``code`` is the value of its category.
    - ``skill`` is required for, and only for, ``SKILL_RESOLUTION``.
    - The operation, when given, is of a kind that fits the origin.

    Attributes:
        error_id: Externally assigned identifier, unique within the run.
        run_id: Run the error belongs to.
        origin: Originating component.
        code: Extensible error code.
        description: Sanitized single-line description.
        operation_kind: Kind of the failed operation, if one is named.
        operation_id: Identifier of the failed operation.
        component_failure: Original failure of the component, if any.
        skill: Skill that could not be resolved.
        cause_ids: Errors of the same run explicitly declared as causes.
    """

    error_id: str
    run_id: str
    origin: ErrorOrigin
    code: str
    description: str
    operation_kind: OperationKind | None = None
    operation_id: str | None = None
    component_failure: ComponentFailure | None = None
    skill: SkillReference | None = None
    cause_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        require_identifier(self.error_id, "error_id")
        require_identifier(self.run_id, "run_id")
        require_instance(self.origin, ErrorOrigin, "origin")
        require_identifier(self.code, "code")
        require_summary(self.description, "description")
        causes = freeze_identifiers(self.cause_ids, "cause_ids")
        if self.error_id in causes:
            raise ValueError("an error must not cause itself")
        object.__setattr__(self, "cause_ids", causes)
        self._check_operation()
        self._check_component_failure()
        self._check_skill()
        reject_sensitive_content(self, "ExecutionError")

    def _check_operation(self) -> None:
        if (self.operation_kind is None) != (self.operation_id is None):
            raise ValueError("operation_kind and operation_id are given together")
        if self.operation_kind is None:
            return
        require_instance(self.operation_kind, OperationKind, "operation_kind")
        require_identifier(self.operation_id, "operation_id")
        if self.operation_kind not in _OPERATIONS[self.origin]:
            raise ValueError(
                f"a {self.origin.value} error cannot name a {self.operation_kind.value} operation"
            )

    def _check_component_failure(self) -> None:
        failure = self.component_failure
        if failure is None:
            return
        own = _ORIGIN_OF.get(type(failure))
        if own is None:
            raise TypeError(f"unsupported component failure {type(failure).__name__}")
        allowed = {own}
        if getattr(failure, "category") in _SKILL_FAILURES:
            allowed.add(ErrorOrigin.SKILL_RESOLUTION)
        if self.origin not in allowed:
            raise ValueError(
                f"{type(failure).__name__} does not fit the origin {self.origin.value}"
            )
        if self.code != failure.category.value:
            raise ValueError("code must be the category of the component failure")
        _check_descriptions(failure)

    def _check_skill(self) -> None:
        resolution = self.origin is ErrorOrigin.SKILL_RESOLUTION
        if (self.skill is not None) != resolution:
            raise ValueError("skill is required for, and only for, skill_resolution errors")
        if self.skill is None:
            return
        require_instance(self.skill, SkillReference, "skill")
        reported = getattr(self.component_failure, "skill", None)
        if reported is not None and reported != self.skill:
            raise ValueError("skill differs from the skill of the component failure")


def _check_descriptions(failure: object) -> None:
    """Apply the summary rule to every description a component failure nests."""
    for item in fields(failure):  # type: ignore[arg-type]
        value = getattr(failure, item.name)
        if item.name == "description":
            require_summary(value, "component_failure description")
        elif is_dataclass(value):
            _check_descriptions(value)
