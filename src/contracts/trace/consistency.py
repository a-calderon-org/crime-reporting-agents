"""Validation of execution evidence against supplied definitions and snapshots.

Each check compares objects the caller already has. Nothing is loaded, resolved
or repaired.
"""

from collections.abc import Sequence

from ...domain import CaseContext, ConversationState
from ..experiments import ExperimentDefinition
from ._validation import freeze_instances, require_instance, same
from .configuration import AuthorizedConfiguration
from .enums import ExecutionOutcome
from .identity import ExecutionIdentity
from .record import ExecutionRecord


def validate_execution_identity(
    identity: ExecutionIdentity, definition: ExperimentDefinition
) -> None:
    """Check an experimental identity against its experiment definition.

    The experiment, version and condition must be those of the definition, the
    seed and zero-based repetition index must fit the condition's repetition
    policy, and a dataset declared by the condition must be the one named.
    """
    require_instance(identity, ExecutionIdentity, "identity")
    require_instance(definition, ExperimentDefinition, "definition")
    if not identity.is_experimental:
        raise ValueError("a standalone execution has no experiment to validate against")
    if (identity.experiment_id, identity.experiment_version) != (
        definition.experiment_id,
        definition.version,
    ):
        raise ValueError("identity names another experiment or version")
    condition = definition.condition(identity.condition_id)
    if condition is None:
        raise ValueError(f"unknown condition {identity.condition_id!r}")
    repetition = condition.repetition
    if repetition is None:
        raise ValueError("the condition declares no repetition policy")
    if identity.experiment_seed not in repetition.seeds:
        raise ValueError("experiment_seed is not a seed of the repetition policy")
    if identity.repetition_index >= repetition.repetitions_per_seed:
        raise ValueError("repetition_index exceeds repetitions_per_seed")
    if identity.dataset != condition.dataset:
        raise ValueError("identity names another dataset than the condition")


def validate_execution_record(
    record: ExecutionRecord,
    definition: ExperimentDefinition | None = None,
    case_contexts: Sequence[CaseContext] = (),
    conversation_states: Sequence[ConversationState] = (),
) -> None:
    """Check a record against what the caller supplies.

    With ``definition`` the identity and the held configuration must be exactly
    those of the declared condition. With ``case_contexts`` every supplied
    context must resolve to a snapshot and its facts. With
    ``conversation_states`` conversation and clarification references must
    resolve. Departures during execution are not rejected; see
    ``find_deviations``.
    """
    require_instance(record, ExecutionRecord, "record")
    if definition is not None:
        validate_execution_identity(record.identity, definition)
        if record.configuration is not None:
            condition = definition.condition(record.identity.condition_id)
            declared = AuthorizedConfiguration.from_condition(condition, definition.model_catalog)
            if not same(record.configuration, declared):
                raise ValueError("the configuration differs from the declared condition")

    cases = freeze_instances(case_contexts, CaseContext, "case_contexts")
    if cases:
        snapshots = {(case.case_id, case.revision): case for case in cases}
        for item in record.contexts:
            case = snapshots.get((item.case_id, item.context_revision))
            if case is None:
                raise ValueError(f"context {item.context_id!r} names an unsupplied case revision")
            unknown = set(item.fact_ids) - {fact.fact_id for fact in case.facts}
            if unknown:
                raise ValueError(
                    f"context {item.context_id!r} names unknown facts {sorted(unknown)}"
                )

    states = freeze_instances(conversation_states, ConversationState, "conversation_states")
    if not states:
        return
    requests: dict[str, set[str]] = {}
    open_requests: set[str] = set()
    for state in states:
        if state.case_id != record.identity.case_id:
            raise ValueError("a conversation state belongs to another case")
        known = requests.setdefault(state.conversation_id, set())
        known.update(r.request_id for r in state.clarification_requests)
        open_requests.update(r.request_id for r in state.open_requests)
    for item in record.contexts:
        if item.conversation_id is None:
            continue
        if item.conversation_id not in requests:
            raise ValueError(f"context {item.context_id!r} names an unsupplied conversation")
        if set(item.clarification_request_ids) - requests[item.conversation_id]:
            raise ValueError(f"context {item.context_id!r} names unknown clarification requests")
    known_ids = set().union(*requests.values())
    decisions = () if record.orchestration is None else record.orchestration.decisions
    for decision in decisions:
        if set(decision.clarification_request_ids) - known_ids:
            raise ValueError(
                f"decision {decision.decision_id!r} names unknown clarification requests"
            )
    unresolved = set(record.clarification_request_ids)
    if unresolved - known_ids:
        raise ValueError("the record names unknown clarification requests")
    if record.outcome is ExecutionOutcome.CLARIFICATION_REQUIRED and unresolved - open_requests:
        raise ValueError("clarification_required names requests that are not open")
