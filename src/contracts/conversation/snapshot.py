"""Conversation snapshot: one consistent view of an interaction."""

from dataclasses import dataclass

from ...domain import CaseContext, ConversationState, InputArtifact
from ..inputs import LanguagePolicy
from ._validation import require_instance
from .clarification import ClarificationProgress
from .enums import ConversationRole
from .history import ConversationHistory


@dataclass(frozen=True)
class ConversationSnapshot:
    """An immutable view relating history, state, case context and clarification.

    The concepts stay separate: history is what was exchanged, state is where
    the interaction stands, the case context holds the consolidated facts and
    the original and derived artifacts, and clarification requests live in the
    state. Assistant and system text is never user evidence.

    Cross-contract rules:

    - One case and one conversation identity; the state's context revision is
      that of the case context.
    - Collected artifacts exist in the case context. Every original artifact of
      the context declares an accepted input language or none.
    - User messages reference original, collected artifacts.
    - Clarification references name requests of the state. Their target facts
      and response artifacts exist in the case context.
    - A user message answers only requests communicated by an earlier assistant
      message.
    - Response attribution agrees in both directions: each request a user
      message answers records a response that is, or derives from, an artifact
      of that message; and every recorded response is, or derives only from,
      artifacts of the user messages answering that request.
    - ``questions_asked`` equals the clarification references of the assistant
      messages.
    - A terminated clarification process has no open request.

    Attributes:
        history: Exchanged messages.
        state: Interaction state, including every clarification request.
        case_context: Consolidated case information.
        language_policy: Language configuration of the interaction.
        clarification_progress: Budget, usage and termination.
    """

    history: ConversationHistory
    state: ConversationState
    case_context: CaseContext
    language_policy: LanguagePolicy
    clarification_progress: ClarificationProgress

    def __post_init__(self) -> None:
        require_instance(self.history, ConversationHistory, "history")
        require_instance(self.state, ConversationState, "state")
        require_instance(self.case_context, CaseContext, "case_context")
        require_instance(self.language_policy, LanguagePolicy, "language_policy")
        require_instance(
            self.clarification_progress, ClarificationProgress, "clarification_progress"
        )
        self._check_identity()
        self._check_artifacts()
        self._check_clarification_references()
        self._check_response_attribution()
        self._check_clarification_progress()

    def _check_identity(self) -> None:
        if not self.history.case_id == self.state.case_id == self.case_context.case_id:
            raise ValueError("history, state and case_context must belong to one case")
        if self.history.conversation_id != self.state.conversation_id:
            raise ValueError("history and state belong to different conversations")
        if self.state.context_revision != self.case_context.revision:
            raise ValueError("state.context_revision does not match the case context revision")

    def _check_artifacts(self) -> None:
        artifacts = {a.artifact_id: a for a in self.case_context.artifacts}
        collected = set(self.state.collected_artifact_ids)
        for artifact_id in self.state.collected_artifact_ids:
            if artifact_id not in artifacts:
                raise ValueError(f"collected artifact {artifact_id!r} is not in the case context")
        for artifact in self.case_context.artifacts:
            if not artifact.derived_from and not self.language_policy.accepts_input_language(
                artifact.language
            ):
                raise ValueError(
                    f"original artifact {artifact.artifact_id!r} declares the language "
                    f"{artifact.language!r}, which is not an accepted input language"
                )
        for message in self.history.messages:
            for artifact_id in message.artifact_ids:
                if artifact_id not in collected or artifacts[artifact_id].derived_from:
                    raise ValueError(
                        f"message {message.message_id!r} must reference original collected "
                        f"artifacts, not {artifact_id!r}"
                    )

    def _check_clarification_references(self) -> None:
        requests = {r.request_id for r in self.state.clarification_requests}
        facts = {f.fact_id for f in self.case_context.facts}
        artifacts = {a.artifact_id for a in self.case_context.artifacts}
        for request in self.state.clarification_requests:
            for fact_id in request.target_fact_ids:
                if fact_id not in facts:
                    raise ValueError(
                        f"clarification request {request.request_id!r} targets unknown fact "
                        f"{fact_id!r}"
                    )
            for artifact_id in request.response_artifact_ids:
                if artifact_id not in artifacts:
                    raise ValueError(
                        f"clarification request {request.request_id!r} cites unknown artifact "
                        f"{artifact_id!r}"
                    )

        communicated: set[str] = set()
        for message in self.history.messages:
            for request_id in message.clarification_request_ids:
                if request_id not in requests:
                    raise ValueError(
                        f"message {message.message_id!r} references unknown clarification "
                        f"request {request_id!r}"
                    )
                if message.role is ConversationRole.ASSISTANT:
                    communicated.add(request_id)
                elif request_id not in communicated:
                    raise ValueError(
                        f"message {message.message_id!r} answers {request_id!r} before it was "
                        "communicated"
                    )

    def _check_response_attribution(self) -> None:
        artifacts = {a.artifact_id: a for a in self.case_context.artifacts}
        requests = {r.request_id: r for r in self.state.clarification_requests}
        origins = {
            artifact_id: _original_sources(artifact_id, artifacts)
            for request in requests.values()
            for artifact_id in request.response_artifact_ids
        }
        supplied: dict[str, set[str]] = {request_id: set() for request_id in requests}
        for message in self.history.messages:
            if message.role is not ConversationRole.USER:
                continue
            for request_id in message.clarification_request_ids:
                responses = requests[request_id].response_artifact_ids
                if all(origins[a].isdisjoint(message.artifact_ids) for a in responses):
                    raise ValueError(
                        f"clarification request {request_id!r} records no response from message "
                        f"{message.message_id!r}"
                    )
                supplied[request_id].update(message.artifact_ids)
        for request_id, request in requests.items():
            for artifact_id in request.response_artifact_ids:
                if not origins[artifact_id] <= supplied[request_id]:
                    raise ValueError(
                        f"clarification request {request_id!r} cites {artifact_id!r}, which no "
                        "user message supplied in answer to it"
                    )

    def _check_clarification_progress(self) -> None:
        progress = self.clarification_progress
        asked = sum(
            len(message.clarification_request_ids)
            for message in self.history.messages
            if message.role is ConversationRole.ASSISTANT
        )
        if progress.questions_asked != asked:
            raise ValueError(
                f"questions_asked is {progress.questions_asked} but the history records {asked}"
            )
        if progress.termination_reason is not None and self.state.open_requests:
            raise ValueError("a terminated clarification process must have no open request")


def _original_sources(artifact_id: str, artifacts: dict[str, InputArtifact]) -> frozenset[str]:
    """The original artifacts ``artifact_id`` is, or is derived from.

    ``CaseContext`` guarantees that derivation sources resolve and are acyclic.
    """
    originals: set[str] = set()
    seen: set[str] = set()
    pending = [artifact_id]
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        sources = artifacts[current].derived_from
        if sources:
            pending.extend(sources)
        else:
            originals.add(current)
    return frozenset(originals)
