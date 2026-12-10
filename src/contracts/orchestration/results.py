"""Structured orchestration results."""

from dataclasses import dataclass

from ...domain import ClarificationRequest, ReportSection
from ..agents import AgentOutcome
from ..models import InferenceOutcome, ModelResponse
from ._validation import (
    freeze_instances,
    require_identifier,
    require_instance,
    require_unique,
    same,
)
from .decisions import OrchestrationDecision
from .enums import DecisionType, OrchestrationFailureCategory, OrchestrationOutcome
from .executions import AgentExecutionRecord
from .failures import OrchestrationFailure

_USABLE = (AgentOutcome.SUCCESS, AgentOutcome.PARTIAL)
_OUTCOME = OrchestrationOutcome


@dataclass(frozen=True)
class OrchestrationResult:
    """The structured result of one orchestration request.

    Usable sections are derived from the recorded agent results, never stored
    separately. No ``ReportDocument`` is built, and execution order is not report
    presentation order.

    Invariants checked here, without the request:

    - Unique decision, step, agent, agent request, section, clarification
      request and failure-referenced identifiers; inference request identifiers
      are unique across coordination and agent responses of the run.
    - Every execution corresponds to an ``EXECUTE_AGENT`` decision with the same
      step, in decision order; the request receives exactly the step's facts and
      previous sections. An execution decision without an execution must be
      explained by a failure that names its step or decision.
    - Every previous section resolves, with identical content, to a section
      produced by an earlier execution.
    - Every coordination inference named by a decision or failure is preserved
      in ``coordination_responses``; an executed decision rests on a successful
      one. A ``MODEL_FAILURE`` naming one matches its unsuccessful response.
    - Every agent failure is represented by exactly one ``AGENT_FAILURE`` that
      carries the same failure.

    Rules by outcome:

    - ``SUCCESS``: at least one execution, all ``SUCCESS``; no failure; no
      unsuccessful coordination response.
    - ``PARTIAL``: at least one usable section and at least one failure.
    - ``FAILED``: no usable section and at least one failure.
    - ``CLARIFICATION_REQUIRED``: at least one open clarification request; no
      execution, execution decision or failure.

    Request-dependent rules are checked by ``validate_orchestration_result``.

    Attributes:
        run_id: Run identifier.
        orchestrator_id: Orchestrator identifier.
        orchestrator_version: Orchestrator version.
        outcome: Structural outcome.
        decisions: Coordination decisions in chronological order.
        agent_executions: Agent executions in execution order.
        coordination_responses: Coordination model responses, successful or not.
        clarification_requests: Outstanding open clarification requests, as
            supplied; never created, answered or closed here.
        failures: Structured failures.
    """

    run_id: str
    orchestrator_id: str
    orchestrator_version: str
    outcome: OrchestrationOutcome
    decisions: tuple[OrchestrationDecision, ...]
    agent_executions: tuple[AgentExecutionRecord, ...]
    coordination_responses: tuple[ModelResponse, ...]
    clarification_requests: tuple[ClarificationRequest, ...]
    failures: tuple[OrchestrationFailure, ...]

    def __post_init__(self) -> None:
        require_identifier(self.run_id, "run_id")
        require_identifier(self.orchestrator_id, "orchestrator_id")
        require_identifier(self.orchestrator_version, "orchestrator_version")
        require_instance(self.outcome, OrchestrationOutcome, "outcome")
        for label, cls in (
            ("decisions", OrchestrationDecision),
            ("agent_executions", AgentExecutionRecord),
            ("coordination_responses", ModelResponse),
            ("clarification_requests", ClarificationRequest),
            ("failures", OrchestrationFailure),
        ):
            object.__setattr__(self, label, freeze_instances(getattr(self, label), cls, label))

        self._check_identifiers()
        self._check_executions()
        self._check_coordination_references()
        self._check_failures()
        self._check_outcome()

    @property
    def sections(self) -> tuple[ReportSection, ...]:
        """Usable sections of ``SUCCESS`` and ``PARTIAL`` executions, in execution order."""
        return tuple(
            record.result.section
            for record in self.agent_executions
            if record.result.outcome in _USABLE and record.result.section is not None
        )

    def execution_for(self, agent_request_id: str) -> AgentExecutionRecord | None:
        """The execution whose agent request has ``agent_request_id``."""
        return next(
            (r for r in self.agent_executions if r.request.request_id == agent_request_id), None
        )

    def coordination_response(self, inference_request_id: str) -> ModelResponse | None:
        """The coordination response with ``inference_request_id``."""
        return next(
            (r for r in self.coordination_responses if r.request_id == inference_request_id),
            None,
        )

    @property
    def execute_decisions(self) -> tuple[OrchestrationDecision, ...]:
        """``EXECUTE_AGENT`` decisions in chronological order."""
        return tuple(d for d in self.decisions if d.decision_type is DecisionType.EXECUTE_AGENT)

    def _check_identifiers(self) -> None:
        require_unique([d.decision_id for d in self.decisions], "decision identifiers")
        steps = [d.step for d in self.execute_decisions]
        require_unique([s.step_id for s in steps if s is not None], "step identifiers")
        require_unique([s.agent_id for s in steps if s is not None], "executed agent identifiers")
        records = self.agent_executions
        require_unique([r.step_id for r in records], "execution step identifiers")
        require_unique([r.agent_id for r in records], "execution agent identifiers")
        require_unique([r.request.request_id for r in records], "agent request identifiers")
        for record in records:
            if record.request.run_id != self.run_id:
                raise ValueError(f"execution {record.step_id!r} belongs to another run")
        require_unique(
            [r.result.section.section_id for r in records if r.result.section is not None],
            "section identifiers",
        )
        require_unique(
            [r.request_id for r in self.coordination_responses]
            + [i.request_id for r in records for i in r.result.inference_responses],
            "inference request identifiers",
        )
        require_unique(
            [r.request_id for r in self.clarification_requests], "clarification request identifiers"
        )
        for request in self.clarification_requests:
            if not request.is_open:
                raise ValueError(f"clarification request {request.request_id!r} is not open")

    def _check_executions(self) -> None:
        decisions = {d.step_id: d for d in self.execute_decisions}
        order = [d.step_id for d in self.execute_decisions]
        positions = []
        produced: dict[str, ReportSection] = {}
        for record in self.agent_executions:
            decision = decisions.get(record.step_id)
            if decision is None or decision.step is None:
                raise ValueError(f"execution {record.step_id!r} has no execution decision")
            positions.append(order.index(record.step_id))
            step = decision.step
            context = record.request.context
            if step.agent_id != record.agent_id:
                raise ValueError(f"execution {record.step_id!r} runs another agent than its step")
            if tuple(f.fact_id for f in context.facts) != step.fact_ids:
                raise ValueError(f"execution {record.step_id!r} receives other facts than its step")
            if tuple(s.section_id for s in context.previous_sections) != step.previous_section_ids:
                raise ValueError(
                    f"execution {record.step_id!r} receives other previous sections than its step"
                )
            for section in context.previous_sections:
                earlier = produced.get(section.section_id)
                if earlier is None:
                    raise ValueError(
                        f"execution {record.step_id!r} cites section {section.section_id!r}, "
                        "which no earlier execution produced"
                    )
                if not same(section, earlier):
                    raise ValueError(
                        f"execution {record.step_id!r} receives a modified section "
                        f"{section.section_id!r}"
                    )
            if record.result.section is not None:
                produced[record.result.section.section_id] = record.result.section
        if positions != sorted(positions):
            raise ValueError("executions must follow the order of their decisions")

    def _check_coordination_references(self) -> None:
        executed = {r.step_id for r in self.agent_executions}
        open_ids = {r.request_id for r in self.clarification_requests}
        for decision in self.decisions:
            for request_id in decision.clarification_request_ids:
                if request_id not in open_ids:
                    raise ValueError(
                        f"decision {decision.decision_id!r} names clarification request "
                        f"{request_id!r}, which is not an outstanding open request"
                    )
            if decision.inference_request_id is None:
                continue
            response = self.coordination_response(decision.inference_request_id)
            if response is None:
                raise ValueError(
                    f"decision {decision.decision_id!r} names a coordination inference that is "
                    "not preserved"
                )
            if decision.step_id in executed and response.outcome is not InferenceOutcome.SUCCESS:
                raise ValueError(
                    f"executed decision {decision.decision_id!r} rests on an unsuccessful inference"
                )

    def _check_failures(self) -> None:
        decisions = {d.decision_id: d for d in self.decisions}
        steps = {d.step_id: d.step for d in self.execute_decisions}
        represented: list[str] = []
        for failure in self.failures:
            record = None
            if failure.agent_request_id is not None:
                record = self.execution_for(failure.agent_request_id)
                if record is None:
                    raise ValueError(
                        f"failure names the unknown agent request {failure.agent_request_id!r}"
                    )
                if failure.step_id is not None and failure.step_id != record.step_id:
                    raise ValueError("failure step_id does not match its agent request")
                if failure.agent_id is not None and failure.agent_id != record.agent_id:
                    raise ValueError("failure agent_id does not match its agent request")
            step = steps.get(failure.step_id)
            if step is not None and failure.agent_id not in (None, step.agent_id):
                raise ValueError("failure agent_id does not match its step")
            if failure.decision_id is not None:
                decision = decisions.get(failure.decision_id)
                if decision is None:
                    raise ValueError(f"failure names the unknown decision {failure.decision_id!r}")
                if decision.step is not None:
                    if failure.step_id not in (None, decision.step_id):
                        raise ValueError("failure step_id does not match its decision")
                    if failure.agent_id not in (None, decision.agent_id):
                        raise ValueError("failure agent_id does not match its decision")
                    if record is not None and (record.step_id, record.agent_id) != (
                        decision.step_id,
                        decision.agent_id,
                    ):
                        raise ValueError("failure agent request does not match its decision")
            if failure.inference_request_id is not None:
                response = self.coordination_response(failure.inference_request_id)
                if response is None:
                    raise ValueError(
                        "failure names a coordination inference that is not preserved"
                    )
                if failure.category is OrchestrationFailureCategory.MODEL_FAILURE:
                    if response.outcome is InferenceOutcome.SUCCESS:
                        raise ValueError("a model failure cannot name a successful inference")
                    if not same(response.failure, failure.inference_failure):
                        raise ValueError("inference_failure differs from the named response")
            if failure.category is OrchestrationFailureCategory.AGENT_FAILURE:
                assert record is not None
                if record.result.failure is None or not same(
                    record.result.failure, failure.agent_failure
                ):
                    raise ValueError("agent_failure differs from the failure of its agent result")
                represented.append(record.request.request_id)
        require_unique(represented, "agent failure representations")
        for record in self.agent_executions:
            if record.result.failure is not None and record.request.request_id not in represented:
                raise ValueError(
                    f"the failure of agent request {record.request.request_id!r} is not represented"
                )

        executed = {r.step_id for r in self.agent_executions}
        for decision in self.execute_decisions:
            if decision.step_id in executed:
                continue
            if not any(
                f.step_id == decision.step_id or f.decision_id == decision.decision_id
                for f in self.failures
            ):
                raise ValueError(
                    f"execution decision {decision.decision_id!r} has neither an execution nor "
                    "an explaining failure"
                )

    def _check_outcome(self) -> None:
        outcome = self.outcome
        if outcome is _OUTCOME.CLARIFICATION_REQUIRED:
            if not self.clarification_requests:
                raise ValueError("clarification_required needs an open clarification request")
            if self.agent_executions or self.execute_decisions or self.failures:
                raise ValueError(
                    "clarification_required permits no execution, execution decision or failure"
                )
            return
        if outcome is _OUTCOME.SUCCESS:
            if not self.agent_executions:
                raise ValueError("success requires at least one agent execution")
            if any(r.result.outcome is not AgentOutcome.SUCCESS for r in self.agent_executions):
                raise ValueError("success requires every agent execution to succeed")
            if self.failures:
                raise ValueError("success must not carry failures")
            if any(r.outcome is not InferenceOutcome.SUCCESS for r in self.coordination_responses):
                raise ValueError("success must not contain an unsuccessful coordination inference")
            return
        if not self.failures:
            raise ValueError(f"{outcome.value} requires at least one failure")
        if outcome is _OUTCOME.PARTIAL and not self.sections:
            raise ValueError("partial requires at least one usable section")
        if outcome is _OUTCOME.FAILED and self.sections:
            raise ValueError("failed must not contain usable sections")
