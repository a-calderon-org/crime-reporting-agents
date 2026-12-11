"""The execution record and its cross-record consistency.

The record rejects evidence that contradicts itself: wrong runs, duplicate or
dangling references and impossible outcomes. It does not reject evidence that a
run departed from its authorized configuration; ``find_deviations`` reports
that.
"""

from dataclasses import dataclass

from ..agents import AgentFailure, AgentFailureCategory, AgentOutcome
from ..errors import (
    ErrorOrigin,
    ExecutionError,
    OperationKind,
    reject_sensitive_content,
    validate_error_causes,
)
from ..models import FinishReason, InferenceOutcome
from ..orchestration import (
    OrchestrationFailure,
    OrchestrationFailureCategory,
    OrchestrationOutcome,
)
from ._validation import (
    freeze_identifiers,
    freeze_instances,
    optional_identifier,
    optional_instance,
    require_instance,
    require_unique,
    same,
)
from .agents import AgentEvidence
from .artifacts import ArtifactReference
from .budgets import (
    KNOWN_MEASUREMENT_SCOPES,
    BudgetAssessment,
    assess_budget,
    in_accounting_scope,
)
from .configuration import AuthorizedConfiguration
from .context import ContextEvidence
from .enums import ConsumerRole, ExecutionOutcome, MeasurementCoverage, TotalBasis
from .identity import ExecutionIdentity
from .inference import InferenceEvidence
from .measurements import ObservedCount, ResourceEvidence, TokenTotal
from .orchestration import OrchestrationEvidence
from .sections import SectionEvidence
from .software import SoftwareProvenance

_INCOMPLETE_FINISH = (FinishReason.LENGTH, FinishReason.CONTENT_FILTER)
# The configuration contracts declare no model assignment for these roles.
_UNAUTHORIZABLE_ROLES = (ConsumerRole.INPUT_PROCESSING, ConsumerRole.CONVERSATION_HANDLING)


@dataclass(frozen=True)
class ExecutionRecord:
    """Everything supplied as evidence about one execution.

    It is data only: nothing is collected, emitted, stored or read back, and no
    evidence is created. Anything not known is absent. Passing validation does
    not show that every operation was recorded or that a value is true.

    Outcome rules:

    - ``SUCCESS``: a report reference; a successful report-generation inference
      that did not end at the token limit or through a content filter; every
      recorded agent succeeded, and a multi-agent run records at least one;
      section evidence for every required section type of the architecture, which
      must declare at least one; no error other than trace handling; no
      unsuccessful orchestration outcome. For a multi-agent run only sections of
      agent executions count. Completeness is structural, not quality.
    - ``PARTIAL``: an error, and some result: a report, section, artifact or
      successful inference.
    - ``FAILED``: an error. Results of earlier work may be present.
    - ``CANCELLED``: nothing further; it is not a failure.
    - ``CLARIFICATION_REQUIRED``: unresolved clarification references, no
      report, and no error other than trace handling.

    Attributes:
        identity: Which execution this is.
        configuration: Authorized configuration. ``None`` only for a failed or
            cancelled run that produced no inference, agent or orchestration
            evidence, such as one whose configuration was rejected.
        software: Software provenance.
        outcome: Overall technical outcome.
        resources: Resource evidence and coverage.
        inferences: Inference evidence, successful or not.
        agents: Agent evidence in execution order.
        orchestration: Orchestration evidence, if any.
        contexts: Context actually supplied.
        errors: Structured errors.
        artifacts: Generated artifact references.
        report_id: Report produced by the run, if any.
        sections: Evidence of the produced report sections.
        clarification_request_ids: Clarification requests left unresolved.
    """

    identity: ExecutionIdentity
    configuration: AuthorizedConfiguration | None
    software: SoftwareProvenance
    outcome: ExecutionOutcome
    resources: ResourceEvidence
    inferences: tuple[InferenceEvidence, ...] = ()
    agents: tuple[AgentEvidence, ...] = ()
    orchestration: OrchestrationEvidence | None = None
    contexts: tuple[ContextEvidence, ...] = ()
    errors: tuple[ExecutionError, ...] = ()
    artifacts: tuple[ArtifactReference, ...] = ()
    report_id: str | None = None
    clarification_request_ids: tuple[str, ...] = ()
    sections: tuple[SectionEvidence, ...] = ()

    def __post_init__(self) -> None:
        require_instance(self.identity, ExecutionIdentity, "identity")
        optional_instance(self.configuration, AuthorizedConfiguration, "configuration")
        require_instance(self.software, SoftwareProvenance, "software")
        require_instance(self.outcome, ExecutionOutcome, "outcome")
        require_instance(self.resources, ResourceEvidence, "resources")
        optional_instance(self.orchestration, OrchestrationEvidence, "orchestration")
        for name, cls in (
            ("inferences", InferenceEvidence),
            ("agents", AgentEvidence),
            ("contexts", ContextEvidence),
            ("errors", ExecutionError),
            ("artifacts", ArtifactReference),
            ("sections", SectionEvidence),
        ):
            object.__setattr__(self, name, freeze_instances(getattr(self, name), cls, name))
        optional_identifier(self.report_id, "report_id")
        object.__setattr__(
            self,
            "clarification_request_ids",
            freeze_identifiers(self.clarification_request_ids, "clarification_request_ids"),
        )

        self._check_runs_and_identifiers()
        self._check_configuration()
        self._check_inferences()
        self._check_agents()
        self._check_sections()
        self._check_orchestration()
        self._check_contexts()
        self._check_errors()
        self._check_artifacts()
        self._check_resources()
        self._check_outcome()
        reject_sensitive_content(self.clarification_request_ids, "clarification_request_ids")
        reject_sensitive_content(self.report_id, "report_id")

    # --- access ----------------------------------------------------------------------

    def inference(self, inference_request_id: str) -> InferenceEvidence | None:
        """The inference with ``inference_request_id``, or ``None``."""
        return next(
            (i for i in self.inferences if i.inference_request_id == inference_request_id), None
        )

    def agent(self, agent_request_id: str) -> AgentEvidence | None:
        """The agent execution with ``agent_request_id``, or ``None``."""
        return next((a for a in self.agents if a.agent_request_id == agent_request_id), None)

    def inference_calls(
        self, role: ConsumerRole | None = None, *, unsuccessful_only: bool = False
    ) -> ObservedCount:
        """Recorded inference calls, optionally by role or only unsuccessful ones."""
        coverage = self.resources.inference_coverage
        if coverage is MeasurementCoverage.UNAVAILABLE:
            return ObservedCount(None, coverage)
        count = sum(
            (role is None or item.role is role)
            and not (unsuccessful_only and item.outcome is InferenceOutcome.SUCCESS)
            for item in self.inferences
        )
        return ObservedCount(count, coverage)

    def agent_executions(self) -> ObservedCount:
        """Recorded agent executions, which are not inference calls."""
        coverage = self.resources.agent_coverage
        if coverage is MeasurementCoverage.UNAVAILABLE:
            return ObservedCount(None, coverage)
        return ObservedCount(len(self.agents), coverage)

    def budget_assessments(self) -> tuple[BudgetAssessment, ...]:
        """Each configured limit against the evidence; empty without a budget."""
        if self.configuration is None or self.configuration.budget is None:
            return ()
        return assess_budget(self.configuration.budget, self.resources, self.inferences)

    def unavailable_evidence(self) -> tuple[str, ...]:
        """Paths of evidence that is explicitly not known.

        ``.authorization`` marks input processing and conversation inferences:
        no authorized assignment exists to compare them with, so neither
        compliance nor a departure is established.
        """
        missing = [] if self.configuration is not None else ["configuration"]
        missing += [
            f"software.{name}"
            for name in ("software_version", "git_commit", "runtime_name", "runtime_version")
            if getattr(self.software, name) is None
        ]
        for name in ("inference_coverage", "agent_coverage"):
            if getattr(self.resources, name) is not MeasurementCoverage.COMPLETE:
                missing.append(f"resources.{name}")
        for name in ("execution_duration", "clarification_questions"):
            if getattr(self.resources, name) is None:
                missing.append(f"resources.{name}")
        auxiliary = _auxiliary_consumers(self.inferences)
        configuration = self.configuration
        declaration = None if configuration is None else configuration.architecture.context
        missing += [
            f"contexts.{item.context_id}.authorization"
            for item in self.contexts
            if item.consumer_id in auxiliary
            and (declaration is None or declaration.rule_for(item.consumer_id) is None)
        ]
        for item in self.inferences:
            prefix = f"inferences.{item.inference_request_id}"
            if item.effective_model is None:
                missing.append(f"{prefix}.effective_model")
            elif item.effective_model.revision is None:
                missing.append(f"{prefix}.effective_model.revision")
            if item.requested_model.revision is None:
                missing.append(f"{prefix}.requested_model.revision")
            if item.role in _UNAUTHORIZABLE_ROLES:
                missing.append(f"{prefix}.authorization")
            missing += [
                f"{prefix}.usage.{name}"
                for name in ("input_tokens", "output_tokens", "total_tokens", "duration")
                if getattr(item.usage, name) is None
            ]
        missing += [
            f"agents.{item.agent_request_id}.{name}"
            for item in self.agents
            for name in ("used_skills", "outcome")
            if getattr(item, name) is None
        ]
        return tuple(missing)

    # --- validation ------------------------------------------------------------------

    def _check_runs_and_identifiers(self) -> None:
        run_id = self.identity.run_id
        evidence = (*self.inferences, *self.agents, *self.contexts, *self.errors, *self.artifacts)
        evidence += self.sections
        if self.orchestration is not None:
            evidence += (self.orchestration,)
        for item in evidence:
            if item.run_id != run_id:
                raise ValueError(f"{type(item).__name__} belongs to another run")
        require_unique([i.inference_request_id for i in self.inferences], "inference identifiers")
        require_unique([a.agent_request_id for a in self.agents], "agent request identifiers")
        require_unique(
            [a.section_id for a in self.agents if a.section_id is not None], "section identifiers"
        )
        require_unique([s.section_id for s in self.sections], "section evidence identifiers")
        require_unique([c.context_id for c in self.contexts], "context identifiers")
        require_unique([a.artifact_id for a in self.artifacts], "artifact identifiers")
        require_unique([a.reference for a in self.artifacts], "artifact references")

    def _check_configuration(self) -> None:
        configuration = self.configuration
        if configuration is None:
            if self.outcome not in (ExecutionOutcome.FAILED, ExecutionOutcome.CANCELLED):
                raise ValueError(f"{self.outcome.value} requires the authorized configuration")
            if self.inferences or self.agents or self.orchestration is not None:
                raise ValueError("execution evidence requires the authorized configuration")
            return
        repetition, identity = configuration.repetition, self.identity
        if identity.is_experimental and repetition is not None:
            if identity.experiment_seed not in repetition.seeds:
                raise ValueError("experiment_seed is not a seed of the repetition policy")
            if identity.repetition_index >= repetition.repetitions_per_seed:
                raise ValueError("repetition_index exceeds repetitions_per_seed")

    def _check_inferences(self) -> None:
        configuration = self.configuration
        if configuration is None:
            return
        for item in self.inferences:
            declared = configuration.role_of(item.consumer_id)
            if declared is not None and declared is not item.role:
                raise ValueError(
                    f"inference {item.inference_request_id!r} attributes the role "
                    f"{item.role.value} to a {declared.value} consumer"
                )
            catalog = configuration.model_catalog
            if item.model_alias is not None and catalog is not None:
                entry = catalog.entry(item.model_alias)
                if entry is None or entry.model != item.requested_model:
                    raise ValueError(
                        f"model_alias {item.model_alias!r} does not name the requested model"
                    )

    def _check_agents(self) -> None:
        claimed: list[str] = []
        for agent in self.agents:
            name = f"agent execution {agent.agent_request_id!r}"
            for request_id in agent.inference_request_ids:
                inference = self.inference(request_id)
                if inference is None:
                    raise ValueError(f"{name} names the unknown inference {request_id!r}")
                if (inference.consumer_id, inference.role) != (
                    agent.agent_id,
                    ConsumerRole.REPORT_GENERATION,
                ):
                    raise ValueError(f"{name} names the inference of another consumer")
                if agent.outcome is AgentOutcome.SUCCESS and (
                    inference.outcome is not InferenceOutcome.SUCCESS
                    or inference.finish_reason in _INCOMPLETE_FINISH
                ):
                    raise ValueError(f"{name} succeeded on an unsuccessful or cut-off inference")
                claimed.append(request_id)
            if agent.outcome in (AgentOutcome.SUCCESS, AgentOutcome.PARTIAL) and not any(
                self.inference(i).outcome is InferenceOutcome.SUCCESS
                for i in agent.inference_request_ids
            ):
                raise ValueError(f"{name} has a result without a successful inference")
            explained = any(
                (e.operation_kind, e.operation_id)
                == (OperationKind.AGENT_EXECUTION, agent.agent_request_id)
                and e.origin is not ErrorOrigin.TRACE_HANDLING
                for e in self.errors
            )
            if agent.outcome in (AgentOutcome.PARTIAL, AgentOutcome.FAILED) and not explained:
                raise ValueError(f"{name} is {agent.outcome.value} without an attributed error")
        require_unique(claimed, "inferences claimed by agent executions")

    def _check_sections(self) -> None:
        claimed = {i for agent in self.agents for i in agent.inference_request_ids}
        agent_sections = {a.section_id for a in self.agents} - {None}
        for section in self.sections:
            name = f"section {section.section_id!r}"
            for request_id in section.inference_request_ids:
                inference = self.inference(request_id)
                if inference is None:
                    raise ValueError(f"{name} names the unknown inference {request_id!r}")
                if (
                    inference.role is not ConsumerRole.REPORT_GENERATION
                    or inference.outcome is not InferenceOutcome.SUCCESS
                ):
                    raise ValueError(f"{name} needs successful report-generation inferences")
            if section.agent_request_id is None:
                if section.section_id in agent_sections or claimed & set(
                    section.inference_request_ids
                ):
                    raise ValueError(f"{name} belongs to an agent execution it does not name")
                continue
            agent = self.agent(section.agent_request_id)
            if agent is None:
                raise ValueError(f"{name} names an unknown agent execution")
            if agent.outcome not in (AgentOutcome.SUCCESS, AgentOutcome.PARTIAL):
                raise ValueError(f"{name} comes from an agent execution without a usable result")
            if section.section_id != agent.section_id:
                raise ValueError(f"{name} is not the section of its agent execution")
            if not set(section.inference_request_ids) <= set(agent.inference_request_ids):
                raise ValueError(f"{name} names inferences of another execution")

    def _missing_section_types(self) -> list[str]:
        """Required types without a section from a completed generation."""
        architecture = self.configuration.architecture
        completed = {
            i.inference_request_id
            for i in self.inferences
            if i.finish_reason not in _INCOMPLETE_FINISH
        }
        produced = {
            s.section_type
            for s in self.sections
            if completed >= set(s.inference_request_ids)
            and (architecture.is_monolithic or s.agent_request_id is not None)
        }
        return [t for t in architecture.required_section_types if t not in produced]

    def _check_orchestration(self) -> None:
        orchestration = self.orchestration
        decisions = () if orchestration is None else orchestration.decisions
        steps = {d.step_id: d for d in decisions if d.step is not None}
        for agent in self.agents:
            if agent.step_id is None:
                continue
            decision = steps.get(agent.step_id)
            if decision is None:
                raise ValueError(f"step {agent.step_id!r} has no recorded execution decision")
            if decision.agent_id != agent.agent_id:
                raise ValueError(f"step {agent.step_id!r} was decided for another agent")
        require_unique(
            [a.step_id for a in self.agents if a.step_id is not None], "executed step identifiers"
        )
        if orchestration is None:
            return
        for decision in decisions:
            request_id = decision.inference_request_id
            if request_id is None:
                continue
            inference = self.inference(request_id)
            if inference is None or (inference.consumer_id, inference.role) != (
                orchestration.orchestrator.orchestrator_id,
                ConsumerRole.COORDINATION,
            ):
                raise ValueError(
                    f"decision {decision.decision_id!r} must name a recorded coordination "
                    "inference of its orchestrator"
                )
        if orchestration.outcome in (OrchestrationOutcome.PARTIAL, OrchestrationOutcome.FAILED):
            if not self.errors:
                raise ValueError("an unsuccessful orchestration requires a recorded error")

    def _check_contexts(self) -> None:
        produced_before: dict[str, set[str]] = {}
        sections: set[str] = set()
        for agent in self.agents:
            produced_before[agent.agent_request_id] = set(sections)
            if agent.section_id is not None:
                sections.add(agent.section_id)
        for context in self.contexts:
            name = f"context {context.context_id!r}"
            if context.case_id != self.identity.case_id:
                raise ValueError(f"{name} belongs to another case")
            available = sections
            if context.agent_request_id is not None:
                agent = self.agent(context.agent_request_id)
                if agent is None or agent.agent_id != context.consumer_id:
                    raise ValueError(f"{name} does not match an execution of its consumer")
                available = produced_before[context.agent_request_id]
            unknown = [s for s in context.previous_section_ids if s not in available]
            if unknown:
                raise ValueError(f"{name} names sections not produced earlier in this run")
        require_unique(
            [c.agent_request_id for c in self.contexts if c.agent_request_id is not None],
            "contexts per agent execution",
        )

    def _check_errors(self) -> None:
        validate_error_causes(self.errors)
        decisions = (
            set()
            if self.orchestration is None
            else {d.decision_id for d in self.orchestration.decisions}
        )
        for error in self.errors:
            name = f"error {error.error_id!r}"
            kind, target = error.operation_kind, error.operation_id
            if kind is OperationKind.INFERENCE:
                inference = self.inference(target)
                if inference is None:
                    raise ValueError(f"{name} names the unknown inference {target!r}")
                if error.origin is ErrorOrigin.MODEL_INFERENCE:
                    if inference.outcome is InferenceOutcome.SUCCESS:
                        raise ValueError(f"{name} attributes a failure to a successful inference")
                    if error.component_failure is not None and not same(
                        error.component_failure, inference.failure
                    ):
                        raise ValueError(f"{name} differs from the failure of its inference")
            elif kind is OperationKind.AGENT_EXECUTION:
                agent = self.agent(target)
                if agent is None:
                    raise ValueError(f"{name} names the unknown agent execution {target!r}")
                if (
                    agent.outcome is AgentOutcome.SUCCESS
                    and error.origin is not ErrorOrigin.TRACE_HANDLING
                ):
                    raise ValueError(f"{name} attributes a failure to a successful execution")
            elif kind is OperationKind.ORCHESTRATION_DECISION and target not in decisions:
                raise ValueError(f"{name} names the unknown decision {target!r}")
            if isinstance(error.component_failure, AgentFailure):
                agent = self.agent(target) if kind is OperationKind.AGENT_EXECUTION else None
                self._check_agent_failure(name, error.component_failure, agent)
            elif isinstance(error.component_failure, OrchestrationFailure):
                self._check_orchestration_failure(name, error, decisions)

    def _check_agent_failure(
        self, name: str, failure: AgentFailure, agent: AgentEvidence | None
    ) -> None:
        """Check an agent failure against the execution it targets, if it targets one."""
        if failure.inference_request_id is None:
            return
        inference = self.inference(failure.inference_request_id)
        if inference is None:
            raise ValueError(f"{name} names the unknown inference of an agent failure")
        if agent is not None:
            if inference.consumer_id != agent.agent_id:
                raise ValueError(f"{name} names the inference of another consumer")
            if failure.inference_request_id not in agent.inference_request_ids:
                raise ValueError(f"{name} names the inference of another execution")
        if failure.category is AgentFailureCategory.MODEL_FAILURE and not same(
            failure.inference_failure, inference.failure
        ):
            raise ValueError(f"{name} differs from the failure of its inference")

    def _check_orchestration_failure(
        self, name: str, error: ExecutionError, decisions: set[str]
    ) -> None:
        failure = error.component_failure
        if failure.decision_id is not None:
            if failure.decision_id not in decisions:
                raise ValueError(f"{name} names the unknown decision {failure.decision_id!r}")
            if error.operation_id not in (None, failure.decision_id):
                raise ValueError(f"{name} and its failure name different decisions")
        if failure.agent_request_id is not None:
            agent = self.agent(failure.agent_request_id)
            if agent is None:
                raise ValueError(f"{name} names the unknown agent request")
            if (
                failure.category is OrchestrationFailureCategory.AGENT_FAILURE
                and agent.outcome is AgentOutcome.SUCCESS
            ):
                raise ValueError(f"{name} attributes a failure to a successful execution")
            if failure.agent_failure is not None:
                self._check_agent_failure(name, failure.agent_failure, agent)
        if failure.inference_request_id is not None:
            inference = self.inference(failure.inference_request_id)
            if inference is None:
                raise ValueError(f"{name} names the unknown inference")
            if inference.role is not ConsumerRole.COORDINATION or (
                self.orchestration is not None
                and inference.consumer_id != self.orchestration.orchestrator.orchestrator_id
            ):
                raise ValueError(f"{name} must name a coordination inference of its orchestrator")
            if failure.category is OrchestrationFailureCategory.MODEL_FAILURE and not same(
                failure.inference_failure, inference.failure
            ):
                raise ValueError(f"{name} differs from the failure of its inference")

    def _check_artifacts(self) -> None:
        sections = {a.section_id for a in self.agents} - {None}
        sections |= {s.section_id for s in self.sections}
        reports = {a.report_id for a in self.artifacts} | {self.report_id}
        if len(reports - {None}) > 1:
            raise ValueError("an artifact belongs to another report")
        for artifact in self.artifacts:
            if artifact.section_id is not None and (self.agents or self.sections):
                if artifact.section_id not in sections:
                    raise ValueError(
                        f"artifact {artifact.artifact_id!r} names an unrecorded section"
                    )

    def _check_resources(self) -> None:
        resources = self.resources
        for coverage, recorded, label in (
            (resources.inference_coverage, self.inferences, "inference"),
            (resources.agent_coverage, self.agents, "agent"),
        ):
            if coverage is MeasurementCoverage.UNAVAILABLE and recorded:
                raise ValueError(f"{label} coverage cannot be unavailable with {label} evidence")
        for total in resources.token_totals:
            self._check_total(total)
        _check_comparable_totals(resources.token_totals)

    def _check_total(self, total: TokenTotal) -> None:
        """Compare one total with the recorded calls of exactly its accounting scope."""
        name = f"{total.dimension.value} total"
        recorded_all = self.resources.inference_coverage is MeasurementCoverage.COMPLETE
        in_scope = [
            i
            for i in self.inferences
            if in_accounting_scope(i, total.roles, total.includes_unsuccessful)
        ]
        if total.calls_in_scope is not None and total.calls_in_scope < len(in_scope):
            raise ValueError(f"{name} claims fewer calls in scope than are recorded")
        if recorded_all and any(
            calls is not None and calls > len(in_scope)
            for calls in (total.calls_observed, total.calls_in_scope)
        ):
            raise ValueError(f"{name} claims more calls than the complete record holds")
        if total.coverage is MeasurementCoverage.UNAVAILABLE:
            return
        if (
            total.basis is TotalBasis.INDEPENDENT
            and recorded_all
            and not in_scope
            and total.count > 0
        ):
            raise ValueError(f"{name} contradicts a complete record with no call in scope")
        contributing = [
            measurement.count
            for i in in_scope
            if (measurement := getattr(i.usage, total.dimension.value)) is not None
            and (measurement.source, measurement.scope)
            == (total.source, total.measurement_scope)
        ]
        all_measured = recorded_all and len(contributing) == len(in_scope)
        if total.basis is TotalBasis.PER_CALL:
            if total.calls_observed != len(contributing) or total.count != sum(contributing):
                raise ValueError(f"{name} does not match the recorded measurements")
            if total.coverage is MeasurementCoverage.COMPLETE and not all_measured:
                raise ValueError(f"{name} is not complete: calls or measurements are missing")
        elif total.coverage is MeasurementCoverage.COMPLETE:
            # An independent total of the whole scope contains every recorded call.
            if total.count < sum(contributing) or (
                all_measured and total.count != sum(contributing)
            ):
                raise ValueError(f"{name} contradicts the recorded measurements")

    def _check_outcome(self) -> None:
        outcome = self.outcome
        failures = [e for e in self.errors if e.origin is not ErrorOrigin.TRACE_HANDLING]
        orchestrated = None if self.orchestration is None else self.orchestration.outcome
        successful = [i for i in self.inferences if i.outcome is InferenceOutcome.SUCCESS]
        if outcome is ExecutionOutcome.SUCCESS:
            if self.report_id is None:
                raise ValueError("success requires a report reference")
            if not any(
                i.role is ConsumerRole.REPORT_GENERATION
                and i.finish_reason not in _INCOMPLETE_FINISH
                for i in successful
            ):
                raise ValueError("success requires a completed report-generation inference")
            if any(a.outcome is not AgentOutcome.SUCCESS for a in self.agents):
                raise ValueError("success requires every recorded agent to succeed")
            if not self.configuration.architecture.is_monolithic and not self.agents:
                raise ValueError("a successful multi-agent run records its agent executions")
            if not self.configuration.architecture.required_section_types:
                raise ValueError("success requires declared required section types")
            if missing := self._missing_section_types():
                raise ValueError(f"success lacks the required section types {missing}")
            if failures:
                raise ValueError("success must not carry errors")
            if orchestrated not in (None, OrchestrationOutcome.SUCCESS):
                raise ValueError("success contradicts the orchestration outcome")
        elif outcome is ExecutionOutcome.CLARIFICATION_REQUIRED:
            if not self.clarification_request_ids:
                raise ValueError("clarification_required needs unresolved clarification requests")
            if self.report_id is not None or failures:
                raise ValueError("clarification_required permits no report and no error")
            if orchestrated not in (None, OrchestrationOutcome.CLARIFICATION_REQUIRED):
                raise ValueError("clarification_required contradicts the orchestration outcome")
        elif outcome in (ExecutionOutcome.PARTIAL, ExecutionOutcome.FAILED):
            if not self.errors:
                raise ValueError(f"{outcome.value} requires a structured error")
            has_result = (
                self.report_id is not None
                or successful
                or self.artifacts
                or self.sections
                or any(a.section_id is not None for a in self.agents)
            )
            if outcome is ExecutionOutcome.PARTIAL and not has_result:
                raise ValueError("partial requires an available result")


def _auxiliary_consumers(inferences: tuple[InferenceEvidence, ...]) -> set[str]:
    """Consumers observed only in roles that no configuration can authorize."""
    auxiliary = {i.consumer_id for i in inferences if i.role in _UNAUTHORIZABLE_ROLES}
    return auxiliary - {i.consumer_id for i in inferences if i.role not in _UNAUTHORIZABLE_ROLES}


def _check_comparable_totals(totals: tuple[TokenTotal, ...]) -> None:
    """A part cannot exceed a complete total that demonstrably contains it.

    Totals of one dimension and provenance are compared when their accounting
    scopes are identical or, for a known measurement scope, when the complete one
    covers every role and kind of call of the other. Nothing is added up.
    """
    for whole in totals:
        if whole.coverage is not MeasurementCoverage.COMPLETE:
            continue
        for part in totals:
            if part.count is None or part.count <= whole.count:
                continue
            if (part.dimension, part.source, part.measurement_scope) != (
                whole.dimension,
                whole.source,
                whole.measurement_scope,
            ):
                continue
            roles, covered = set(part.roles), set(whole.roles)
            if roles == covered and part.includes_unsuccessful == whole.includes_unsuccessful:
                raise ValueError("a partial total exceeds the complete total of its scope")
            if (
                whole.measurement_scope in KNOWN_MEASUREMENT_SCOPES
                and roles <= covered
                and part.includes_unsuccessful <= whole.includes_unsuccessful
            ):
                raise ValueError("a contained total exceeds the complete total of a broader scope")
