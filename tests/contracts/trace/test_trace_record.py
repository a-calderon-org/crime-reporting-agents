"""Outcomes, errors across components, artifacts, security and immutability."""

from dataclasses import FrozenInstanceError, replace

import pytest
from synthetic_trace import (
    RUN,
    TIMEOUT,
    agent,
    agent_error,
    authorized,
    context,
    decision,
    equivalent_budget,
    error,
    failed,
    inference,
    monolithic_record,
    multi_agent,
    orchestration,
    record,
    resources,
    section,
)
from synthetic_configuration import agent_assignment, conversation, limits, policy

from src.contracts.agents import AgentFailure, AgentFailureCategory, AgentOutcome
from src.contracts.configuration import ResourceDimension
from src.contracts.errors import ErrorOrigin, OperationKind
from src.contracts.models import (
    FinishReason,
    InferenceOutcome,
    InferenceParameters,
    ModelReference,
)
from src.contracts.orchestration import (
    AgentDependency,
    ClarificationPolicy,
    DependencyCondition,
    FailurePropagationPolicy,
    OrchestrationFailure,
    OrchestrationFailureCategory,
    OrchestrationOutcome,
    OrderingConstraint,
)
from src.contracts.trace import (
    ArtifactFormat,
    ArtifactReference,
    ConsumerRole,
    DeviationCode,
    ExecutionOutcome,
    MeasurementCoverage,
    find_deviations,
    validate_execution_record,
)
from src.domain import (
    ClarificationRequest,
    ClarificationStatus,
    ConversationStage,
    ConversationState,
)


def artifact(artifact_id="artifact-1", format=ArtifactFormat.PDF, **changes):
    values = {
        "artifact_id": artifact_id,
        "run_id": RUN,
        "format": format,
        "reference": f"report.{format.value}",
    }
    return ArtifactReference(**{**values, **changes})


def export_error():
    return error(
        origin=ErrorOrigin.DOCUMENT_EXPORT,
        operation_kind=OperationKind.EXPORT,
        operation_id="export-1",
    )


def test_success_requires_evidence_and_makes_no_quality_claim():
    subject = record()
    assert subject.outcome is ExecutionOutcome.SUCCESS and subject.artifacts == ()
    assert not hasattr(subject, "quality")
    for changes, message in (
        ({"report_id": None}, "report reference"),
        ({"inferences": (), "agents": ()}, "completed report-generation inference"),
        ({"agents": ()}, "records its agent executions"),
        ({"errors": (error(),)}, "must not carry errors"),
        (
            {"orchestration": orchestration(outcome=OrchestrationOutcome.PARTIAL),
             "errors": (error(origin=ErrorOrigin.TRACE_HANDLING),)},
            "contradicts the orchestration outcome",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            record(**changes)
    with pytest.raises(ValueError, match="completed report-generation inference"):
        monolithic_record(
            inferences=(
                inference(
                    consumer_id="monolithic_generator", finish_reason=FinishReason.LENGTH
                ),
            )
        )


def test_a_trace_handling_error_does_not_undo_success():
    assert record(errors=(error(origin=ErrorOrigin.TRACE_HANDLING),))


def test_a_recovered_attempt_stays_visible_in_a_successful_run():
    attempt = inference("inf-0", outcome=InferenceOutcome.FAILED)
    subject = record(inferences=(attempt, inference()))
    assert subject.inference_calls(unsuccessful_only=True).value == 1


@pytest.mark.parametrize(
    "origin",
    [ErrorOrigin.CONFIGURATION, ErrorOrigin.INPUT_PROCESSING, ErrorOrigin.UNKNOWN],
)
def test_failure_before_inference_needs_no_inference_or_artifact(origin):
    subject = failed(errors=(error(origin=origin),))
    assert subject.inferences == () and subject.artifacts == ()


def test_failure_after_successful_generation_is_representable():
    for outcome in (ExecutionOutcome.FAILED, ExecutionOutcome.PARTIAL):
        subject = record(outcome=outcome, errors=(export_error(),))
        assert subject.agents[0].outcome is AgentOutcome.SUCCESS
        assert subject.report_id == "report-1" and subject.artifacts == ()


def test_unsuccessful_inference_failure_is_attributed_to_its_operation():
    attributed = error(
        origin=ErrorOrigin.MODEL_INFERENCE,
        operation_kind=OperationKind.INFERENCE,
        operation_id="inf-1",
        code="timeout",
        component_failure=TIMEOUT,
    )
    broken = inference(outcome=InferenceOutcome.FAILED)
    assert failed(inferences=(broken,), errors=(attributed,))
    with pytest.raises(ValueError, match="successful inference"):
        failed(inferences=(inference(),), errors=(attributed,))
    other = replace(TIMEOUT, description="Different synthetic timeout.")
    with pytest.raises(ValueError, match="differs from the failure"):
        failed(inferences=(broken,), errors=(replace(attributed, component_failure=other),))


def test_dangling_and_cyclic_causes_are_rejected_in_a_record():
    with pytest.raises(ValueError, match="unknown cause"):
        failed(errors=(error(cause_ids=("missing",)),))
    with pytest.raises(ValueError, match="cyclic"):
        failed(errors=(error("a", cause_ids=("b",)), error("b", cause_ids=("a",))))


def test_partial_failed_and_cancelled_are_distinct():
    partial = record(
        outcome=ExecutionOutcome.PARTIAL,
        agents=(agent(outcome=AgentOutcome.PARTIAL),),
        errors=(agent_error(),),
    )
    assert partial.agents[0].section_id == "section-1"
    with pytest.raises(ValueError, match="partial requires an available result"):
        failed(outcome=ExecutionOutcome.PARTIAL)
    for outcome in (ExecutionOutcome.PARTIAL, ExecutionOutcome.FAILED):
        with pytest.raises(ValueError, match="requires a structured error"):
            record(outcome=outcome)
    cancelled = failed(outcome=ExecutionOutcome.CANCELLED, errors=())
    assert cancelled.errors == ()


def test_clarification_required_keeps_unresolved_references():
    waiting = failed(
        outcome=ExecutionOutcome.CLARIFICATION_REQUIRED,
        errors=(),
        clarification_request_ids=["clar-1"],
    )
    request = ClarificationRequest(
        "clar-1", "case-1", ("fact-1",), "Synthetic question?", ClarificationStatus.OPEN
    )
    state = ConversationState(
        "conversation-1", "case-1", 1, ConversationStage.CLARIFYING, (), (request,)
    )
    validate_execution_record(waiting, conversation_states=(state,))
    closed = replace(
        state, clarification_requests=(replace(request, status=ClarificationStatus.UNRESOLVED),)
    )
    with pytest.raises(ValueError, match="not open"):
        validate_execution_record(waiting, conversation_states=(closed,))
    for changes, message in (
        ({"clarification_request_ids": ()}, "needs unresolved"),
        ({"errors": (error(),)}, "no report and no error"),
        ({"report_id": "report-1"}, "no report and no error"),
    ):
        with pytest.raises(ValueError, match=message):
            replace(waiting, **changes)


def test_artifacts_of_multiple_formats_belong_to_the_run():
    produced = tuple(artifact(f"artifact-{f.value}", f) for f in ArtifactFormat)
    assert record(artifacts=produced).artifacts == produced
    partial = record(
        outcome=ExecutionOutcome.PARTIAL,
        errors=(export_error(),),
        artifacts=(artifact(report_id="report-1", section_id="section-1"),),
    )
    assert len(partial.artifacts) == 1
    assert failed().artifacts == ()


@pytest.mark.parametrize(
    "artifacts, message",
    [
        ((artifact(run_id="run-2"),), "another run"),
        ((artifact(), artifact(format=ArtifactFormat.DOCX)), "duplicate"),
        ((artifact(), artifact("artifact-2")), "duplicate"),
        ((artifact(report_id="report-2"),), "another report"),
        ((artifact(section_id="section-9"),), "unrecorded section"),
    ],
)
def test_contradictory_artifact_references_are_rejected(artifacts, message):
    with pytest.raises(ValueError, match=message):
        record(artifacts=artifacts)


@pytest.mark.parametrize(
    "changes",
    [
        {"reference": "/var/results/report.pdf"},
        {"reference": "../report.pdf"},
        {"reference": "https://example.invalid/report.pdf"},
        {"reference": "report.pdf?sig=abc"},
        {"reference": "C:\\results\\report.pdf"},
        {"reference": "sk-" + "a" * 24},
        {"digest": "not-a-digest"},
    ],
)
def test_unsafe_artifact_references_are_rejected(changes):
    with pytest.raises(ValueError):
        artifact(**changes)


def test_a_supplied_digest_is_kept_as_given():
    assert artifact(digest="sha256:" + "0" * 64).digest.startswith("sha256:")


def test_secrets_in_nested_metadata_are_rejected():
    secret = "hf_" + "a" * 30
    for build in (
        lambda: inference(parameters=InferenceParameters(provider_options={"note": secret})),
        lambda: inference(
            outcome=InferenceOutcome.FAILED, failure=replace(TIMEOUT, description=secret)
        ),
        lambda: context(fact_ids=(secret,)),
        lambda: agent(section_id=secret),
        lambda: authorized(
            multi_agent(
                agent_assignments=tuple(
                    agent_assignment(a, instructions=f"Use {secret}")
                    for a in ("introduction", "development", "conclusion")
                )
            )
        ),
        lambda: failed(clarification_request_ids=(secret,)),
    ):
        with pytest.raises(ValueError, match="credentials"):
            build()


def test_uncontrolled_payloads_are_not_accepted():
    with pytest.raises(TypeError):
        failed(errors=(RuntimeError("synthetic"),))
    with pytest.raises(TypeError):
        failed(inferences=({"prompt": "synthetic"},))
    with pytest.raises(TypeError):
        record(metadata={})


def test_records_and_nested_collections_are_immutable():
    subject = record(contexts=[context()], inferences=[inference()])
    with pytest.raises(FrozenInstanceError):
        subject.outcome = ExecutionOutcome.FAILED
    with pytest.raises(FrozenInstanceError):
        subject.inferences[0].consumer_id = "other"
    with pytest.raises(FrozenInstanceError):
        subject.contexts[0].fact_ids = ()
    for value in (subject.inferences, subject.contexts, subject.agents[0].used_skills):
        assert isinstance(value, tuple)


def test_success_requires_every_required_section_type():
    required = ("introduction", "development", "conclusion")
    held = authorized(multi_agent(required_section_types=required))
    with pytest.raises(ValueError, match="required section"):
        record(configuration=held)


TYPES = ("introduction", "development", "conclusion")


def three_agent_run(**changes):
    values = {
        "configuration": authorized(multi_agent(required_section_types=TYPES)),
        "inferences": tuple(inference(f"inf-{n}", t) for n, t in enumerate(TYPES, start=1)),
        "agents": tuple(agent(t, n) for n, t in enumerate(TYPES, start=1)),
    }
    return record(**{**values, **changes})


def test_complete_multi_agent_and_monolithic_reports_succeed():
    multi = three_agent_run()
    assert [s.section_type for s in multi.sections] == list(TYPES)
    single = monolithic_record()
    assert single.agents == () and len(single.inferences) == 1
    assert {s.section_type for s in single.sections} == set(TYPES)
    assert not any(hasattr(s, name) for s in single.sections for name in ("content", "quality"))


def test_missing_required_types_prevent_success():
    complete = three_agent_run()
    for sections in ((), complete.sections[:2]):
        with pytest.raises(ValueError, match="lacks the required section types"):
            replace(complete, sections=sections)
    single = monolithic_record()
    for sections in ((), single.sections[1:]):
        with pytest.raises(ValueError, match="lacks the required section types"):
            replace(single, sections=sections)


def test_success_needs_a_declared_report_structure():
    with pytest.raises(ValueError, match="declared required section types"):
        record(configuration=authorized(multi_agent(required_section_types=())))


def test_a_multi_agent_section_must_come_from_an_agent_execution():
    unattributed = section("loose", agent_request_id=None, inference_request_ids=("inf-2",))
    with pytest.raises(ValueError, match="lacks the required section types"):
        record(
            inferences=(inference(), inference("inf-2")),
            sections=(unattributed,),
        )


def test_a_cut_off_generation_does_not_complete_a_section():
    single = monolithic_record()
    cut = inference("inf-cut", "monolithic_generator", finish_reason=FinishReason.LENGTH)
    truncated = replace(single.sections[0], inference_request_ids=("inf-cut",))
    with pytest.raises(ValueError, match="lacks the required section types"):
        replace(
            single,
            inferences=(*single.inferences, cut),
            sections=(truncated, *single.sections[1:]),
        )


def test_duplicate_section_identities_cannot_fabricate_completeness():
    single = monolithic_record()
    first = single.sections[0]
    copies = tuple(replace(first, section_type=name) for name in TYPES)
    with pytest.raises(ValueError, match="duplicate"):
        replace(single, sections=copies)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"run_id": "run-2"}, "another run"),
        ({"inference_request_ids": ("missing",)}, "unknown inference"),
        ({"agent_request_id": "missing"}, "unknown agent execution"),
        ({"agent_request_id": None}, "does not name"),
        ({"section_id": "section-9"}, "not the section of its agent"),
        ({"inference_request_ids": ("inf-2",)}, "another execution"),
    ],
)
def test_invalid_section_references_are_rejected(changes, message):
    with pytest.raises(ValueError, match=message):
        record(inferences=(inference(), inference("inf-2")), sections=(section(**changes),))


def test_failed_generation_cannot_establish_a_section():
    with pytest.raises(ValueError, match="successful report-generation"):
        failed(
            inferences=(inference(outcome=InferenceOutcome.FAILED),),
            sections=(section(agent_request_id=None),),
        )
    for outcome in (None, AgentOutcome.FAILED):
        with pytest.raises(ValueError, match="without a usable result"):
            failed(
                inferences=(inference(),),
                agents=(agent(outcome=outcome, section_id=None),),
                errors=(agent_error(),),
                sections=(section(),),
            )
    with pytest.raises(ValueError, match="names the inference it came from"):
        section(inference_request_ids=())


@pytest.mark.parametrize(
    "outcome", [ExecutionOutcome.PARTIAL, ExecutionOutcome.FAILED, ExecutionOutcome.CANCELLED]
)
def test_incomplete_reports_stay_representable(outcome):
    complete = three_agent_run()
    incomplete = replace(
        complete, outcome=outcome, sections=complete.sections[:1], errors=(export_error(),)
    )
    assert len(incomplete.sections) == 1


def test_a_complete_report_with_deviations_is_still_traceable_as_success():
    held = authorized(
        multi_agent(required_section_types=TYPES),
        budget=equivalent_budget(
            matched_dimensions=(ResourceDimension.TOTAL_INFERENCE_CALLS,),
            limits=limits(calls=2),
        ),
    )
    effective = ModelReference("synthetic", "model-other")
    calls = tuple(
        inference(f"inf-{n}", t, effective_model=effective) for n, t in enumerate(TYPES, start=1)
    )
    subject = three_agent_run(configuration=held, inferences=calls)
    assert subject.outcome is ExecutionOutcome.SUCCESS
    assert {d.code for d in find_deviations(subject)} >= {
        DeviationCode.BUDGET_EXCEEDED,
        DeviationCode.EFFECTIVE_MODEL_DIFFERS,
    }
    assert DeviationCode.SECTION_TYPE_DIFFERS not in {d.code for d in find_deviations(record())}
    swapped = three_agent_run()
    relabelled = (
        replace(swapped.sections[0], section_type="development"),
        replace(swapped.sections[1], section_type="introduction"),
        swapped.sections[2],
    )
    found = {d.code for d in find_deviations(replace(swapped, sections=relabelled))}
    assert DeviationCode.SECTION_TYPE_DIFFERS in found


INTRODUCTION_FIRST = OrderingConstraint("introduction", "development")


def ordered_run(order, **changes):
    """Agents executed in ``order``, with decisions recorded in the same order."""
    held = authorized(
        multi_agent(execution_policy=policy(ordering_constraints=(INTRODUCTION_FIRST,)))
    )
    values = {
        "configuration": held,
        "inferences": tuple(inference(f"inf-{n}", a) for n, a in enumerate(order, start=1)),
        "agents": tuple(agent(a, n, step_id=f"step-{n}") for n, a in enumerate(order, start=1)),
        "orchestration": orchestration(
            *(decision(n, a) for n, a in enumerate(order, start=1))
        ),
    }
    return record(**{**values, **changes})


def order_deviations(subject):
    return [
        d for d in find_deviations(subject) if d.code is DeviationCode.EXECUTION_ORDER_DIFFERS
    ]


def test_an_execution_order_forbidden_by_the_policy_is_a_deviation():
    reversed_run = ordered_run(("development", "introduction"))
    assert reversed_run.outcome is ExecutionOutcome.SUCCESS
    assert len(order_deviations(reversed_run)) == 1
    unobserved = replace(
        reversed_run,
        orchestration=None,
        agents=tuple(replace(a, step_id=None) for a in reversed_run.agents),
    )
    assert len(order_deviations(unobserved)) == 1


def test_permitted_or_unshown_orders_are_not_deviations():
    assert order_deviations(ordered_run(("introduction", "development"))) == []
    alone = ordered_run(
        ("development",),
        outcome=ExecutionOutcome.FAILED,
        errors=(error(),),
    )
    assert order_deviations(alone) == []


def coordination_failure(consumer_id="orchestrator", role=ConsumerRole.COORDINATION, **changes):
    call = inference("inf-1", consumer_id, InferenceOutcome.FAILED, role)
    failure = OrchestrationFailure(
        OrchestrationFailureCategory.MODEL_FAILURE,
        "Synthetic.",
        inference_failure=TIMEOUT,
        inference_request_id="inf-1",
    )
    reported = error(
        origin=ErrorOrigin.ORCHESTRATION, code="model_failure", component_failure=failure
    )
    return failed(inferences=(call,), errors=(reported,), **changes)


def test_orchestration_failures_name_coordination_inferences_only():
    assert coordination_failure()
    assert coordination_failure(orchestration=orchestration(outcome=None))
    with pytest.raises(ValueError, match="coordination inference"):
        coordination_failure("introduction", ConsumerRole.REPORT_GENERATION)


def test_orchestration_failures_name_the_recorded_orchestrator():
    with pytest.raises(ValueError, match="coordination inference"):
        coordination_failure("another-orchestrator", orchestration=orchestration(outcome=None))


def two_attempts(errors):
    broken = {"outcome": AgentOutcome.FAILED, "section_id": None}
    return failed(
        inferences=tuple(
            inference(f"inf-{n}", outcome=InferenceOutcome.FAILED) for n in (1, 2)
        ),
        agents=(agent(number=1, **broken), agent(number=2, **broken)),
        errors=errors,
    )


def model_failure(inference_id):
    return AgentFailure(
        AgentFailureCategory.MODEL_FAILURE,
        "Synthetic.",
        inference_failure=TIMEOUT,
        inference_request_id=inference_id,
    )


def attempt_error(number, inference_id):
    return agent_error(
        number, code="model_failure", component_failure=model_failure(inference_id)
    )


def test_agent_failures_are_bound_to_their_own_execution():
    subject = two_attempts((attempt_error(1, "inf-1"), attempt_error(2, "inf-2")))
    assert [a.agent_request_id for a in subject.agents] == ["agent-request-1", "agent-request-2"]
    with pytest.raises(ValueError, match="another execution"):
        two_attempts((attempt_error(1, "inf-1"), attempt_error(2, "inf-1")))


def test_agent_failures_reported_by_the_orchestrator_are_bound_too():
    wrapped = OrchestrationFailure(
        OrchestrationFailureCategory.AGENT_FAILURE,
        "Synthetic.",
        agent_request_id="agent-request-2",
        agent_failure=model_failure("inf-1"),
    )
    reported = error(
        origin=ErrorOrigin.ORCHESTRATION, code="agent_failure", component_failure=wrapped
    )
    with pytest.raises(ValueError, match="another execution"):
        two_attempts((attempt_error(1, "inf-1"), attempt_error(2, "inf-2"), reported))


DEPENDENCY = "agent_dependency_violated"
FAIL_FAST = "fail_fast_violated"
OK, PART, BAD = AgentOutcome.SUCCESS, AgentOutcome.PARTIAL, AgentOutcome.FAILED


def governed_run(
    *executions,
    condition=None,
    failure_policy=FailurePropagationPolicy.FAIL_FAST,
    coverage=MeasurementCoverage.COMPLETE,
):
    """A failed run of ``(agent_id, outcome)`` executions under an authorized policy.

    With ``condition``, development depends on introduction.
    """
    dependencies = (
        () if condition is None else (AgentDependency("development", "introduction", condition),)
    )
    held = authorized(
        multi_agent(
            execution_policy=policy(dependencies=dependencies, failure_policy=failure_policy)
        )
    )
    numbered = tuple(enumerate(executions, start=1))
    return failed(
        configuration=held,
        resources=resources(agent_coverage=coverage),
        inferences=tuple(inference(f"inf-{n}", a) for n, (a, _) in numbered),
        agents=tuple(
            agent(
                a,
                n,
                outcome=outcome,
                section_id=None if outcome in (None, BAD) else f"section-{n}",
            )
            for n, (a, outcome) in numbered
        ),
        errors=(error(), *(agent_error(n) for n, (_, o) in numbered if o in (PART, BAD))),
    )


def breaches(subject, code):
    return [d.subject_id for d in find_deviations(subject) if d.code == code]


@pytest.mark.parametrize("condition", list(DependencyCondition))
def test_a_missing_predecessor_is_reported_with_complete_coverage(condition):
    subject = governed_run(("development", OK), condition=condition)
    assert breaches(subject, DEPENDENCY) == ["agent-request-1"]


@pytest.mark.parametrize("coverage", [MeasurementCoverage.COMPLETE, MeasurementCoverage.PARTIAL])
@pytest.mark.parametrize("condition", list(DependencyCondition))
def test_a_predecessor_that_runs_too_late_is_reported(condition, coverage):
    subject = governed_run(
        ("development", OK), ("introduction", OK), condition=condition, coverage=coverage
    )
    assert breaches(subject, DEPENDENCY) == ["agent-request-1"]


@pytest.mark.parametrize(
    "condition, outcome, expected",
    [
        (DependencyCondition.EXECUTED, OK, []),
        (DependencyCondition.EXECUTED, PART, []),
        (DependencyCondition.EXECUTED, BAD, []),
        (DependencyCondition.SUCCEEDED, OK, []),
        (DependencyCondition.SUCCEEDED, PART, ["agent-request-2"]),
        (DependencyCondition.SUCCEEDED, BAD, ["agent-request-2"]),
        (DependencyCondition.SUCCEEDED, None, []),
    ],
)
def test_a_dependency_is_judged_on_the_earlier_predecessor(condition, outcome, expected):
    subject = governed_run(("introduction", outcome), ("development", OK), condition=condition)
    assert breaches(subject, DEPENDENCY) == expected


@pytest.mark.parametrize("condition", list(DependencyCondition))
def test_incomplete_evidence_does_not_establish_a_missing_predecessor(condition):
    subject = governed_run(
        ("development", OK), condition=condition, coverage=MeasurementCoverage.PARTIAL
    )
    assert breaches(subject, DEPENDENCY) == []


def test_a_later_predecessor_does_not_satisfy_an_earlier_execution():
    subject = governed_run(
        ("development", OK),
        ("introduction", OK),
        ("development", OK),
        condition=DependencyCondition.SUCCEEDED,
    )
    assert breaches(subject, DEPENDENCY) == ["agent-request-1"]
    assert breaches(subject, DeviationCode.REPEATED_AGENT_EXECUTION) == ["agent-request-3"]
    retried = governed_run(
        ("introduction", BAD),
        ("development", OK),
        ("introduction", OK),
        condition=DependencyCondition.SUCCEEDED,
    )
    assert breaches(retried, DEPENDENCY) == ["agent-request-2"]


def test_a_successful_run_with_an_unmet_dependency_stays_representable():
    held = authorized(
        multi_agent(
            execution_policy=policy(
                dependencies=(
                    AgentDependency("development", "introduction", DependencyCondition.EXECUTED),
                )
            )
        )
    )
    subject = record(
        configuration=held,
        inferences=(inference("inf-1", "development"), inference("inf-2")),
        agents=(agent("development", 1), agent("introduction", 2)),
    )
    assert subject.outcome is ExecutionOutcome.SUCCESS
    assert breaches(subject, DEPENDENCY) == ["agent-request-1"]


@pytest.mark.parametrize(
    "outcomes, expected",
    [
        ((OK, OK, OK), []),
        ((OK, BAD), []),
        ((OK, PART), []),
        ((OK, BAD, OK), ["agent-request-3"]),
        ((OK, PART, OK), ["agent-request-3"]),
        ((BAD, BAD), ["agent-request-2"]),
        ((BAD, OK, OK), ["agent-request-2", "agent-request-3"]),
        ((None, OK), []),
    ],
)
def test_executions_after_an_unsuccessful_agent_breach_fail_fast(outcomes, expected):
    names = ("introduction", "development", "conclusion")
    subject = governed_run(*zip(names, outcomes))
    assert breaches(subject, FAIL_FAST) == expected


def test_an_observed_failure_is_enough_with_incomplete_coverage():
    names = (("introduction", BAD), ("development", OK))
    subject = governed_run(*names, coverage=MeasurementCoverage.PARTIAL)
    assert breaches(subject, FAIL_FAST) == ["agent-request-2"]


def test_continue_independent_permits_later_executions_but_keeps_dependencies():
    subject = governed_run(
        ("introduction", BAD),
        ("development", OK),
        condition=DependencyCondition.SUCCEEDED,
        failure_policy=FailurePropagationPolicy.CONTINUE_INDEPENDENT,
    )
    assert breaches(subject, FAIL_FAST) == []
    assert breaches(subject, DEPENDENCY) == ["agent-request-2"]


CLARIFICATION = "clarification_policy_violated"
WAIT = ClarificationPolicy.WAIT_FOR_CLARIFICATION
PROCEED = ClarificationPolicy.PROCEED_WITH_UNRESOLVED_FACTS
ASKED = OrchestrationOutcome.CLARIFICATION_REQUIRED
WAITING = {
    "outcome": ExecutionOutcome.CLARIFICATION_REQUIRED,
    "errors": (),
    "clarification_request_ids": ("clar-1",),
}


def clarification_policy_of(chosen):
    return authorized(
        multi_agent(execution_policy=policy(clarification_policy=chosen)),
        conversation=conversation(clarification_policy=chosen),
    )


def test_clarification_required_while_proceeding_is_a_policy_deviation():
    subject = failed(
        configuration=clarification_policy_of(PROCEED),
        orchestration=orchestration(outcome=ASKED),
        **WAITING,
    )
    unchanged = replace(subject)
    assert breaches(subject, CLARIFICATION) == [RUN]
    assert subject == unchanged
    assert subject.outcome is ExecutionOutcome.CLARIFICATION_REQUIRED
    assert subject.orchestration.outcome is ASKED
    assert subject.clarification_request_ids == ("clar-1",)


@pytest.mark.parametrize("orchestrated", [*OrchestrationOutcome, None])
@pytest.mark.parametrize("chosen", list(ClarificationPolicy))
def test_only_the_orchestration_outcome_shows_a_clarification_breach(chosen, orchestrated):
    subject = failed(
        configuration=clarification_policy_of(chosen),
        orchestration=orchestration(outcome=orchestrated),
    )
    expected = [RUN] if (chosen, orchestrated) == (PROCEED, ASKED) else []
    assert breaches(subject, CLARIFICATION) == expected


def test_a_missing_policy_or_evidence_shows_no_clarification_breach():
    unstated = authorized(multi_agent(execution_policy=None))
    assert (
        breaches(
            failed(configuration=unstated, orchestration=orchestration(outcome=ASKED), **WAITING),
            CLARIFICATION,
        )
        == []
    )
    for chosen in ClarificationPolicy:
        unobserved = failed(configuration=clarification_policy_of(chosen), **WAITING)
        assert breaches(unobserved, CLARIFICATION) == []


@pytest.mark.parametrize("chosen", list(ClarificationPolicy))
def test_unresolved_references_do_not_show_what_was_open_at_generation(chosen):
    referenced = context(conversation_id="conversation-1", clarification_request_ids=("clar-1",))
    subject = record(
        configuration=clarification_policy_of(chosen),
        orchestration=orchestration(),
        contexts=(referenced,),
        clarification_request_ids=("clar-1",),
    )
    assert subject.outcome is ExecutionOutcome.SUCCESS
    assert breaches(subject, CLARIFICATION) == []
