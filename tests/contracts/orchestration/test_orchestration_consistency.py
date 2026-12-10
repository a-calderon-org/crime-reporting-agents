"""Contract tests for request-to-result validation (synthetic data only)."""

from dataclasses import replace

import pytest
from synthetic_orchestration import (
    ASSIGNMENTS,
    CASE,
    CONTEXT_POLICY,
    COORDINATION_MODEL,
    COORDINATION_PARAMETERS,
    FACTS,
    MODEL_B,
    STEP_A,
    STEP_B,
    STEP_C,
    STOP,
    agent_failure_for,
    assignment,
    clarification,
    constraint,
    conversation,
    coordination_response,
    execute,
    failed_coordination_response,
    full_run,
    llm_request,
    llm_success_result,
    observation,
    policy,
    record,
    request,
    response,
    result,
    skill,
    success_result,
)

from src.contracts.agents import AgentOutcome
from src.contracts.models import InferenceParameters, ModelAssignment
from src.contracts.orchestration import (
    AgentDependency,
    ClarificationPolicy,
    ContextDistributionPolicy,
    DecisionType,
    DependencyCondition,
    FactProjection,
    FailurePropagationPolicy,
    OrchestrationDecision,
    OrchestrationFailure,
    OrchestrationFailureCategory,
    OrchestrationOutcome,
    OrchestrationPlan,
    validate_orchestration_result,
)
from src.domain import CaseFact, ClarificationStatus, EvidenceStatus, InformationStatus

CATEGORY = OrchestrationFailureCategory
PARTIAL = OrchestrationOutcome.PARTIAL
OTHER_PARAMETERS = InferenceParameters(temperature=0.9)
STOPPED = OrchestrationFailureCategory.EXECUTION_FAILURE


def check(request_, result_):
    validate_orchestration_result(request_, result_)


def test_consistent_deterministic_and_llm_based_runs_pass():
    check(request(), success_result())
    check(llm_request(), llm_success_result())


def test_identity_must_match():
    with pytest.raises(ValueError, match="run_id"):
        check(request(run_id="run-2"), success_result())
    with pytest.raises(ValueError, match="identity or version"):
        check(request(), success_result(orchestrator_version="2.0.0"))


def test_arguments_must_have_contract_types():
    with pytest.raises(TypeError):
        check(request(), "result")


# --- assignments --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"instructions": "Synthetic changed instructions."}, "base instructions"),
        ({"skills": (skill("skill_one"),)}, "assigned skills"),
        ({"language": "es"}, "output language"),
        (
            {"model_assignment": ModelAssignment("agent_b", MODEL_B, OTHER_PARAMETERS)},
            "model assignment",
        ),
    ],
)
def test_executions_must_preserve_the_assignment(changes, message):
    records, decisions = full_run()
    changed = record(STEP_B, **changes)
    with pytest.raises(ValueError, match=message):
        check(request(), result((records[0], changed, records[2]), decisions))


def test_assigned_skill_order_is_preserved():
    reordered = assignment("a", skills=(skill("skill_two"), skill("skill_one")))
    with pytest.raises(ValueError, match="assigned skills"):
        check(request(agent_assignments=(reordered,) + ASSIGNMENTS[1:]), success_result())


def test_nested_booleans_and_numbers_stay_distinct_in_assignments():
    numeric = assignment("b", model=MODEL_B, parameters=InferenceParameters(
        temperature=0.2, provider_options={"beam": True}
    ))
    with pytest.raises(ValueError, match="model assignment"):
        changed = request(agent_assignments=(ASSIGNMENTS[0], numeric, ASSIGNMENTS[2]))
        check(changed, success_result())


def test_unassigned_agents_never_execute():
    with pytest.raises(ValueError, match="unassigned agent"):
        check(
            request(
                agent_assignments=ASSIGNMENTS[:1] + ASSIGNMENTS[2:],
                context_policy=ContextDistributionPolicy(
                    (
                        CONTEXT_POLICY.constraints[0],
                        constraint("c", ("fact-1",), sources=("agent_a",)),
                    )
                ),
                required_section_types=("section_a",),
            ),
            success_result(),
        )


# --- context integrity --------------------------------------------------------------


def _with_fact(changed):
    facts = (changed,) + FACTS[1:]
    records, decisions = full_run()
    altered = record(STEP_A, facts=facts)
    return result((altered,) + records[1:], decisions)


@pytest.mark.parametrize(
    "changed",
    [
        replace(FACTS[0], key="synthetic_other_key"),
        CaseFact("fact-1", "synthetic_location", InformationStatus.SUPPLIED,
                 (observation(status=EvidenceStatus.UNVERIFIED),)),
        CaseFact("fact-1", "synthetic_location", InformationStatus.SUPPLIED,
                 (observation(source_locator="line 9"),)),
        CaseFact("fact-1", "synthetic_location", InformationStatus.SUPPLIED,
                 (observation(value={"flag": 1, "count": 1}),)),
        CaseFact("fact-1", "synthetic_location", InformationStatus.SUPPLIED,
                 (observation(value={"flag": True, "count": True}),)),
    ],
    ids=["key", "evidence-status", "provenance", "bool-as-number", "number-as-bool"],
)
def test_substituted_facts_with_known_identifiers_are_rejected(changed):
    with pytest.raises(ValueError, match="substituted or modified fact"):
        check(request(), _with_fact(changed))


def test_unresolved_fact_status_must_stay_unchanged():
    resolved = CaseFact("fact-3", "synthetic_vehicle", InformationStatus.SUPPLIED,
                        (observation("obs-3", "Synthetic vehicle"),))
    records, decisions = full_run()
    altered = record(STEP_A, facts=(FACTS[0], FACTS[1], resolved))
    with pytest.raises(ValueError, match="substituted or modified fact"):
        check(request(), result((altered,) + records[1:], decisions))


def test_executions_use_the_original_snapshot():
    other = replace(CASE, revision=3)
    with pytest.raises(ValueError, match="another case, context revision"):
        check(request(case_context=other), success_result())


def test_selective_context_projection_is_enforced():
    subset_step = replace(STEP_B, fact_ids=("fact-3",))
    records, _ = full_run()
    narrowed = record(subset_step)
    decisions = (execute(STEP_A), execute(subset_step), execute(STEP_C), STOP)
    check(request(), result((records[0], narrowed, records[2]), decisions))
    fixed = ContextDistributionPolicy(
        (
            CONTEXT_POLICY.constraints[0],
            constraint("b", ("fact-1", "fact-3")),
            CONTEXT_POLICY.constraints[2],
        )
    )
    with pytest.raises(ValueError, match="exactly its authorized facts"):
        check(request(context_policy=fixed), result((records[0], narrowed, records[2]), decisions))


def test_previous_sections_require_an_authorized_source():
    only_a = ContextDistributionPolicy(
        CONTEXT_POLICY.constraints[:2] + (constraint("c", ("fact-1",), sources=("agent_a",)),)
    )
    with pytest.raises(ValueError, match="unauthorized source"):
        check(request(context_policy=only_a), success_result())
    no_sources = ContextDistributionPolicy(
        CONTEXT_POLICY.constraints[:2] + (constraint("c", ("fact-1",), FactProjection.SUBSET),)
    )
    with pytest.raises(ValueError, match="unauthorized previous sections"):
        check(request(context_policy=no_sources), success_result())


# --- order, plans and dependencies --------------------------------------------------


def test_fixed_plan_must_be_followed_as_a_prefix():
    plan = OrchestrationPlan((STEP_A, STEP_B, STEP_C))
    check(request(initial_plan=plan), success_result())
    record_a = record(STEP_A)
    lookup = OrchestrationFailure(
        CATEGORY.EXECUTION_FAILURE, "Synthetic: stopped.", step_id="step-b"
    )
    check(request(initial_plan=plan),
          result((record_a,), (execute(STEP_A),), outcome=PARTIAL, failures=(lookup,)))
    with pytest.raises(ValueError, match="completed"):
        check(request(initial_plan=plan, required_section_types=("section_a",)),
              result((record_a,), (execute(STEP_A),)))
    other = OrchestrationPlan((STEP_A, replace(STEP_B, step_id="step-x"), STEP_C))
    with pytest.raises(ValueError, match="prefix of the fixed plan"):
        check(request(initial_plan=other), success_result())

    # A blocked intermediate step is never skipped, even under CONTINUE_INDEPENDENT.
    blocked_b = OrchestrationFailure(CATEGORY.EXECUTION_FAILURE, "Synthetic: blocked.",
                                     agent_id="agent_b")
    step_c = replace(STEP_C, previous_section_ids=("section-a",))
    record_c = record(step_c, (record_a.result.section,))
    skipped = result((record_a, record_c), (execute(STEP_A), execute(step_c)),
                     outcome=PARTIAL, failures=(blocked_b,))
    check(request(), skipped)
    with pytest.raises(ValueError, match="prefix of the fixed plan"):
        check(request(initial_plan=plan), skipped)


def test_dependencies_require_executed_and_successful_predecessors():
    step_c = replace(STEP_C, previous_section_ids=("section-b",))
    record_b = record(STEP_B)
    record_c = record(step_c, (record_b.result.section,))
    unexplained = OrchestrationFailure(CATEGORY.UNKNOWN, "Synthetic.")
    with pytest.raises(ValueError, match="runs before its predecessor"):
        check(request(), result((record_b, record_c), (execute(STEP_B), execute(step_c)),
                                outcome=PARTIAL, failures=(unexplained,)))

    partial_a = record(STEP_A, outcome=AgentOutcome.PARTIAL)
    step_c = replace(STEP_C, previous_section_ids=("section-a",))
    record_c = record(step_c, (partial_a.result.section,))
    strict = AgentDependency("agent_c", "agent_a", DependencyCondition.SUCCEEDED)
    succeeded = policy(dependencies=(strict,))
    run = result((partial_a, record_c), (execute(STEP_A), execute(step_c)), outcome=PARTIAL,
                 failures=(agent_failure_for(partial_a),))
    check(request(), run)
    with pytest.raises(ValueError, match="successful predecessor"):
        check(request(execution_policy=succeeded), run)


def test_ordering_constraints_are_respected():
    record_b = record(STEP_B)
    record_a = record(STEP_A)
    with pytest.raises(ValueError, match="must not precede"):
        check(request(required_section_types=("section_a",)),
              result((record_b, record_a), (execute(STEP_B), execute(STEP_A))))


def test_fail_fast_and_continue_independent():
    failed_b = record(STEP_B, outcome=AgentOutcome.FAILED)
    record_a = record(STEP_A)
    step_c = replace(STEP_C, previous_section_ids=("section-a",))
    record_c = record(step_c, (record_a.result.section,))
    run = result(
        (record_a, failed_b, record_c),
        (execute(STEP_A), execute(STEP_B), execute(step_c)),
        outcome=PARTIAL,
        failures=(agent_failure_for(failed_b),),
    )
    check(request(), run)
    fail_fast = policy(failure_policy=FailurePropagationPolicy.FAIL_FAST)
    with pytest.raises(ValueError, match="fail_fast permits no execution after"):
        check(request(execution_policy=fail_fast), run)


# --- budgets and coordination evidence ----------------------------------------------


def test_agent_execution_budget_is_enforced():
    with pytest.raises(ValueError, match="exceed max_agent_executions"):
        check(request(execution_policy=policy(max_agent_executions=2)), success_result())


def test_coordination_budget_counts_unsuccessful_responses():
    responses = (coordination_response(), failed_coordination_response("coord-2"),
                 coordination_response("coord-3"))
    failure = OrchestrationFailure(CATEGORY.UNKNOWN, "Synthetic.")
    records, decisions = full_run("coord-1")
    with pytest.raises(ValueError, match="exceed max_coordination_inferences"):
        check(llm_request(), result(records, decisions, outcome=PARTIAL,
                                    coordination_responses=responses, failures=(failure,)))


def test_deterministic_runs_have_no_coordination_evidence():
    with pytest.raises(ValueError, match="no coordination inference evidence"):
        check(request(), llm_success_result())


def test_executed_llm_decisions_need_successful_coordination_evidence():
    records, decisions = full_run()
    with pytest.raises(ValueError, match="has no coordination evidence"):
        run = result(records, decisions, coordination_responses=(coordination_response(),))
        check(llm_request(), run)
    shared = full_run("coord-1")
    with pytest.raises(ValueError, match="rests on an unsuccessful inference"):
        result(*shared, coordination_responses=(failed_coordination_response(),))


def test_coordination_responses_record_the_assigned_model_and_parameters():
    records, decisions = full_run("coord-1")
    other_model = response("coord-1", MODEL_B, COORDINATION_PARAMETERS)
    with pytest.raises(ValueError, match="another requested model"):
        check(llm_request(), result(records, decisions, coordination_responses=(other_model,)))
    other_parameters = response(
        "coord-1", COORDINATION_MODEL, InferenceParameters(temperature=0.0, seed=8)
    )
    with pytest.raises(ValueError, match="other requested parameters"):
        check(llm_request(), result(records, decisions, coordination_responses=(other_parameters,)))


def test_agent_inference_is_not_coordination_evidence():
    records, _ = full_run()
    decisions = (execute(STEP_A, "step-a-request-inference"), execute(STEP_B), execute(STEP_C))
    with pytest.raises(ValueError, match="not preserved"):
        result(records, decisions)


# --- clarification ------------------------------------------------------------------


def test_wait_policy_blocks_generation_on_open_requests():
    waiting = policy(clarification_policy=ClarificationPolicy.WAIT_FOR_CLARIFICATION)
    state = conversation(clarification())
    blocked = result((), (), outcome=OrchestrationOutcome.CLARIFICATION_REQUIRED,
                     clarification_requests=(clarification(),))
    check(request(execution_policy=waiting, conversation_state=state), blocked)
    with pytest.raises(ValueError, match="block generation"):
        check(request(execution_policy=waiting, conversation_state=state),
              success_result(clarification_requests=(clarification(),)))


def test_proceed_policy_keeps_open_requests_visible_and_unchanged():
    state = conversation(clarification(), clarification("clar-2", ClarificationStatus.RESOLVED,
                                                        response_artifact_ids=("artifact-1",)))
    visible = success_result(clarification_requests=(clarification(),))
    check(request(conversation_state=state), visible)
    with pytest.raises(ValueError, match="exactly the open requests"):
        check(request(conversation_state=state), success_result())
    edited = clarification(question="Synthetic edited question?")
    with pytest.raises(ValueError, match="exactly the open requests"):
        check(request(conversation_state=state), success_result(clarification_requests=(edited,)))
    blocked = result((), (), outcome=OrchestrationOutcome.CLARIFICATION_REQUIRED,
                     clarification_requests=(clarification(),))
    with pytest.raises(ValueError, match="only valid under wait_for_clarification"):
        check(request(conversation_state=state), blocked)


def test_clarification_is_never_fabricated_without_conversation_state():
    with pytest.raises(ValueError, match="exactly the open requests"):
        check(request(), success_result(clarification_requests=(clarification(),)))
    decision = OrchestrationDecision("d", DecisionType.REQUEST_CLARIFICATION,
                                     clarification_request_ids=("clar-1",))
    assert decision.clarification_request_ids == ("clar-1",)


# --- failures and outcomes ----------------------------------------------------------


def test_failure_references_resolve_against_the_request():
    record_a = record(STEP_A)
    for failure, message in (
        (OrchestrationFailure(STOPPED, "Synthetic.", step_id="step-z"), "unknown step"),
        (OrchestrationFailure(STOPPED, "Synthetic.", agent_id="agent_z"), "unassigned agent"),
        (OrchestrationFailure(CATEGORY.SKILL_LOOKUP_FAILURE, "Synthetic.", agent_id="agent_b",
                              skill=skill("skill_one").reference), "assigned skill and version"),
        (OrchestrationFailure(CATEGORY.SKILL_LOOKUP_FAILURE, "Synthetic.", agent_id="agent_a",
                              skill=skill("skill_one", "9.0.0").reference),
         "assigned skill and version"),
    ):
        with pytest.raises(ValueError, match=message):
            run = result((record_a,), (execute(STEP_A),), outcome=PARTIAL, failures=(failure,))
            check(request(), run)


def test_pre_execution_failures_need_no_fabricated_evidence():
    plan = OrchestrationPlan((STEP_A, STEP_B, STEP_C))
    lookup = OrchestrationFailure(CATEGORY.SKILL_LOOKUP_FAILURE, "Synthetic: unresolved skill.",
                                  step_id="step-a", agent_id="agent_a",
                                  skill=skill("skill_one").reference)
    run = result((), (), outcome=OrchestrationOutcome.FAILED, failures=(lookup,))
    check(request(initial_plan=plan), run)


def test_success_requires_every_required_section_type():
    records, decisions = full_run()
    with pytest.raises(ValueError, match="lacks the required section types"):
        check(request(), result(records[:2], decisions[:2]))


# --- actual executions follow the fixed-plan prefix (P2 regression) -----------------

STEP_C_AFTER_A = replace(STEP_C, previous_section_ids=("section-a",))
PLAN_ABC = OrchestrationPlan((STEP_A, STEP_B, STEP_C_AFTER_A))


def _blocked(step, decided=True):
    decision_id = f"decision-{step.step_id}" if decided else None
    return OrchestrationFailure(CATEGORY.EXECUTION_FAILURE, "Synthetic: not executed.",
                                step_id=step.step_id, decision_id=decision_id)


def test_actual_executions_must_not_skip_a_planned_step():
    record_a = record(STEP_A)
    record_c = record(STEP_C_AFTER_A, (record_a.result.section,))
    skipped = result(
        (record_a, record_c),
        (execute(STEP_A), execute(STEP_B), execute(STEP_C_AFTER_A)),
        outcome=PARTIAL,
        failures=(_blocked(STEP_B),),
    )
    check(request(), skipped)  # dynamic coordination may continue independently
    with pytest.raises(ValueError, match="agent executions must follow a prefix of the fixed plan"):
        check(request(initial_plan=PLAN_ABC), skipped)


@pytest.mark.parametrize("decided, executed", [(3, 3), (2, 1), (1, 1), (1, 0)])
def test_valid_fixed_plan_prefixes_are_accepted(decided, executed):
    record_a = record(STEP_A)
    records = (record_a, record(STEP_B), record(STEP_C_AFTER_A, (record_a.result.section,)))
    steps = PLAN_ABC.steps
    failures = tuple(_blocked(step) for step in steps[executed:decided])
    if decided == executed < 3:  # interrupted before the next step was decided
        failures += (_blocked(steps[executed], decided=False),)
    outcome = (OrchestrationOutcome.SUCCESS if executed == 3
               else PARTIAL if executed else OrchestrationOutcome.FAILED)
    run = result(records[:executed], tuple(execute(s) for s in steps[:decided]),
                 outcome=outcome, failures=failures)
    check(request(initial_plan=PLAN_ABC), run)
