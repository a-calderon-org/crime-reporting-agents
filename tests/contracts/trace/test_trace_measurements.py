"""Measurement coverage, accounting scope and budget evidence."""

import math

import pytest
from synthetic_trace import (
    SCOPE,
    SOURCE,
    authorized,
    equivalent_budget,
    failed,
    inference,
    record,
    resources,
    token_total,
    tokens,
    usage,
)
from synthetic_configuration import limits, natural_budget

from src.contracts.configuration import ResourceDimension
from src.contracts.models import (
    DurationMeasurement,
    InferenceOutcome,
    InferenceUsage,
    MeasurementScope,
    MeasurementSource,
)
from src.contracts.trace import (
    BudgetCompliance,
    ConsumerRole,
    DeviationCode,
    ExecutionDuration,
    MeasurementCoverage,
    ObservedCount,
    TokenDimension,
    TokenTotal,
    TotalBasis,
    find_deviations,
)

COMPLETE = MeasurementCoverage.COMPLETE
PARTIAL = MeasurementCoverage.PARTIAL
UNAVAILABLE = MeasurementCoverage.UNAVAILABLE


def three_calls(*outputs):
    """Three calls; ``None`` leaves the output usage unreported."""
    return tuple(
        inference(f"inf-{n}", usage=usage(output_count=value))
        for n, value in enumerate(outputs, start=1)
    )


def run(calls, *totals, coverage=COMPLETE, budget=None, **changes):
    return failed(
        configuration=authorized(budget=equivalent_budget() if budget is None else budget),
        inferences=calls,
        resources=resources(inference_coverage=coverage, token_totals=totals),
        **changes,
    )


def output_budget(limit):
    return equivalent_budget(limits=limits(output_tokens=limit))


def assessment(subject):
    (item,) = subject.budget_assessments()
    return item


def test_two_of_three_reports_are_a_partial_sum_not_the_run_total():
    calls = three_calls(10, 20, None)
    partial = token_total(coverage=PARTIAL, count=30, calls_observed=2, calls_in_scope=3)
    assert run(calls, partial).resources.token_totals[0].coverage is PARTIAL

    complete = token_total(count=30, calls_observed=2, calls_in_scope=2)
    with pytest.raises(ValueError, match="claims fewer calls"):
        run(calls, complete)
    with pytest.raises(ValueError, match="complete total observes every call"):
        token_total(count=30, calls_observed=2, calls_in_scope=3)


def test_a_complete_total_needs_complete_call_evidence_and_matching_sums():
    calls = three_calls(10, 20, 30)
    total = token_total(count=60, calls_observed=3, calls_in_scope=3)
    assert run(calls, total)
    with pytest.raises(ValueError, match="not complete"):
        run(calls, total, coverage=PARTIAL)
    with pytest.raises(ValueError, match="does not match"):
        run(calls, token_total(count=61, calls_observed=3, calls_in_scope=3))


def test_measurements_of_other_provenance_are_not_combined():
    local = tokens(5, MeasurementSource.LOCALLY_OBSERVED, MeasurementScope.END_TO_END_REQUEST)
    calls = (
        inference("inf-1", usage=usage(output_count=10)),
        inference("inf-2", usage=InferenceUsage(output_tokens=local)),
    )
    with pytest.raises(ValueError, match="does not match"):
        run(calls, token_total(count=15, calls_observed=2, calls_in_scope=2))
    assert run(calls, token_total(coverage=PARTIAL, count=10, calls_in_scope=2))


def test_total_tokens_are_an_independent_observation():
    calls = (inference(usage=usage(3, 4, 100)),)
    total = token_total(TokenDimension.TOTAL, count=100)
    assert run(calls, total)
    with pytest.raises(ValueError, match="does not match"):
        run(calls, token_total(TokenDimension.TOTAL, count=7))


def test_zero_is_observed_and_unknown_is_not_zero():
    assert run((inference(usage=usage(output_count=0)),), token_total(count=0))
    unknown = token_total(
        coverage=UNAVAILABLE,
        count=None,
        calls_observed=None,
        calls_in_scope=None,
        source=None,
        measurement_scope=None,
    )
    assert run(three_calls(None), unknown).resources.token_totals[0].count is None
    assert run(()).inference_calls() == ObservedCount(0, COMPLETE)
    blind = run((), coverage=UNAVAILABLE)
    assert blind.inference_calls() == ObservedCount(None, UNAVAILABLE)
    assert record().resources.execution_duration is None
    with pytest.raises(ValueError, match="cannot be unavailable"):
        run(three_calls(1), coverage=UNAVAILABLE)
    with pytest.raises(ValueError, match="absent exactly"):
        ObservedCount(0, UNAVAILABLE)


@pytest.mark.parametrize(
    "build, error",
    [
        (lambda: token_total(count=-1), ValueError),
        (lambda: token_total(count=True), TypeError),
        (lambda: token_total(count=1.5), TypeError),
        (lambda: token_total(calls_observed=True), TypeError),
        (lambda: resources(clarification_questions=-1), ValueError),
        (lambda: resources(clarification_questions=False), TypeError),
        (lambda: ExecutionDuration(-0.1, MeasurementSource.LOCALLY_OBSERVED), ValueError),
        (lambda: ExecutionDuration(math.nan, MeasurementSource.LOCALLY_OBSERVED), ValueError),
        (lambda: ExecutionDuration(math.inf, MeasurementSource.LOCALLY_OBSERVED), ValueError),
        (lambda: ExecutionDuration(True, MeasurementSource.LOCALLY_OBSERVED), TypeError),
    ],
)
def test_invalid_numbers_are_rejected(build, error):
    with pytest.raises(error):
        build()


def test_execution_duration_is_its_own_observation():
    timed = DurationMeasurement(
        9.0, MeasurementSource.PROVIDER_REPORTED, MeasurementScope.PROVIDER_EXECUTION
    )
    subject = record(inferences=(inference(usage=InferenceUsage(duration=timed)),))
    assert subject.resources.execution_duration is None
    assert "resources.execution_duration" in subject.unavailable_evidence()


def test_call_limits_count_unsuccessful_calls_and_not_agent_executions():
    budget = equivalent_budget(
        matched_dimensions=(ResourceDimension.TOTAL_INFERENCE_CALLS,), limits=limits(calls=1)
    )
    calls = (inference(), inference("inf-2", outcome=InferenceOutcome.FAILED))
    subject = run(calls, budget=budget)
    assert subject.inference_calls(unsuccessful_only=True).value == 1
    assert subject.agent_executions().value == 0
    item = assessment(subject)
    assert (item.limit, item.observed, item.compliance) == (1, 2, BudgetCompliance.EXCEEDED)


def test_compliance_needs_complete_evidence():
    calls = three_calls(10, 20, 30)
    complete = token_total(count=60, calls_observed=3, calls_in_scope=3)
    item = assessment(run(calls, complete, budget=output_budget(60)))
    assert (item.observed, item.compliance) == (60, BudgetCompliance.WITHIN_LIMIT)

    missing = assessment(run(calls, budget=output_budget(60)))
    assert (missing.observed, missing.coverage) == (None, UNAVAILABLE)
    assert missing.compliance is BudgetCompliance.UNCONFIRMED

    partial = token_total(coverage=PARTIAL, count=30, calls_observed=2, calls_in_scope=3)
    item = assessment(run(three_calls(10, 20, None), partial, budget=output_budget(60)))
    assert item.compliance is BudgetCompliance.UNCONFIRMED


def test_a_partial_observation_can_establish_exceedance():
    partial = token_total(coverage=PARTIAL, count=30, calls_observed=2, calls_in_scope=3)
    subject = run(three_calls(10, 20, None), partial, budget=output_budget(29))
    assert assessment(subject).compliance is BudgetCompliance.EXCEEDED
    assert DeviationCode.BUDGET_EXCEEDED in {d.code for d in find_deviations(subject)}


def test_a_narrower_scope_proves_exceedance_but_never_compliance():
    calls = three_calls(10, 20, 30)
    narrow = token_total(
        includes_unsuccessful=False, count=60, calls_observed=3, calls_in_scope=3
    )
    assert assessment(run(calls, narrow, budget=output_budget(59))).compliance is (
        BudgetCompliance.EXCEEDED
    )
    assert assessment(run(calls, narrow, budget=output_budget(60))).compliance is (
        BudgetCompliance.UNCONFIRMED
    )


def test_a_budget_without_limits_yields_no_assessment():
    assert run((), budget=natural_budget()).budget_assessments() == ()


def test_one_call_above_the_limit_establishes_exceedance_without_a_total():
    subject = run(three_calls(61, None, None), budget=output_budget(60))
    item = assessment(subject)
    assert (item.observed, item.compliance) == (None, BudgetCompliance.EXCEEDED)
    summed_only = run(three_calls(40, 40, None), budget=output_budget(60))
    assert assessment(summed_only).compliance is BudgetCompliance.UNCONFIRMED


def test_a_complete_independent_total_needs_no_per_call_measurements():
    subject = run(three_calls(None, None, None), independent(), budget=output_budget(60))
    assert assessment(subject).compliance is BudgetCompliance.WITHIN_LIMIT
    assert all(call.usage.output_tokens is None for call in subject.inferences)


GENERATION_SCOPE = (ConsumerRole.REPORT_GENERATION, ConsumerRole.COORDINATION)


def independent(coverage=COMPLETE, count=60, **changes):
    values = {
        "dimension": TokenDimension.OUTPUT,
        "coverage": coverage,
        "basis": TotalBasis.INDEPENDENT,
        "roles": GENERATION_SCOPE,
        "includes_unsuccessful": True,
        "count": count,
        "source": SOURCE,
        "measurement_scope": SCOPE,
    }
    return TokenTotal(**{**values, **changes})


def unavailable_independent():
    return independent(UNAVAILABLE, None, source=None, measurement_scope=None)


def test_a_complete_independent_total_needs_no_call_evidence_at_all():
    subject = run((), independent(), coverage=UNAVAILABLE, budget=output_budget(60))
    assert subject.inferences == ()
    assert assessment(subject).compliance is BudgetCompliance.WITHIN_LIMIT


def test_independent_partial_totals_may_show_exceedance_but_not_compliance():
    calls = three_calls(None, None, None)
    partial = independent(PARTIAL, 30)
    below = assessment(run(calls, partial, budget=output_budget(60)))
    assert (below.coverage, below.compliance) == (PARTIAL, BudgetCompliance.UNCONFIRMED)
    above = assessment(run(calls, partial, budget=output_budget(29)))
    assert above.compliance is BudgetCompliance.EXCEEDED
    over = assessment(run(calls, independent(), budget=output_budget(59)))
    assert over.compliance is BudgetCompliance.EXCEEDED


def test_an_unavailable_total_is_not_zero():
    calls = three_calls(None, None, None)
    unknown = assessment(run(calls, unavailable_independent(), budget=output_budget(60)))
    assert (unknown.observed, unknown.compliance) == (None, BudgetCompliance.UNCONFIRMED)
    zero = assessment(run(calls, independent(count=0), budget=output_budget(60)))
    assert (zero.observed, zero.compliance) == (0, BudgetCompliance.WITHIN_LIMIT)


@pytest.mark.parametrize(
    "changes",
    [
        {"source": None},
        {"measurement_scope": None},
        {"measurement_scope": MeasurementScope.UNKNOWN},
        {"count": None},
        {"calls_observed": 2},
        {"calls_observed": 2, "calls_in_scope": 3},
        {"calls_observed": 0, "calls_in_scope": 0},
        {"roles": ()},
        {"roles": (ConsumerRole.COORDINATION, ConsumerRole.COORDINATION)},
    ],
)
def test_incomplete_or_incoherent_independent_totals_are_rejected(changes):
    with pytest.raises(ValueError):
        independent(**changes)


def test_unknown_measurement_scope_can_still_be_a_partial_total():
    assert independent(PARTIAL, measurement_scope=MeasurementScope.UNKNOWN)


@pytest.mark.parametrize(
    "calls, total, message",
    [
        ((50, 20, None), independent(), "contradicts the recorded measurements"),
        ((10, 20, 40), independent(), "contradicts the recorded measurements"),
        ((10, 20, 20), independent(), "contradicts the recorded measurements"),
        ((None, None, None), independent(calls_observed=4, calls_in_scope=4), "claims more calls"),
        ((None, None, None), independent(calls_observed=2, calls_in_scope=2), "claims fewer"),
    ],
)
def test_totals_contradicting_comparable_evidence_are_rejected(calls, total, message):
    with pytest.raises(ValueError, match=message):
        run(three_calls(*calls), total)


def test_comparable_totals_must_not_disagree_with_each_other():
    calls = three_calls(10, 20, 30)
    supported = token_total(count=60, calls_observed=3, calls_in_scope=3)
    assert run(calls, supported, independent())
    assert run(calls, supported, independent(PARTIAL, 60))
    with pytest.raises(ValueError, match="partial total exceeds"):
        run(calls, supported, independent(PARTIAL, 61))
    some = three_calls(10, None, None)
    per_call = token_total(coverage=PARTIAL, count=10, calls_observed=1, calls_in_scope=3)
    assert run(some, per_call, independent())
    with pytest.raises(ValueError, match="contradicts"):
        run(some, per_call, independent(count=9))


def test_other_measurement_scopes_are_kept_apart_and_not_added_up():
    calls = three_calls(10, 20, 30)
    supported = token_total(count=60, calls_observed=3, calls_in_scope=3)
    end_to_end = independent(count=45, measurement_scope=MeasurementScope.END_TO_END_REQUEST)
    subject = run(calls, supported, end_to_end, budget=output_budget(60))
    assert [t.count for t in subject.resources.token_totals] == [60, 45]
    item = assessment(subject)
    assert (item.observed, item.compliance) == (60, BudgetCompliance.WITHIN_LIMIT)


@pytest.mark.parametrize(
    "roles", [(ConsumerRole.REPORT_GENERATION,), tuple(ConsumerRole)], ids=["narrower", "broader"]
)
def test_a_total_over_other_roles_cannot_establish_compliance(roles):
    total = independent(roles=roles)
    item = assessment(run((), total, coverage=UNAVAILABLE, budget=output_budget(60)))
    assert (item.observed, item.compliance) == (None, BudgetCompliance.UNCONFIRMED)


def test_generation_budgets_exclude_input_and_conversation_calls():
    calls = (
        inference(usage=usage(output_count=10)),
        inference(
            "inf-2", "reader", role=ConsumerRole.INPUT_PROCESSING, usage=usage(output_count=500)
        ),
        inference(
            "inf-3",
            "handler",
            role=ConsumerRole.CONVERSATION_HANDLING,
            usage=usage(output_count=500),
        ),
    )
    call_budget = equivalent_budget(
        matched_dimensions=(ResourceDimension.TOTAL_INFERENCE_CALLS,), limits=limits(calls=1)
    )
    item = assessment(run(calls, budget=call_budget))
    assert (item.observed, item.compliance) == (1, BudgetCompliance.WITHIN_LIMIT)

    generation = token_total(count=10)
    whole = token_total(roles=tuple(ConsumerRole), count=1010, calls_observed=3, calls_in_scope=3)
    subject = run(calls, generation, whole, budget=output_budget(60))
    item = assessment(subject)
    assert (item.observed, item.compliance) == (10, BudgetCompliance.WITHIN_LIMIT)
    assert set(subject.resources.token_totals[1].roles) == set(ConsumerRole)
    assert subject.inference_calls().value == 3


UNKNOWN_SCOPE = MeasurementScope.UNKNOWN
KNOWN_SCOPES = (MeasurementScope.PROVIDER_EXECUTION, MeasurementScope.END_TO_END_REQUEST)


def calls_of_scope(scope, *outputs):
    """Calls whose output usage has one measurement scope; ``None`` is unreported."""
    return tuple(
        inference(
            f"inf-{n}",
            usage=InferenceUsage(
                output_tokens=None if value is None else tokens(value, scope=scope)
            ),
        )
        for n, value in enumerate(outputs, start=1)
    )


def per_call_total(scope, coverage=COMPLETE, count=60, observed=3, in_scope=3):
    return token_total(
        coverage=coverage,
        count=count,
        calls_observed=observed,
        calls_in_scope=in_scope,
        measurement_scope=scope,
    )


@pytest.mark.parametrize("limit", [61, 60, 59], ids=["below", "equal", "above"])
def test_complete_unknown_scope_totals_leave_compliance_unconfirmed(limit):
    calls = calls_of_scope(UNKNOWN_SCOPE, 10, 20, 30)
    subject = run(calls, per_call_total(UNKNOWN_SCOPE), budget=output_budget(limit))
    item = assessment(subject)
    assert item.compliance is BudgetCompliance.UNCONFIRMED
    assert (item.observed, item.coverage) == (None, UNAVAILABLE)


@pytest.mark.parametrize(
    "outputs, totals",
    [
        ((10, 20, None), (per_call_total(UNKNOWN_SCOPE, PARTIAL, 30, 2, 3),)),
        ((None, None, None), (independent(PARTIAL, 500, measurement_scope=UNKNOWN_SCOPE),)),
        ((500, None, None), ()),
    ],
    ids=["partial-per-call", "partial-independent", "single-call"],
)
def test_unknown_scope_evidence_does_not_establish_exceedance(outputs, totals):
    calls = calls_of_scope(UNKNOWN_SCOPE, *outputs)
    subject = run(calls, *totals, budget=output_budget(29))
    assert assessment(subject).compliance is BudgetCompliance.UNCONFIRMED
    assert DeviationCode.BUDGET_EXCEEDED not in {d.code for d in find_deviations(subject)}


def test_unknown_scope_measurements_are_preserved_as_recorded():
    total = per_call_total(UNKNOWN_SCOPE)
    subject = run(calls_of_scope(UNKNOWN_SCOPE, 10, 20, 30), total, budget=output_budget(59))
    kept = subject.resources.token_totals[0]
    assert (kept.count, kept.coverage, kept.basis) == (60, COMPLETE, TotalBasis.PER_CALL)
    assert (kept.source, kept.measurement_scope) == (SOURCE, UNKNOWN_SCOPE)
    assert [c.usage.output_tokens.count for c in subject.inferences] == [10, 20, 30]
    assert {c.usage.output_tokens.scope for c in subject.inferences} == {UNKNOWN_SCOPE}


@pytest.mark.parametrize("scope", KNOWN_SCOPES)
@pytest.mark.parametrize("basis", list(TotalBasis))
@pytest.mark.parametrize(
    "coverage, limit, expected",
    [
        (COMPLETE, 60, BudgetCompliance.WITHIN_LIMIT),
        (COMPLETE, 59, BudgetCompliance.EXCEEDED),
        (PARTIAL, 60, BudgetCompliance.UNCONFIRMED),
        (PARTIAL, 29, BudgetCompliance.EXCEEDED),
    ],
)
def test_known_scope_evidence_keeps_its_meaning(scope, basis, coverage, limit, expected):
    outputs = (10, 20, 30) if coverage is COMPLETE else (10, 20, None)
    if basis is TotalBasis.PER_CALL:
        observed = 3 if coverage is COMPLETE else 2
        total = per_call_total(scope, coverage, sum(outputs[:observed]), observed, 3)
        calls = calls_of_scope(scope, *outputs)
    else:
        total = independent(coverage, 60 if coverage is COMPLETE else 30, measurement_scope=scope)
        calls = calls_of_scope(scope, None, None, None)
    assert assessment(run(calls, total, budget=output_budget(limit))).compliance is expected


@pytest.mark.parametrize(
    "known, unknown_outputs, unknown_totals, expected",
    [
        (
            independent(count=40),
            (None, None, None),
            (independent(PARTIAL, 500, measurement_scope=UNKNOWN_SCOPE),),
            (40, BudgetCompliance.WITHIN_LIMIT),
        ),
        (
            independent(count=40),
            (500, None, None),
            (),
            (40, BudgetCompliance.WITHIN_LIMIT),
        ),
        (
            independent(PARTIAL, 40),
            (10, 20, 30),
            (per_call_total(UNKNOWN_SCOPE),),
            (40, BudgetCompliance.UNCONFIRMED),
        ),
        (
            independent(count=70),
            (10, 20, 30),
            (per_call_total(UNKNOWN_SCOPE),),
            (70, BudgetCompliance.EXCEEDED),
        ),
    ],
    ids=["unknown-total", "unknown-call", "known-partial", "known-exceeded"],
)
def test_unknown_scope_observations_do_not_override_applicable_evidence(
    known, unknown_outputs, unknown_totals, expected
):
    calls = calls_of_scope(UNKNOWN_SCOPE, *unknown_outputs)
    subject = run(calls, known, *unknown_totals, budget=output_budget(60))
    item = assessment(subject)
    assert (item.observed, item.compliance) == expected


@pytest.mark.parametrize("limit", [61, 59], ids=["below", "above"])
def test_totals_of_a_broader_accounting_scope_confirm_nothing(limit):
    broader = independent(roles=tuple(ConsumerRole))
    subject = run((), broader, coverage=UNAVAILABLE, budget=output_budget(limit))
    assert assessment(subject).compliance is BudgetCompliance.UNCONFIRMED


@pytest.mark.parametrize(
    "limit, expected",
    [(3, BudgetCompliance.WITHIN_LIMIT), (2, BudgetCompliance.EXCEEDED)],
)
def test_call_limits_do_not_depend_on_measurement_scope(limit, expected):
    budget = equivalent_budget(
        matched_dimensions=(ResourceDimension.TOTAL_INFERENCE_CALLS,), limits=limits(calls=limit)
    )
    subject = run(calls_of_scope(UNKNOWN_SCOPE, 10, 20, 30), budget=budget)
    item = assessment(subject)
    assert (item.observed, item.compliance) == (3, expected)


GENERATION_ONLY = (ConsumerRole.REPORT_GENERATION,)


def test_a_total_without_a_measurement_scope_confirms_nothing():
    empty = token_total(
        count=0, calls_observed=0, calls_in_scope=0, source=None, measurement_scope=None
    )
    subject = run((), empty, budget=output_budget(60))
    kept = subject.resources.token_totals[0]
    assert (kept.count, kept.coverage, kept.measurement_scope) == (0, COMPLETE, None)
    item = assessment(subject)
    assert (item.compliance, item.observed) == (BudgetCompliance.UNCONFIRMED, None)
    known = run((), empty, independent(count=0), budget=output_budget(60))
    assert assessment(known).compliance is BudgetCompliance.WITHIN_LIMIT


@pytest.mark.parametrize("coverage", [PARTIAL, COMPLETE])
@pytest.mark.parametrize(
    "calls",
    [(), (inference("inf-other", "reader", role=ConsumerRole.INPUT_PROCESSING),)],
    ids=["no-calls", "only-calls-outside-the-scope"],
)
def test_positive_independent_totals_over_a_known_empty_scope_are_rejected(coverage, calls):
    with pytest.raises(ValueError, match="contradicts"):
        run(calls, independent(coverage, 61), budget=output_budget(60))


@pytest.mark.parametrize("coverage", [PARTIAL, MeasurementCoverage.UNAVAILABLE])
def test_independent_totals_stand_unless_the_scope_is_provably_empty(coverage):
    assert run((), independent(PARTIAL, 61), coverage=coverage)
    assert run((), independent(PARTIAL, 0))
    assert run((), independent(count=0))
    assert run(three_calls(None, None, None), independent(PARTIAL, 61))


@pytest.mark.parametrize(
    "part",
    [
        independent(count=100, roles=GENERATION_ONLY),
        independent(PARTIAL, 100, roles=GENERATION_ONLY),
        independent(count=100, includes_unsuccessful=False),
    ],
    ids=["complete-fewer-roles", "partial-fewer-roles", "successful-calls-only"],
)
def test_a_contained_total_cannot_exceed_a_complete_broader_one(part):
    with pytest.raises(ValueError, match="contained total exceeds"):
        run((), part, independent(count=50), coverage=UNAVAILABLE)


@pytest.mark.parametrize(
    "first, second",
    [
        (independent(count=50, roles=GENERATION_ONLY), independent(count=50)),
        (
            independent(count=100, roles=GENERATION_ONLY, source=MeasurementSource.LOCALLY_OBSERVED),
            independent(count=50),
        ),
        (
            independent(
                count=100,
                roles=GENERATION_ONLY,
                measurement_scope=MeasurementScope.END_TO_END_REQUEST,
            ),
            independent(count=50),
        ),
        (
            independent(
                count=100,
                roles=(ConsumerRole.REPORT_GENERATION, ConsumerRole.INPUT_PROCESSING),
            ),
            independent(count=50),
        ),
        (
            independent(count=100, roles=GENERATION_ONLY),
            independent(count=50, includes_unsuccessful=False),
        ),
        (independent(count=100, roles=GENERATION_ONLY), independent(PARTIAL, 50)),
    ],
    ids=[
        "within",
        "other-source",
        "other-scope",
        "overlapping-roles",
        "not-contained-calls",
        "partial-superset",
    ],
)
def test_totals_without_a_demonstrated_contradiction_are_accepted(first, second):
    assert run((), first, second, coverage=UNAVAILABLE)
