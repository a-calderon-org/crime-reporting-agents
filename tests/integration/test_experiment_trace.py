"""INT-07 and INT-09: experiment definition, execution trace and computational budget."""

from dataclasses import replace

import pytest
from synthetic_integration import (
    AUTHORIZED,
    BUDGET,
    CASE,
    CONDITION,
    CONVERSATION_STATE,
    EXPERIMENT,
    IDENTITY,
    MODEL,
    OTHER_MODEL,
    OUTPUT_LIMIT,
    OUTPUT_TOKENS,
    PARAMETERS,
    SCOPE,
    SOURCE,
    execution_record,
    output_total,
)

from src.contracts.configuration import ResourceLimits
from src.contracts.models import (
    InferenceFailure,
    InferenceFailureCategory,
    InferenceOutcome,
    InferenceUsage,
    MeasurementScope,
    TokenMeasurement,
)
from src.contracts.trace import (
    AuthorizedConfiguration,
    BudgetCompliance,
    ConsumerRole,
    DeviationCode,
    ExecutionOutcome,
    InferenceEvidence,
    MeasurementCoverage,
    ResourceEvidence,
    find_deviations,
    validate_execution_identity,
    validate_execution_record,
)


def _codes(record):
    return {deviation.code for deviation in find_deviations(record, (CASE,))}


def _with_output(record, counts, scope=SCOPE):
    """The record's inferences with the given per-call output measurements."""
    return tuple(
        replace(
            item,
            usage=InferenceUsage()
            if count is None
            else InferenceUsage(output_tokens=TokenMeasurement(count, SOURCE, scope)),
        )
        for item, count in zip(record.inferences, counts)
    )


def _output_assessment(record):
    (assessment,) = record.budget_assessments()
    return assessment


# --- INT-07: experiment and execution trace compatibility ----------------------------


def test_execution_record_is_attributable_to_its_experimental_condition():
    record = execution_record()
    validate_execution_record(record, EXPERIMENT, (CASE,), (CONVERSATION_STATE,))

    assert (record.identity.experiment_id, record.identity.condition_id) == (
        EXPERIMENT.experiment_id,
        CONDITION.condition_id,
    )
    assert record.identity.dataset == CONDITION.dataset
    assert record.configuration == AuthorizedConfiguration.from_condition(
        CONDITION, EXPERIMENT.model_catalog
    )
    assert find_deviations(record, (CASE,)) == ()


def test_identity_for_another_condition_or_seed_is_rejected():
    with pytest.raises(ValueError, match="unknown condition"):
        validate_execution_identity(replace(IDENTITY, condition_id="absent"), EXPERIMENT)
    with pytest.raises(ValueError, match="seed"):
        validate_execution_identity(replace(IDENTITY, experiment_seed=99), EXPERIMENT)


def test_configuration_snapshot_must_match_the_intended_experiment():
    loosened = replace(AUTHORIZED, budget=replace(BUDGET, limits=ResourceLimits(None, None, 999)))
    record = execution_record(configuration=loosened)
    with pytest.raises(ValueError, match="differs from the declared condition"):
        validate_execution_record(record, EXPERIMENT)


def test_observed_conditions_stay_distinct_from_requested_ones():
    """A technically successful run whose effective model differs is a deviation."""
    record = execution_record()
    drifted = tuple(replace(item, effective_model=OTHER_MODEL) for item in record.inferences)
    record = execution_record(inferences=drifted)

    validate_execution_record(record, EXPERIMENT, (CASE,), (CONVERSATION_STATE,))
    assert record.outcome is ExecutionOutcome.SUCCESS
    assert {item.requested_model for item in record.inferences} == {MODEL}
    assert DeviationCode.EFFECTIVE_MODEL_DIFFERS in _codes(record)


def test_technical_success_does_not_establish_experimental_compliance():
    record = execution_record()
    record = execution_record(
        inferences=_with_output(record, (200, 200, 200)),
        resources=ResourceEvidence(
            MeasurementCoverage.COMPLETE,
            MeasurementCoverage.COMPLETE,
            (output_total(600),),
        ),
    )
    assert record.outcome is ExecutionOutcome.SUCCESS
    assert _output_assessment(record).compliance is BudgetCompliance.EXCEEDED
    assert DeviationCode.BUDGET_EXCEEDED in _codes(record)


# --- INT-09: inference usage and budget compatibility --------------------------------


def test_complete_applicable_evidence_establishes_compliance():
    assessment = _output_assessment(execution_record())
    assert assessment.limit == OUTPUT_LIMIT
    assert assessment.observed == OUTPUT_TOKENS * 3
    assert assessment.coverage is MeasurementCoverage.COMPLETE
    assert assessment.compliance is BudgetCompliance.WITHIN_LIMIT


def test_partial_evidence_can_establish_exceedance():
    base = execution_record()
    record = execution_record(
        inferences=_with_output(base, (OUTPUT_LIMIT + 1, None, None)),
        resources=ResourceEvidence(MeasurementCoverage.PARTIAL, MeasurementCoverage.COMPLETE),
    )
    assert _output_assessment(record).compliance is BudgetCompliance.EXCEEDED


def test_missing_evidence_does_not_fabricate_compliance():
    base = execution_record()
    record = execution_record(
        inferences=_with_output(base, (None, None, None)),
        resources=ResourceEvidence(MeasurementCoverage.COMPLETE, MeasurementCoverage.COMPLETE),
    )
    assessment = _output_assessment(record)
    assert assessment.observed is None
    assert assessment.compliance is BudgetCompliance.UNCONFIRMED


def test_unknown_measurement_scope_neither_confirms_nor_exceeds():
    base = execution_record()
    unknown = MeasurementScope.UNKNOWN
    record = execution_record(
        inferences=_with_output(base, (OUTPUT_LIMIT + 1, 1, 1), unknown),
        resources=ResourceEvidence(
            MeasurementCoverage.COMPLETE,
            MeasurementCoverage.COMPLETE,
            (output_total(OUTPUT_LIMIT + 3, scope=unknown),),
        ),
    )
    assert _output_assessment(record).compliance is BudgetCompliance.UNCONFIRMED


def test_additional_inference_roles_stay_outside_the_generation_budget():
    base = execution_record()
    processing = InferenceEvidence(
        run_id=base.identity.run_id,
        inference_request_id="inference-processing",
        consumer_id="input_processor",
        role=ConsumerRole.INPUT_PROCESSING,
        requested_model=MODEL,
        outcome=InferenceOutcome.FAILED,
        requested_parameters=PARAMETERS,
        usage=InferenceUsage(output_tokens=TokenMeasurement(10 * OUTPUT_LIMIT, SOURCE, SCOPE)),
        failure=InferenceFailure(InferenceFailureCategory.TIMEOUT, "Synthetic timeout."),
    )
    record = execution_record(inferences=(processing,) + base.inferences)

    assert record.inference_calls().value == 4
    assert record.inference_calls(ConsumerRole.REPORT_GENERATION).value == 3
    assert _output_assessment(record).compliance is BudgetCompliance.WITHIN_LIMIT
