"""Contract tests for usage measurements (synthetic data only)."""

from dataclasses import FrozenInstanceError

import pytest

from src.contracts.models import (
    DurationMeasurement,
    InferenceUsage,
    MeasurementScope,
    MeasurementSource,
    TokenMeasurement,
)

SOURCE = MeasurementSource.PROVIDER_REPORTED
SCOPE = MeasurementScope.PROVIDER_EXECUTION


def test_provenance_values_are_stable():
    assert [item.value for item in MeasurementSource] == ["provider_reported", "locally_observed"]
    assert [item.value for item in MeasurementScope] == [
        "provider_execution",
        "end_to_end_request",
        "unknown",
    ]


def test_missing_measurements_are_explicit():
    usage = InferenceUsage()
    assert (usage.input_tokens, usage.output_tokens, usage.total_tokens, usage.duration) == (
        None,
        None,
        None,
        None,
    )


def test_zero_is_an_observed_value():
    usage = InferenceUsage(
        output_tokens=TokenMeasurement(0, SOURCE, SCOPE),
        duration=DurationMeasurement(0.0, SOURCE, SCOPE),
    )
    assert usage.output_tokens.count == 0
    assert usage.duration.seconds == 0.0


def test_each_measurement_has_its_own_provenance_and_scope():
    usage = InferenceUsage(
        input_tokens=TokenMeasurement(10, SOURCE, SCOPE),
        duration=DurationMeasurement(
            1.5, MeasurementSource.LOCALLY_OBSERVED, MeasurementScope.END_TO_END_REQUEST
        ),
    )
    assert usage.input_tokens.source is MeasurementSource.PROVIDER_REPORTED
    assert usage.duration.source is MeasurementSource.LOCALLY_OBSERVED
    assert usage.duration.scope is MeasurementScope.END_TO_END_REQUEST


def test_total_tokens_need_not_be_the_sum():
    usage = InferenceUsage(
        input_tokens=TokenMeasurement(10, SOURCE, SCOPE),
        output_tokens=TokenMeasurement(5, SOURCE, SCOPE),
        total_tokens=TokenMeasurement(18, SOURCE, SCOPE),
    )
    assert usage.total_tokens.count == 18


@pytest.mark.parametrize(
    ("count", "error"), [(-1, ValueError), (True, TypeError), (1.0, TypeError), (None, TypeError)]
)
def test_token_counts_are_non_negative_integers(count, error):
    with pytest.raises(error):
        TokenMeasurement(count, SOURCE, SCOPE)


@pytest.mark.parametrize(
    ("seconds", "error"),
    [
        (-0.1, ValueError),
        (float("inf"), ValueError),
        (float("nan"), ValueError),
        (False, TypeError),
        ("1", TypeError),
        (None, TypeError),
    ],
)
def test_durations_are_finite_and_non_negative(seconds, error):
    with pytest.raises(error):
        DurationMeasurement(seconds, SOURCE, SCOPE)


def test_provenance_and_nested_types_are_required():
    with pytest.raises(TypeError):
        TokenMeasurement(1, "provider_reported", SCOPE)
    with pytest.raises(TypeError):
        DurationMeasurement(1.0, SOURCE, None)
    with pytest.raises(TypeError):
        InferenceUsage(input_tokens=10)
    with pytest.raises(TypeError):
        InferenceUsage(duration=TokenMeasurement(1, SOURCE, SCOPE))
    with pytest.raises(FrozenInstanceError):
        TokenMeasurement(1, SOURCE, SCOPE).count = 2
