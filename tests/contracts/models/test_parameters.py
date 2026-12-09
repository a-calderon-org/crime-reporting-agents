"""Contract tests for inference parameters and outcomes (synthetic data only)."""

from dataclasses import FrozenInstanceError, fields

import pytest

from src.contracts.models import (
    COMMON_PARAMETER_NAMES,
    InferenceParameters,
    ParameterOutcome,
    ParameterStatus,
)
from src.domain import FrozenMap


def test_nothing_is_set_by_default():
    parameters = InferenceParameters()
    assert all(getattr(parameters, name) is None for name in COMMON_PARAMETER_NAMES)
    assert parameters.provider_options == FrozenMap()
    assert isinstance(parameters.provider_options, FrozenMap)
    assert parameters.stated() == ()


def test_common_names_match_the_fields():
    declared = {item.name for item in fields(InferenceParameters)}
    assert declared == set(COMMON_PARAMETER_NAMES) | {"provider_options"}


def test_zero_false_empty_and_neutral_values_are_kept():
    parameters = InferenceParameters(
        temperature=0,
        top_k=0,
        repetition_penalty=1.0,
        frequency_penalty=0.0,
        presence_penalty=-0.5,
        seed=0,
        do_sample=False,
        stop_sequences=[],
    )
    assert parameters.temperature == 0 and type(parameters.temperature) is int
    assert parameters.top_k == 0
    assert parameters.seed == 0
    assert parameters.do_sample is False
    assert parameters.stop_sequences == ()
    assert ("stop_sequences", False) in parameters.stated()
    assert parameters.top_p is None


def test_temperature_zero_does_not_decide_sampling():
    assert InferenceParameters(temperature=0.0).do_sample is None


@pytest.mark.parametrize(
    "changes",
    [
        {"temperature": -0.1},
        {"top_p": 0},
        {"top_p": 1.01},
        {"top_k": -1},
        {"repetition_penalty": 0},
        {"max_output_tokens": 0},
        {"stop_sequences": ["ok", ""]},
        {"temperature": float("nan")},
        {"top_p": float("inf")},
        {"repetition_penalty": float("inf")},
        {"frequency_penalty": float("-inf")},
        {"presence_penalty": float("nan")},
    ],
)
def test_structurally_invalid_values_are_rejected(changes):
    with pytest.raises(ValueError):
        InferenceParameters(**changes)


@pytest.mark.parametrize(
    "name",
    [
        "temperature",
        "top_p",
        "top_k",
        "repetition_penalty",
        "frequency_penalty",
        "presence_penalty",
        "max_output_tokens",
        "seed",
    ],
)
@pytest.mark.parametrize("value", [True, "1"])
def test_booleans_and_strings_are_not_numbers(name, value):
    with pytest.raises(TypeError):
        InferenceParameters(**{name: value})


@pytest.mark.parametrize(
    "changes",
    [
        {"top_k": 1.0},
        {"do_sample": 0},
        {"stop_sequences": "stop"},
        {"stop_sequences": [1]},
        {"provider_options": None},
        {"provider_options": [("a", 1)]},
        {"provider_options": {"a": {1, 2}}},
    ],
)
def test_wrong_types_are_rejected(changes):
    with pytest.raises(TypeError):
        InferenceParameters(**changes)


def test_provider_options_are_copied_deeply():
    source = {"beam": {"widths": [1, 2]}}
    stops = ["###"]
    parameters = InferenceParameters(stop_sequences=stops, provider_options=source)
    source["beam"]["widths"].append(3)
    source["added"] = True
    stops.append("END")

    assert parameters.stop_sequences == ("###",)
    assert dict(parameters.provider_options) == {"beam": FrozenMap({"widths": [1, 2]})}
    with pytest.raises(TypeError):
        parameters.provider_options["added"] = 1
    with pytest.raises(FrozenInstanceError):
        parameters.temperature = 1.0
    hash(parameters)


def test_default_option_mappings_share_no_mutable_state():
    with pytest.raises(TypeError):
        InferenceParameters().provider_options["a"] = 1
    assert InferenceParameters().provider_options == FrozenMap()


@pytest.mark.parametrize("name", ["temperature", "Top_P", "max-output-tokens", "seed"])
def test_options_cannot_redefine_common_parameters(name):
    with pytest.raises(ValueError, match="redefines"):
        InferenceParameters(provider_options={name: 1})


@pytest.mark.parametrize(
    "options",
    [
        {"api_key": "synthetic"},
        {"hf_token": "synthetic"},
        {"token": "synthetic"},
        {"client_secret": "synthetic"},
        {"headers": {"Authorization": "synthetic"}},
        {"extra": ["Bearer synthetic-token-value"]},
        {"endpoint": "https://user:synthetic@example.invalid/v1"},
        {"query": "api_key=synthetic"},
    ],
)
def test_visible_credentials_are_rejected_without_being_echoed(options):
    with pytest.raises(ValueError, match="credentials") as error:
        InferenceParameters(provider_options=options)
    assert "synthetic" not in str(error.value)


def test_token_id_options_are_not_mistaken_for_credentials():
    options = {"eos_token_id": 2, "pad_token_id": 0, "max_tokens_per_chunk": 8}
    assert dict(InferenceParameters(provider_options=options).provider_options) == options


def test_a_null_option_is_rejected():
    with pytest.raises(ValueError, match="omit"):
        InferenceParameters(provider_options={"beam": None})


def test_value_lookup_distinguishes_the_two_namespaces():
    parameters = InferenceParameters(top_k=5, provider_options={"beam": 2})
    assert parameters.value_of("top_k") == 5
    assert parameters.value_of("beam", provider_specific=True) == 2
    assert parameters.value_of("seed") is None
    assert parameters.stated() == (("top_k", False), ("beam", True))
    with pytest.raises(ValueError):
        parameters.value_of("beam")


def test_parameter_statuses_have_stable_values():
    assert [status.value for status in ParameterStatus] == [
        "applied",
        "adjusted",
        "unsupported",
        "unconfirmed",
        "not_applicable",
    ]


@pytest.mark.parametrize(
    ("status", "requested", "effective"),
    [
        (ParameterStatus.APPLIED, 0.3, 0.3),
        (ParameterStatus.APPLIED, None, 0.7),
        (ParameterStatus.ADJUSTED, 0.0, 0.01),
        (ParameterStatus.UNSUPPORTED, 0.3, None),
        (ParameterStatus.UNCONFIRMED, 0.3, None),
        (ParameterStatus.UNCONFIRMED, None, None),
        (ParameterStatus.NOT_APPLICABLE, 0.3, None),
        (ParameterStatus.NOT_APPLICABLE, None, None),
    ],
)
def test_valid_status_and_value_combinations(status, requested, effective):
    outcome = ParameterOutcome("temperature", status, requested, effective)
    assert outcome.requested_value == requested
    assert outcome.effective_value == effective


@pytest.mark.parametrize(
    ("status", "requested", "effective"),
    [
        (ParameterStatus.APPLIED, 0.3, None),
        (ParameterStatus.APPLIED, 0.3, 0.5),
        (ParameterStatus.ADJUSTED, 0.3, 0.3),
        (ParameterStatus.ADJUSTED, None, 0.3),
        (ParameterStatus.ADJUSTED, 0.3, None),
        (ParameterStatus.UNSUPPORTED, None, None),
        (ParameterStatus.UNSUPPORTED, 0.3, 0.3),
        (ParameterStatus.UNCONFIRMED, 0.3, 0.3),
        (ParameterStatus.NOT_APPLICABLE, 0.3, 0.3),
    ],
)
def test_invalid_status_and_value_combinations(status, requested, effective):
    with pytest.raises(ValueError):
        ParameterOutcome("temperature", status, requested, effective)


def test_booleans_do_not_match_numbers_in_outcomes():
    adjusted = ParameterOutcome(
        "flag", ParameterStatus.ADJUSTED, True, 1, provider_specific=True
    )
    assert adjusted.effective_value == 1
    with pytest.raises(ValueError):
        ParameterOutcome("flag", ParameterStatus.APPLIED, True, 1, provider_specific=True)


def test_outcome_names_state_their_namespace():
    with pytest.raises(ValueError):
        ParameterOutcome("beam", ParameterStatus.UNCONFIRMED)
    with pytest.raises(ValueError):
        ParameterOutcome("temperature", ParameterStatus.UNCONFIRMED, provider_specific=True)
    assert ParameterOutcome(
        "beam", ParameterStatus.UNCONFIRMED, 4, provider_specific=True
    ).provider_specific


def test_outcome_values_are_validated_and_frozen():
    with pytest.raises(TypeError):
        ParameterOutcome("top_k", ParameterStatus.APPLIED, None, True)
    with pytest.raises(ValueError):
        ParameterOutcome("top_p", ParameterStatus.UNSUPPORTED, 2.0)
    stops = ["###"]
    outcome = ParameterOutcome("stop_sequences", ParameterStatus.APPLIED, stops, ["###"])
    stops.append("END")
    assert outcome.requested_value == ("###",)


def test_outcomes_reject_credentials_and_wrong_status_types():
    with pytest.raises(ValueError, match="credentials"):
        ParameterOutcome(
            "api_key", ParameterStatus.UNSUPPORTED, "synthetic", provider_specific=True
        )
    with pytest.raises(ValueError, match="credentials"):
        ParameterOutcome("seed", ParameterStatus.UNCONFIRMED, detail="password=synthetic")
    with pytest.raises(TypeError):
        ParameterOutcome("seed", "unconfirmed")
