"""Model lifecycle, measurements and failure-state tests of LocalModelProvider (CRA-41).

Everything is observed through ``generate``, ``release`` and the runtime doubles: how many
models were loaded, which were alive at the time, and what each response reports.
"""

import dataclasses
import types

import pytest
from runtime_doubles import (
    BASIC,
    CONFIG_TEXT,
    MODEL,
    MODEL_ID,
    PROMPT,
    SAMPLING,
    UNAVAILABLE,
    UNDECLARED,
    request_for,
    system,
)
from synthetic_models import REV_A, REV_B, REV_C, make_snapshot

import src.models.provider as provider_module
from src.contracts.configuration import ModelCatalog, ModelCatalogEntry
from src.contracts.models import (
    InferenceFailure,
    InferenceFailureCategory,
    InferenceOutcome,
    InferenceParameters,
    InferenceUsage,
    MeasurementScope,
    MeasurementSource,
    ModelProvider,
    ModelReference,
)
from src.contracts.trace import ConsumerRole, InferenceEvidence
from src.models import AttentionImplementation, LocalExecutionConfig, LocalModelProvider, Precision

OTHER = ModelReference("huggingface", "org/model-b", REV_B)
OTHER_REVISION = ModelReference("huggingface", MODEL_ID, REV_C)
SECRET = "/private/path password=hunter2"


class OutOfMemoryError(RuntimeError):
    pass


class DeviceOutOfMemoryError(OutOfMemoryError):
    """A backend-specific subclass."""


@pytest.fixture
def provider(tmp_path):
    root = tmp_path / "lifecycle-cache"
    root.mkdir()
    for model in (MODEL, OTHER, OTHER_REVISION):
        make_snapshot(root, model.model_id, model.revision, config_text=CONFIG_TEXT)
    catalog = ModelCatalog(
        "lifecycle",
        "1.0.0",
        (
            ModelCatalogEntry("a", MODEL, True),
            ModelCatalogEntry("b", OTHER, True),
            ModelCatalogEntry("c", OTHER_REVISION, True),
        ),
    )
    return LocalModelProvider(
        catalog,
        LocalExecutionConfig(root, "cuda:0", Precision.BF16, AttentionImplementation.EAGER),
    )


def succeed(provider, *args, **kwargs):
    response = provider.generate(request_for(*args, **kwargs))
    assert response.outcome is InferenceOutcome.SUCCESS
    return response


def fail(provider, code, *args, **kwargs):
    response = provider.generate(request_for(*args, **kwargs))
    assert response.outcome is InferenceOutcome.FAILED
    assert response.failure.provider_error_code == code
    return response


def loads(behavior):
    return behavior.events.count("model")


def alive(behavior):
    return [ref() is not None for ref in behavior.model_refs]


# --- D11: lazy loading -------------------------------------------------------------------


def test_construction_and_capabilities_load_nothing_and_the_first_request_loads(
    provider, behavior
):
    provider.get_capabilities(MODEL)
    assert behavior.events == [] and behavior.runtime_loads == 0
    succeed(provider)
    assert loads(behavior) == 1


@pytest.mark.parametrize(
    "request_",
    [
        request_for(InferenceParameters(max_output_tokens=16)),
        request_for(dataclasses.replace(BASIC, stop_sequences=("x",))),
        request_for(messages=(system("x"),)),
        request_for(model=UNDECLARED),
        request_for(InferenceParameters(max_output_tokens=4096, do_sample=False)),
    ],
    ids=["implicit", "unsupported-parameter", "role", "undeclared", "context"],
)
def test_rejected_requests_load_no_model_and_keep_a_healthy_resident(
    provider, behavior, request_
):
    assert provider.generate(request_).outcome is not InferenceOutcome.SUCCESS
    assert loads(behavior) == 0
    succeed(provider)
    assert provider.generate(request_).outcome is not InferenceOutcome.SUCCESS
    succeed(provider)
    assert loads(behavior) == 1 and alive(behavior) == [True]


# --- D12: compatible reuse ---------------------------------------------------------------


def test_reuse_ignores_request_local_parameters_and_keeps_them_isolated(provider, behavior):
    behavior.inherited["temperature"] = 0.3
    succeed(provider, SAMPLING)
    assert behavior.effective_config["temperature"] == 0.7
    succeed(provider, BASIC)
    assert behavior.effective_config["do_sample"] is False
    assert behavior.effective_config["temperature"] != 0.7  # Nothing leaks between requests.
    assert behavior.config_after_generate == behavior.config_at_load
    assert loads(behavior) == 1


def test_reused_and_fresh_models_give_the_same_evidence(provider, behavior):
    first, second = succeed(provider), succeed(provider)
    assert first.parameter_outcomes == second.parameter_outcomes
    assert first.effective_parameters == second.effective_parameters
    assert first.effective_model == second.effective_model == MODEL


def test_an_unconfirmed_state_stays_unconfirmed_on_reuse(provider, behavior):
    behavior.report["dtype"] = UNAVAILABLE
    first, second = succeed(provider), succeed(provider)
    assert first.parameter_outcomes == second.parameter_outcomes
    assert "weight_precision" not in second.effective_parameters.provider_options


def test_the_same_model_id_at_another_revision_is_not_reused(provider, behavior):
    succeed(provider)
    succeed(provider, model=OTHER_REVISION)
    assert loads(behavior) == 2 and alive(behavior) == [False, True]
    assert REV_C in behavior.model_args[0][0] and REV_A not in behavior.model_args[0][0]


def test_another_execution_configuration_is_not_reused(provider, behavior):
    # The configuration is fixed per provider; this guards the compatibility key itself.
    succeed(provider)
    provider._config = dataclasses.replace(provider._config, device="cuda:1")
    succeed(provider)
    assert loads(behavior) == 2 and behavior.model_device == "cuda:1"
    provider._config = dataclasses.replace(provider._config)  # Equal, not identical.
    succeed(provider)
    assert loads(behavior) == 2


# --- D13: single residency and switching -------------------------------------------------


def test_switching_releases_the_previous_model_before_loading(provider, behavior):
    for model in (MODEL, OTHER, MODEL):
        assert succeed(provider, model=model).effective_model == model
    assert loads(behavior) == 3  # Going back reloads: nothing is cached on the side.
    assert behavior.live_models_at_load == [0, 0, 0]
    assert alive(behavior) == [False, False, True]


def test_a_model_kept_by_a_reference_cycle_is_collected_before_the_next_load(provider, behavior):
    behavior.on_model_load = lambda model: setattr(model, "cycle", model)
    succeed(provider)
    succeed(provider, model=OTHER)
    assert behavior.live_models_at_load == [0, 0]


def test_a_switch_request_rejected_before_loading_keeps_the_resident(provider, behavior):
    succeed(provider)
    over = InferenceParameters(max_output_tokens=4096, do_sample=False)
    response = provider.generate(request_for(over, model=OTHER))
    assert response.failure.category is InferenceFailureCategory.CONTEXT_LIMIT_EXCEEDED
    succeed(provider)
    assert loads(behavior) == 1


@pytest.mark.parametrize("stage,code", [("model", "model_load_failed"),
                                        ("to", "device_placement_failed")])
def test_a_failed_replacement_leaves_no_resident_and_restores_nothing(
    provider, behavior, stage, code
):
    succeed(provider)
    behavior.fail[stage] = RuntimeError(SECRET)
    fail(provider, code, model=OTHER)
    assert loads(behavior) == 2  # One attempt: no retry, fallback or restoration.
    assert not any(alive(behavior))
    behavior.fail.clear()
    succeed(provider)
    assert loads(behavior) == 3 and behavior.live_models_at_load == [0, 0, 0]


# --- D14: explicit release ---------------------------------------------------------------


def test_release_is_safe_when_empty_and_repeated_and_the_next_request_reloads(
    provider, behavior
):
    assert provider.release() is None
    succeed(provider)
    assert provider.release() is None and provider.release() is None
    assert alive(behavior) == [False]
    succeed(provider)
    assert loads(behavior) == 2


def test_release_belongs_to_the_concrete_provider_only():
    assert not hasattr(ModelProvider, "release")


def test_an_uncertain_release_is_reported_blocks_loading_and_recovers(provider, behavior):
    retained = []
    behavior.on_model_load = retained.append
    succeed(provider)
    for _ in range(2):
        failure = provider.release()
        assert isinstance(failure, InferenceFailure)
        assert failure.category is InferenceFailureCategory.PROVIDER_ERROR
        assert failure.provider_error_code == "release_failed"
    for model in (OTHER, MODEL):  # Neither replaced nor reused.
        response = fail(provider, "release_failed", model=model)
        assert response.usage.duration is None and response.effective_model is None
    assert loads(behavior) == 1
    retained.clear()
    assert provider.release() is None
    behavior.on_model_load = lambda model: None
    succeed(provider, model=OTHER)
    assert behavior.live_models_at_load == [0, 0]


def test_an_uncertain_switch_does_not_load_a_second_model(provider, behavior):
    retained = []
    behavior.on_model_load = retained.append
    succeed(provider)
    fail(provider, "release_failed", model=OTHER)
    assert loads(behavior) == 1
    retained.clear()
    succeed(provider, model=OTHER)  # The next request repeats the check by itself.
    assert loads(behavior) == 2


def test_release_after_a_failure_is_safe(provider, behavior):
    behavior.fail["generate"] = RuntimeError("boom")
    fail(provider, "generation_failed")
    assert provider.release() is None and alive(behavior) == [False]


# --- D18/D19: failures and resident state ------------------------------------------------


@pytest.mark.parametrize("error", [OutOfMemoryError(SECRET), DeviceOutOfMemoryError(SECRET),
                                   MemoryError()])
@pytest.mark.parametrize("stage,code", [("model", "model_load_failed"),
                                        ("to", "device_placement_failed"),
                                        ("generate", "generation_failed")])
def test_resource_exhaustion_is_classified_by_stage_and_leaves_no_resident(
    provider, behavior, stage, code, error
):
    behavior.fail[stage] = error
    response = fail(provider, code)
    assert response.failure.category is InferenceFailureCategory.RESOURCE_EXHAUSTED
    assert "hunter2" not in response.failure.description
    assert loads(behavior) == 1 and behavior.events.count("generate") <= 1  # No retry.
    assert not any(alive(behavior))


def test_out_of_memory_text_alone_is_not_classified_as_exhaustion(provider, behavior):
    behavior.fail["generate"] = RuntimeError("CUDA out of memory")
    response = fail(provider, "generation_failed")
    assert response.failure.category is InferenceFailureCategory.PROVIDER_ERROR


@pytest.mark.parametrize("parameters", [BASIC, SAMPLING], ids=["greedy", "seeded"])
@pytest.mark.parametrize("stage", ["generate", "decode"])
def test_a_failure_during_execution_discards_the_resident(provider, behavior, stage, parameters):
    succeed(provider, parameters)
    behavior.fail[stage] = RuntimeError("boom")
    assert provider.generate(request_for(parameters)).outcome is InferenceOutcome.FAILED
    assert alive(behavior) == [False]
    behavior.fail.clear()
    succeed(provider, parameters)
    assert loads(behavior) == 2 and behavior.live_models_at_load == [0, 0]


@pytest.mark.parametrize("stage", ["capture", "seed_cpu", "seed_cuda", "restore_cuda"])
def test_a_random_state_failure_discards_the_resident(provider, behavior, stage):
    succeed(provider)
    behavior.fail[stage] = RuntimeError("boom")
    assert provider.generate(request_for(SAMPLING)).outcome is InferenceOutcome.FAILED
    assert alive(behavior) == [False]


@pytest.mark.parametrize("stage", ["template", "tokenize"])
def test_a_failure_before_execution_keeps_the_resident(provider, behavior, stage):
    succeed(provider)
    behavior.fail[stage] = ValueError("boom")
    assert provider.generate(request_for()).outcome is InferenceOutcome.FAILED
    behavior.fail.clear()
    succeed(provider)
    assert loads(behavior) == 1


def test_losing_the_offline_state_keeps_the_resident_but_runs_nothing(
    provider, behavior, monkeypatch
):
    succeed(provider)
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    fail(provider, "offline_not_established")
    assert behavior.events.count("generate") == 1
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    succeed(provider)
    assert loads(behavior) == 1


def test_a_model_with_a_mismatched_effective_state_is_never_published(provider, behavior):
    behavior.report["attention"] = "sdpa"
    fail(provider, "effective_attention_mismatch")
    assert alive(behavior) == [False]
    behavior.report.clear()
    succeed(provider)
    assert loads(behavior) == 2


def test_an_interrupted_generation_is_not_reused(provider, behavior):
    succeed(provider)
    behavior.fail["generate"] = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        provider.generate(request_for())
    behavior.fail.clear()
    assert provider.release() is None
    succeed(provider)
    assert loads(behavior) == 2 and behavior.live_models_at_load == [0, 0]


def test_the_original_failure_is_reported_when_its_cleanup_is_uncertain(provider, behavior):
    retained = []
    behavior.on_model_load = retained.append
    behavior.fail["generate"] = RuntimeError("boom")
    fail(provider, "generation_failed")  # Not masked by the failed release.
    assert provider.release().provider_error_code == "release_failed"


# --- D15-D17: measurements ---------------------------------------------------------------


class ClockedEvents(list):
    """Event log whose stages advance a fake monotonic clock."""

    COST = {"tokenizer": 1000.0, "template": 500.0, "tokenize": 250.0, "model": 100.0,
            "to": 50.0, "generate": 2.5, "decode": 25.0}

    def __init__(self):
        super().__init__()
        self.now = 0.0

    def append(self, stage):
        self.now += self.COST.get(stage, 0.0)
        super().append(stage)


@pytest.fixture
def clock(behavior, monkeypatch):
    behavior.events = ClockedEvents()
    # Only ``perf_counter`` exists: any other clock would fail.
    fake = types.SimpleNamespace(perf_counter=lambda: behavior.events.now)
    monkeypatch.setattr(provider_module, "time", fake)
    return behavior.events


def test_token_counts_come_from_the_tokenized_input_and_the_generated_ids(provider, behavior):
    behavior.prompt_ids, behavior.new_ids = list(range(11)), [7, 8, 9, 2]
    behavior.decoded = "x"  # Special tokens are skipped in the text but were generated.
    usage = succeed(provider).usage
    assert usage.input_tokens.count == 11 and usage.output_tokens.count == 4
    assert usage.total_tokens is None


def test_every_measurement_states_local_observation_of_the_provider_execution(provider, behavior):
    usage = succeed(provider).usage
    for measurement in (usage.input_tokens, usage.output_tokens, usage.duration):
        assert measurement.source is MeasurementSource.LOCALLY_OBSERVED
        assert measurement.scope is MeasurementScope.PROVIDER_EXECUTION


def test_an_empty_continuation_is_an_observed_zero(provider, behavior):
    behavior.new_ids, behavior.decoded = [], ""
    assert succeed(provider).usage.output_tokens.count == 0


@pytest.mark.parametrize("parameters", [BASIC, SAMPLING], ids=["greedy", "seeded"])
def test_duration_covers_only_the_generation_call_loaded_or_reused(provider, clock, parameters):
    assert succeed(provider, parameters).usage.duration.seconds == 2.5
    assert succeed(provider, parameters).usage.duration.seconds == 2.5


def test_the_provider_clock_is_monotonic():
    assert provider_module.time.get_clock_info("perf_counter").monotonic


def test_failures_report_only_what_was_observed(provider, behavior, clock):
    def usage(parameters=BASIC):
        return provider.generate(request_for(parameters)).usage

    assert usage(InferenceParameters(max_output_tokens=16)) == InferenceUsage()
    over = usage(InferenceParameters(max_output_tokens=4096, do_sample=False))
    assert over.input_tokens.count == len(behavior.prompt_ids)
    assert over.output_tokens is None and over.duration is None

    behavior.fail["tokenize"] = ValueError("boom")
    assert usage() == InferenceUsage()
    del behavior.fail["tokenize"]
    for stage in ("model", "generate"):
        behavior.fail[stage] = RuntimeError("boom")
        observed = usage()
        assert observed.input_tokens.count == len(behavior.prompt_ids)
        assert observed.output_tokens is None and observed.duration is None
        del behavior.fail[stage]
    behavior.fail["decode"] = ValueError("boom")
    observed = usage()
    assert observed.output_tokens.count == 2 and observed.duration.seconds == 2.5


def test_measurements_do_not_carry_over_between_requests(provider, behavior):
    succeed(provider)
    behavior.fail["tokenize"] = ValueError("boom")
    assert provider.generate(request_for()).usage == InferenceUsage()


def test_measurements_reach_the_existing_trace_evidence_unchanged(provider, behavior):
    response = succeed(provider)
    evidence = InferenceEvidence.from_response(
        response, run_id="run-1", consumer_id="agent-1", role=ConsumerRole.REPORT_GENERATION
    )
    assert evidence.usage == response.usage
    assert PROMPT.strip() not in repr(evidence)
