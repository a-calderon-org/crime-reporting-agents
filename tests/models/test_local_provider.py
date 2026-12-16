"""Tests of LocalModelProvider with synthetic catalogs, caches and runtime test doubles.

Only the runtime loader (``_load_runtime``) is replaced; the provider's own
authorization, request validation, loading decisions and response construction
are the real implementation. No GPU, weights, runtime library or network is used.
The doubles live in ``runtime_doubles.py`` and the fixtures in ``conftest.py``.
"""

import dataclasses
import gc
import inspect
import sys
from pathlib import Path

import pytest
from runtime_doubles import (
    BASIC,
    CATALOG,
    DISABLED,
    MODEL,
    MODEL_ID,
    PROMPT,
    UNDECLARED,
    FakeGenerationConfig,
    FakeIds,
    GenerateOutput,
    Mode,
    OfflineModules,
    assert_unsupported,
    request_for,
)
from synthetic_models import REV_A, REV_B

import src.models.provider as provider_module
from src.contracts.models import (
    CapabilityLookupError,
    FinishReason,
    InferenceFailureCategory,
    InferenceOutcome,
    InferenceParameters,
    MessageRole,
    Modality,
    ModelMessage,
    ModelProvider,
    ModelReference,
    ModelResponse,
    ParameterStatus,
    SupportStatus,
)
from src.models import AttentionImplementation, LocalExecutionConfig, LocalModelProvider, Precision


# --- 7.1 Construction and conformance ----------------------------------------------------


def test_config_is_explicit_immutable_and_validated(tmp_path):
    config = LocalExecutionConfig(tmp_path, "cuda:0", Precision.BF16, AttentionImplementation.EAGER)
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.device = "cuda:1"
    for args in (("cuda",), ("cpu",), ("auto",), ("cuda:x",), ("cuda:0 ",), ("mps",)):
        with pytest.raises(ValueError):
            LocalExecutionConfig(tmp_path, args[0], Precision.BF16, AttentionImplementation.EAGER)
    for precision in ("fp16", "bf16", None):
        with pytest.raises(ValueError):
            LocalExecutionConfig(tmp_path, "cuda:0", precision, AttentionImplementation.EAGER)
    with pytest.raises(TypeError):
        LocalExecutionConfig("cache", "cuda:0", Precision.BF16, AttentionImplementation.EAGER)
    with pytest.raises(TypeError):
        LocalExecutionConfig(tmp_path, 0, Precision.BF16, AttentionImplementation.EAGER)
    with pytest.raises(TypeError):
        LocalExecutionConfig(tmp_path)  # No implicit device or precision.


def test_provider_requires_catalog_and_config(tmp_path):
    config = LocalExecutionConfig(tmp_path, "cuda:0", Precision.BF16, AttentionImplementation.EAGER)
    with pytest.raises(TypeError):
        LocalModelProvider({"catalog": 1}, config)
    with pytest.raises(TypeError):
        LocalModelProvider(CATALOG, "cuda:0")
    with pytest.raises(TypeError):
        LocalModelProvider(catalog=CATALOG)


def test_provider_conforms_structurally_and_loads_nothing(monkeypatch, tmp_path):
    def forbidden():
        raise AssertionError("runtime must not be loaded")

    monkeypatch.setattr(provider_module, "_load_runtime", forbidden)
    provider = LocalModelProvider(CATALOG, LocalExecutionConfig(tmp_path, "cuda:0", Precision.BF16, AttentionImplementation.EAGER))
    protocol: type = ModelProvider
    for name in ("get_capabilities", "generate"):
        expected = inspect.signature(getattr(protocol, name))
        actual = inspect.signature(getattr(provider, name))
        assert list(actual.parameters) == [p for p in expected.parameters if p != "self"]


# --- 7.2 Capabilities --------------------------------------------------------------------


def test_capabilities_are_conservative_and_load_no_weights(provider, monkeypatch):
    monkeypatch.setattr(
        provider_module, "_load_runtime", lambda: pytest.fail("runtime loaded for capabilities")
    )
    caps = provider.get_capabilities(MODEL)
    assert caps.input_modality_support(Modality.TEXT) is SupportStatus.SUPPORTED
    assert caps.output_modality_support(Modality.TEXT) is SupportStatus.SUPPORTED
    assert caps.input_modality_support(Modality.IMAGE) is SupportStatus.UNKNOWN
    # No role evidence exists for this model's template: only USER is declared.
    assert caps.role_support(MessageRole.USER) is SupportStatus.SUPPORTED
    assert caps.role_support(MessageRole.SYSTEM) is SupportStatus.UNKNOWN
    assert caps.role_support(MessageRole.ASSISTANT) is SupportStatus.UNKNOWN
    for name in ("max_output_tokens", "do_sample", "temperature", "top_p", "top_k", "seed",
                 "repetition_penalty"):
        assert caps.parameter_support(name) is SupportStatus.SUPPORTED
    for name in ("frequency_penalty", "presence_penalty", "stop_sequences"):
        assert caps.parameter_support(name) is SupportStatus.UNSUPPORTED
    assert caps.parameter_support("custom", provider_specific=True) is SupportStatus.UNKNOWN
    assert caps.max_context_tokens == 4096  # From the snapshot's config.json.
    assert caps.max_output_tokens is None
    assert caps.token_usage_reporting is SupportStatus.SUPPORTED  # Measured since CRA-41.


@pytest.mark.parametrize(
    "model,category",
    [
        (UNDECLARED, InferenceFailureCategory.MODEL_UNAVAILABLE),
        (DISABLED, InferenceFailureCategory.MODEL_UNAVAILABLE),
        (ModelReference("huggingface", MODEL_ID), InferenceFailureCategory.MODEL_UNAVAILABLE),
        (ModelReference("huggingface", "bad id", REV_A), InferenceFailureCategory.MODEL_UNAVAILABLE),
        (ModelReference("remote", MODEL_ID, REV_A), InferenceFailureCategory.UNSUPPORTED_CAPABILITY),
    ],
)
def test_capability_lookup_rejects_unauthorized_models(provider, model, category):
    with pytest.raises(CapabilityLookupError) as caught:
        provider.get_capabilities(model)
    assert caught.value.failure.category is category
    assert caught.value.__suppress_context__ and caught.value.__cause__ is None


def test_capability_lookup_missing_and_invalid_snapshots(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    missing = LocalModelProvider(CATALOG, LocalExecutionConfig(empty, "cuda:0", Precision.BF16, AttentionImplementation.EAGER))
    with pytest.raises(CapabilityLookupError) as caught:
        missing.get_capabilities(MODEL)
    assert caught.value.failure.category is InferenceFailureCategory.MODEL_UNAVAILABLE
    assert str(empty) not in caught.value.failure.description

    bad = tmp_path / "bad"
    bad.write_text("not a directory")
    invalid = LocalModelProvider(CATALOG, LocalExecutionConfig(bad, "cuda:0", Precision.BF16, AttentionImplementation.EAGER))
    with pytest.raises(CapabilityLookupError) as caught:
        invalid.get_capabilities(MODEL)
    assert caught.value.failure.category is InferenceFailureCategory.PROVIDER_ERROR
    assert str(bad) not in caught.value.failure.description


# --- 7.3 Local-only loading --------------------------------------------------------------


def test_loaders_receive_the_exact_snapshot_and_local_only_arguments(provider, behavior, cache):
    response = provider.generate(request_for())
    assert response.outcome is InferenceOutcome.SUCCESS
    snapshot = str((cache / "models--org--model-a" / "snapshots" / REV_A).resolve())
    assert behavior.tokenizer_args == ((snapshot,), {"local_files_only": True, "trust_remote_code": False})
    assert behavior.model_args == (
        (snapshot,),
        {
            "local_files_only": True,
            "trust_remote_code": False,
            "torch_dtype": "bfloat16-dtype",
            "attn_implementation": "eager",
        },
    )
    assert "device_map" not in behavior.model_args[1]
    assert behavior.model_device == "cuda:0"
    assert behavior.input_ids.devices == ["cuda:0"]
    assert behavior.events.index("tokenizer") < behavior.events.index("model")


def test_offline_prerequisite_fails_closed_before_runtime_import(provider, behavior, monkeypatch):
    monkeypatch.setattr(
        provider_module, "_load_runtime", lambda: pytest.fail("runtime imported while online")
    )
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
        monkeypatch.delenv(name)
        response = provider.generate(request_for())
        assert response.outcome is InferenceOutcome.FAILED
        assert response.failure.category is InferenceFailureCategory.PROVIDER_ERROR
        assert response.failure.provider_error_code == "offline_not_established"
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    assert provider.generate(request_for()).outcome is InferenceOutcome.FAILED
    assert behavior.events == []


def test_provider_never_modifies_the_offline_environment(provider, behavior, monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE")
    provider.generate(request_for())
    import os

    assert "HF_HUB_OFFLINE" not in os.environ


def test_runtime_unavailable_is_a_provider_error(provider, monkeypatch, behavior):
    def missing():
        raise ImportError("No module named 'torch' (/secret/path)")

    monkeypatch.setattr(provider_module, "_load_runtime", missing)
    response = provider.generate(request_for())
    assert response.outcome is InferenceOutcome.FAILED
    assert response.failure.category is InferenceFailureCategory.PROVIDER_ERROR
    assert response.failure.provider_error_code == "runtime_unavailable"
    assert "secret" not in response.failure.description and "torch" not in response.failure.description


def test_real_runtime_loader_reports_unavailable_without_installed_runtime(provider, monkeypatch):
    # Uses the real _load_runtime: with the runtime not installed (as in this suite)
    # the import fails and is reported, never raised.
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        response = provider.generate(request_for())
        assert response.failure.provider_error_code == "runtime_unavailable"
    else:
        pytest.skip("inference runtime installed; covered by test doubles only")


# --- 7.4 Basic generation ----------------------------------------------------------------


def test_successful_generation_preserves_input_and_returns_only_the_continuation(provider, behavior):
    request = request_for()
    response = provider.generate(request)
    assert isinstance(response, ModelResponse)
    conversation, kwargs = behavior.template_calls[0]
    assert conversation == [{"role": "user", "content": PROMPT}]  # Unchanged, unstripped.
    assert kwargs == {"add_generation_prompt": True, "tokenize": False}  # Native template.
    # The validated rendering is tokenized once: no extra special tokens, no truncation.
    assert [call for call in behavior.events if call == "tokenize"] == ["tokenize"]
    text, tokenize_kwargs = behavior.tokenize_call
    assert text == behavior.render(conversation)
    assert tokenize_kwargs == {
        "padding": False,
        "truncation": False,
        "max_length": None,
        "add_special_tokens": False,
        "return_tensors": "pt",
    }
    assert behavior.eval_called and behavior.generated_in_inference_mode is True
    # Only the inputs and one explicit request-local configuration reach generate().
    assert set(behavior.generate_kwargs) == {"input_ids", "attention_mask", "generation_config"}
    config = behavior.effective_config
    assert config["max_new_tokens"] == 16 and config["do_sample"] is False
    assert config["num_beams"] == 1 and config["num_return_sequences"] == 1
    assert behavior.decode_call == (
        [7, 8],
        {"skip_special_tokens": True, "clean_up_tokenization_spaces": False},
    )
    assert response.content == "generated text  \n"  # Whitespace preserved.
    assert response.request_id == "req-1"
    assert response.requested_model == MODEL and response.requested_parameters == BASIC
    assert response.outcome is InferenceOutcome.SUCCESS
    assert response.effective_model == MODEL
    assert response.finish_reason is FinishReason.UNKNOWN


def test_parameter_evidence_and_observed_measurements(provider, behavior):
    response = provider.generate(request_for())
    outcomes = {o.name: o for o in response.parameter_outcomes if not o.provider_specific}
    assert outcomes["max_output_tokens"].status is ParameterStatus.APPLIED
    assert outcomes["max_output_tokens"].effective_value == 16
    assert outcomes["do_sample"].status is ParameterStatus.APPLIED
    assert outcomes["do_sample"].effective_value is False
    assert response.requested_parameters == BASIC  # Requested parameters are untouched.
    assert response.effective_parameters.do_sample is False
    assert response.effective_parameters.max_output_tokens == 16
    usage = response.usage
    assert usage.input_tokens.count == len(behavior.prompt_ids)
    assert usage.output_tokens.count == len(behavior.new_ids)
    assert usage.duration is not None
    assert usage.total_tokens is None  # Never derived from the other two.


def test_empty_continuation_is_an_empty_string_not_missing(provider, behavior):
    behavior.new_ids, behavior.decoded = [], ""
    response = provider.generate(request_for())
    assert response.outcome is InferenceOutcome.SUCCESS and response.content == ""


# --- 7.5 Unsupported requests ------------------------------------------------------------


@pytest.mark.parametrize("role", [MessageRole.SYSTEM, MessageRole.ASSISTANT])
def test_non_user_message_is_unsupported(provider, behavior, role):
    response = provider.generate(request_for(messages=(ModelMessage(role, "x"),)))
    assert_unsupported(response, InferenceFailureCategory.UNSUPPORTED_CAPABILITY, behavior)
    assert response.failure.unsupported_capability == "message_role"


def test_multiple_messages_are_unsupported(provider, behavior):
    messages = (ModelMessage(MessageRole.USER, "a"), ModelMessage(MessageRole.USER, "b"))
    response = provider.generate(request_for(messages=messages))
    assert_unsupported(response, InferenceFailureCategory.UNSUPPORTED_CAPABILITY, behavior)
    assert response.failure.unsupported_capability == "message_sequence"


@pytest.mark.parametrize(
    "parameters",
    [
        InferenceParameters(max_output_tokens=4),
        InferenceParameters(do_sample=False),
        InferenceParameters(),
    ],
)
def test_missing_mandatory_conditions_are_not_reported_as_unsupported_parameters(
    provider, behavior, parameters
):
    response = provider.generate(request_for(parameters))
    assert_unsupported(response, InferenceFailureCategory.UNSUPPORTED_CAPABILITY, behavior)
    assert response.failure.unsupported_parameter is None
    assert response.parameter_outcomes == ()


@pytest.mark.parametrize(
    "parameters,name",
    [
        (InferenceParameters(max_output_tokens=4, do_sample=False, temperature=0.0), "temperature"),
        (InferenceParameters(max_output_tokens=4, do_sample=False, top_p=0.9), "top_p"),
        (InferenceParameters(max_output_tokens=4, do_sample=False, top_k=5), "top_k"),
        (InferenceParameters(max_output_tokens=4, do_sample=False, stop_sequences=("x",)), "stop_sequences"),
        (InferenceParameters(max_output_tokens=4, do_sample=False, frequency_penalty=0.1), "frequency_penalty"),
        (InferenceParameters(max_output_tokens=4, do_sample=False, presence_penalty=0.1), "presence_penalty"),
        (InferenceParameters(max_output_tokens=4, do_sample=False, provider_options={"custom": 1}), "custom"),
    ],
)
def test_unsupported_parameters_are_rejected_with_matching_outcomes(
    provider, behavior, parameters, name
):
    response = provider.generate(request_for(parameters))
    assert_unsupported(response, InferenceFailureCategory.UNSUPPORTED_PARAMETER, behavior)
    assert response.failure.unsupported_parameter == name
    outcome = next(o for o in response.parameter_outcomes if o.name == name)
    assert outcome.status is ParameterStatus.UNSUPPORTED and outcome.effective_value is None
    assert response.effective_parameters == InferenceParameters()


def test_every_unsupported_parameter_gets_an_outcome(provider, behavior):
    parameters = InferenceParameters(
        max_output_tokens=4,
        do_sample=False,
        temperature=0.5,
        stop_sequences=("x",),
        provider_options={"x": "y"},
    )
    response = provider.generate(request_for(parameters))
    assert {o.name for o in response.parameter_outcomes} == {"temperature", "stop_sequences", "x"}
    assert {o.name: o.provider_specific for o in response.parameter_outcomes}["x"] is True


def test_other_provider_identity_is_unsupported(provider, behavior):
    response = provider.generate(request_for(model=ModelReference("openai", "gpt", "r1")))
    assert_unsupported(response, InferenceFailureCategory.UNSUPPORTED_CAPABILITY, behavior)
    assert response.failure.unsupported_capability == "provider"


def test_no_native_chat_template_is_unsupported_and_loads_no_model(provider, behavior):
    behavior.template = None
    response = provider.generate(request_for())
    assert response.outcome is InferenceOutcome.UNSUPPORTED
    assert response.failure.unsupported_capability == "native_chat_template"
    assert "model" not in behavior.events and "template" not in behavior.events


@pytest.mark.parametrize("model", [UNDECLARED, DISABLED])
def test_unauthorized_models_load_nothing(provider, behavior, model):
    response = provider.generate(request_for(model=model))
    assert response.outcome is InferenceOutcome.FAILED
    assert response.failure.category is InferenceFailureCategory.MODEL_UNAVAILABLE
    assert behavior.events == []


# --- 7.6 Failures ------------------------------------------------------------------------


class OutOfMemoryError(RuntimeError):
    pass


SECRET = "/private/path password=hunter2 prompt-content"


@pytest.mark.parametrize(
    "stage,error,category,code",
    [
        ("tokenizer", OSError(SECRET), InferenceFailureCategory.MODEL_UNAVAILABLE, "tokenizer_load_failed"),
        ("tokenizer", ValueError(SECRET), InferenceFailureCategory.PROVIDER_ERROR, "tokenizer_load_failed"),
        ("model", FileNotFoundError(SECRET), InferenceFailureCategory.MODEL_UNAVAILABLE, "model_load_failed"),
        ("model", ValueError(SECRET), InferenceFailureCategory.PROVIDER_ERROR, "model_load_failed"),
        ("model", OutOfMemoryError(SECRET), InferenceFailureCategory.RESOURCE_EXHAUSTED, "model_load_failed"),
        ("to", RuntimeError(SECRET), InferenceFailureCategory.PROVIDER_ERROR, "device_placement_failed"),
        ("to", OutOfMemoryError(SECRET), InferenceFailureCategory.RESOURCE_EXHAUSTED, "device_placement_failed"),
        ("template", ValueError(SECRET), InferenceFailureCategory.PROVIDER_ERROR, "template_preparation_failed"),
        ("generate", RuntimeError(SECRET), InferenceFailureCategory.PROVIDER_ERROR, "generation_failed"),
        ("generate", OutOfMemoryError(SECRET), InferenceFailureCategory.RESOURCE_EXHAUSTED, "generation_failed"),
        ("generate", MemoryError(), InferenceFailureCategory.RESOURCE_EXHAUSTED, "generation_failed"),
        ("decode", UnicodeError(SECRET), InferenceFailureCategory.PROVIDER_ERROR, "decoding_failed"),
    ],
)
def test_backend_failures_are_structured_and_sanitized(
    provider, behavior, stage, error, category, code
):
    behavior.fail[stage] = error
    response = provider.generate(request_for())
    assert response.outcome is InferenceOutcome.FAILED
    assert response.failure.category is category
    assert response.failure.provider_error_code == code
    for leaked in ("private", "hunter2", "prompt-content", "password"):
        assert leaked not in response.failure.description
    assert response.content is None and response.effective_model is None
    assert response.finish_reason is None
    assert response.effective_parameters == InferenceParameters()
    assert response.parameter_outcomes == ()
    if stage == "decode":  # Generation completed: what was observed is kept.
        assert response.usage.output_tokens.count == 2
    else:
        assert response.usage.output_tokens is None and response.usage.duration is None


def test_non_text_decode_result_fails(provider, behavior):
    behavior.decoded = 42
    response = provider.generate(request_for())
    assert response.failure.provider_error_code == "decoding_failed"


def test_missing_and_invalid_snapshots_are_returned_as_failures(tmp_path, behavior):
    root = tmp_path / "c"
    root.mkdir()
    provider = LocalModelProvider(CATALOG, LocalExecutionConfig(root, "cuda:0", Precision.BF16, AttentionImplementation.EAGER))
    response = provider.generate(request_for())
    assert response.failure.category is InferenceFailureCategory.MODEL_UNAVAILABLE
    assert str(root) not in response.failure.description
    file_root = tmp_path / "file"
    file_root.write_text("x")
    provider = LocalModelProvider(CATALOG, LocalExecutionConfig(file_root, "cuda:0", Precision.BF16, AttentionImplementation.EAGER))
    assert provider.generate(request_for()).failure.category is InferenceFailureCategory.PROVIDER_ERROR
    assert behavior.events == []


def test_interruption_is_not_converted_into_a_response(provider, behavior):
    behavior.fail["generate"] = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        provider.generate(request_for())


def test_generate_rejects_non_requests(provider):
    with pytest.raises(TypeError):
        provider.generate("hello")
    with pytest.raises(TypeError):
        provider.get_capabilities("model")


# --- 7.7 Resource ownership (lifecycle: test_lifecycle.py) -------------------------------


def test_only_the_resident_outlives_a_successful_request(provider, behavior):
    provider.generate(request_for())
    gc.collect()
    assert len(behavior.refs) == 2 and all(ref() is not None for ref in behavior.refs)
    assert provider.release() is None
    gc.collect()
    assert all(ref() is None for ref in behavior.refs)


@pytest.mark.parametrize("stage", ["to", "template", "generate", "decode"])
def test_references_are_released_after_failure(provider, behavior, stage):
    behavior.fail[stage] = RuntimeError("boom")
    provider.generate(request_for())
    gc.collect()
    assert behavior.refs and all(ref() is None for ref in behavior.refs)


def test_sequential_compatible_requests_reuse_the_resident_model(provider, behavior):
    provider.generate(request_for(request_id="r1"))
    provider.generate(request_for(request_id="r2"))
    assert behavior.events.count("tokenizer") == 1 and behavior.events.count("model") == 1
    assert behavior.events.count("generate") == 2
    assert len(behavior.refs) == 2


def test_only_the_requested_model_is_loaded(provider, behavior):
    provider.generate(request_for())
    assert behavior.events.count("model") == 1 and behavior.events.count("tokenizer") == 1
    assert REV_B not in behavior.model_args[0][0]


def test_cache_is_not_modified(provider, behavior, cache):
    from synthetic_models import tree_state

    before = tree_state(cache)
    provider.generate(request_for())
    assert tree_state(cache) == before


# --- Effective offline state (targeted correction) ---------------------------------------


def assert_offline_rejected(response, behavior):
    assert response.outcome is InferenceOutcome.FAILED
    assert response.failure.category is InferenceFailureCategory.PROVIDER_ERROR
    assert response.failure.provider_error_code == "offline_not_established"
    assert "fresh Python process" in response.failure.description
    assert response.content is None and response.effective_model is None
    assert behavior.events == []  # Neither tokenizer nor model loading was invoked.


def test_correct_environment_and_effective_offline_state_succeeds(provider, behavior):
    assert provider.generate(request_for()).outcome is InferenceOutcome.SUCCESS
    assert behavior.runtime_loads == 1


def test_hub_initialized_online_is_rejected_before_runtime_initialization(provider, behavior):
    behavior.offline.hub_online()
    assert_offline_rejected(provider.generate(request_for()), behavior)
    assert behavior.runtime_loads == 0


def test_transformers_initialized_online_is_rejected_before_runtime_initialization(
    provider, behavior
):
    behavior.offline.transformers_online()
    assert_offline_rejected(provider.generate(request_for()), behavior)
    assert behavior.runtime_loads == 0


def test_both_initialized_online_before_environment_configuration(provider, behavior):
    behavior.offline.hub_online()
    behavior.offline.transformers_online()
    assert_offline_rejected(provider.generate(request_for()), behavior)
    assert behavior.runtime_loads == 0


@pytest.mark.parametrize("value", ["0", "true", "", "2"])
def test_invalid_environment_values_are_rejected_before_runtime_initialization(
    provider, behavior, monkeypatch, value
):
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
        monkeypatch.setenv(name, value)
        assert_offline_rejected(provider.generate(request_for()), behavior)
    assert behavior.runtime_loads == 0


def test_missing_environment_is_rejected_before_runtime_initialization(
    provider, behavior, monkeypatch
):
    monkeypatch.delenv("HF_HUB_OFFLINE")
    monkeypatch.delenv("TRANSFORMERS_OFFLINE")
    assert_offline_rejected(provider.generate(request_for()), behavior)
    assert behavior.runtime_loads == 0


def install_after_runtime_import(behavior, monkeypatch, *, hub=True, transformers=True):
    """Modules not yet imported at precheck; the runtime import initializes them."""
    for name in ("huggingface_hub", "huggingface_hub.constants", "transformers", "transformers.utils"):
        monkeypatch.delitem(sys.modules, name)
    inner = provider_module._load_runtime
    modules = OfflineModules(monkeypatch)
    modules.constants.HF_HUB_OFFLINE = hub
    modules.utils.is_offline_mode = lambda: transformers

    def load():
        modules.install()
        return inner()

    monkeypatch.setattr(provider_module, "_load_runtime", load)


def test_runtime_initialized_offline_by_the_import_is_accepted(provider, behavior, monkeypatch):
    install_after_runtime_import(behavior, monkeypatch)
    assert provider.generate(request_for()).outcome is InferenceOutcome.SUCCESS


@pytest.mark.parametrize("hub,transformers", [(False, True), (True, False), (False, False)])
def test_online_state_after_runtime_import_blocks_all_loading(
    provider, behavior, monkeypatch, hub, transformers
):
    install_after_runtime_import(behavior, monkeypatch, hub=hub, transformers=transformers)
    assert_offline_rejected(provider.generate(request_for()), behavior)
    assert behavior.runtime_loads == 1  # Imported, but no artifact was loaded.


def test_unavailable_effective_state_is_rejected(provider, behavior, monkeypatch):
    for name in ("huggingface_hub", "huggingface_hub.constants"):
        monkeypatch.setitem(sys.modules, name, None)  # Import raises ImportError.
    assert_offline_rejected(provider.generate(request_for()), behavior)


@pytest.mark.parametrize("reading", [None, "1", 1, "true"])
def test_indeterminate_hub_reading_is_rejected(provider, behavior, reading):
    behavior.offline.constants.HF_HUB_OFFLINE = reading
    assert_offline_rejected(provider.generate(request_for()), behavior)


def test_missing_hub_constant_and_failing_or_non_boolean_transformers_reading(
    provider, behavior, monkeypatch
):
    del behavior.offline.constants.HF_HUB_OFFLINE
    assert_offline_rejected(provider.generate(request_for()), behavior)
    behavior.offline.constants.HF_HUB_OFFLINE = True

    def failing():
        raise RuntimeError("/private/path secret=1")

    for reader in (failing, lambda: None, lambda: "yes"):
        behavior.offline.utils.is_offline_mode = reader
        response = provider.generate(request_for())
        assert_offline_rejected(response, behavior)
        assert "private" not in response.failure.description


def test_offline_failure_leaks_no_environment_contents(provider, behavior, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "sensitive-value")
    response = provider.generate(request_for())
    assert "sensitive" not in response.failure.description
    assert_offline_rejected(response, behavior)


def test_offline_runtime_is_reused_across_sequential_requests(provider, behavior):
    first = provider.generate(request_for(request_id="r1"))
    second = provider.generate(request_for(request_id="r2"))
    assert first.outcome is second.outcome is InferenceOutcome.SUCCESS
    assert behavior.events.count("generate") == 2 and behavior.events.count("model") == 1


def test_environment_is_not_modified_and_state_is_not_repaired(provider, behavior, monkeypatch):
    import os

    behavior.offline.hub_online()
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    before = dict(os.environ)
    provider.generate(request_for())
    assert dict(os.environ) == before
    assert behavior.offline.constants.HF_HUB_OFFLINE is False  # Constant not mutated.


# --- Review corrections: output format and inherited decoding mode (B1, B2) ---------------


def generation_mode(inherited):
    """Mode the backend would select for the inherited configuration alone."""
    return FakeGenerationConfig(**inherited).get_generation_mode()


def test_structured_generation_output_inheritance_cannot_lose_the_continuation(
    provider, behavior
):
    behavior.inherited["return_dict_in_generate"] = True  # Inherited from model config.
    response = provider.generate(request_for())
    assert behavior.effective_config["return_dict_in_generate"] is False  # Explicit tensor output.
    assert response.outcome is InferenceOutcome.SUCCESS
    assert behavior.decode_call[0] == [7, 8]  # Continuation only; prompt [1, 2, 3] excluded.
    assert response.content == "generated text  \n"  # Text and whitespace preserved.


def test_the_double_reproduces_the_original_continuation_loss(behavior):
    """Guard: a call that omits return_dict_in_generate=False loses the tokens."""
    behavior.inherited["return_dict_in_generate"] = True
    runtime = provider_module._load_runtime()
    model = runtime.model_class.from_pretrained("snapshot")
    output = model.generate(input_ids=FakeIds(3), max_new_tokens=2)
    assert isinstance(output, GenerateOutput)
    assert list(output[0][len(behavior.prompt_ids):]) == []  # The defect: batch axis sliced.


@pytest.mark.parametrize(
    "inherited,mode_without_fix",
    [
        ({"force_words_ids": [[42]], "num_beams": 4}, Mode.CONSTRAINED_BEAM_SEARCH),
        ({"constraints": [object()], "num_beams": 4}, Mode.CONSTRAINED_BEAM_SEARCH),
        ({"dola_layers": "high"}, Mode.DOLA_GENERATION),
        ({"prompt_lookup_num_tokens": 10}, Mode.ASSISTED_GENERATION),
        ({"penalty_alpha": 0.6, "top_k": 4}, Mode.CONTRASTIVE_SEARCH),
    ],
)
def test_inherited_mode_selectors_cannot_replace_greedy_generation(
    provider, behavior, inherited, mode_without_fix
):
    behavior.inherited.update(inherited)
    assert generation_mode({**inherited, "do_sample": False, "num_beams": 1}) == mode_without_fix
    response = provider.generate(request_for())
    assert response.outcome is InferenceOutcome.SUCCESS
    assert behavior.mode == Mode.GREEDY_SEARCH
    cfg = behavior.effective_config
    assert cfg["num_beams"] == 1 and cfg["do_sample"] is False
    assert cfg["num_return_sequences"] == 1
    assert cfg["max_new_tokens"] == 16


def test_original_constrained_beam_counterexample_succeeds(provider, behavior):
    behavior.inherited.update({"num_beams": 4, "force_words_ids": [[42]]})
    response = provider.generate(request_for())
    assert response.outcome is InferenceOutcome.SUCCESS
    assert behavior.effective_config["force_words_ids"] is None
    assert behavior.effective_config["num_beams"] == 1


def test_conflicting_inherited_beam_only_settings_are_neutralized(provider, behavior):
    behavior.inherited.update(
        {"num_beams": 4, "early_stopping": True, "length_penalty": 2.0,
         "num_beam_groups": 2, "diversity_penalty": 0.5}
    )
    response = provider.generate(request_for())
    assert response.outcome is InferenceOutcome.SUCCESS
    assert behavior.mode == Mode.GREEDY_SEARCH
    assert behavior.warnings == []  # Nothing left for validate() to flag.
    cfg = behavior.effective_config
    assert (cfg["early_stopping"], cfg["num_beam_groups"]) == (False, 1)
    assert (cfg["diversity_penalty"], cfg["length_penalty"]) == (0.0, 1.0)


def test_compatible_greedy_configuration_succeeds_and_native_settings_survive(
    provider, behavior
):
    behavior.inherited.update({"eos_token_id": [1, 107], "cache_implementation": "hybrid"})
    request = request_for(InferenceParameters(max_output_tokens=7, do_sample=False))
    response = provider.generate(request)
    assert response.outcome is InferenceOutcome.SUCCESS and behavior.mode == Mode.GREEDY_SEARCH
    assert behavior.effective_config["max_new_tokens"] == 7
    assert behavior.effective_config["eos_token_id"] == [1, 107]  # Native settings preserved.
    assert behavior.effective_config["cache_implementation"] == "hybrid"
    assert behavior.config_after_generate == behavior.config_at_load  # Model config not mutated.


def test_generation_arguments_never_forward_caller_options(provider, behavior):
    provider.generate(request_for())
    assert set(behavior.generate_kwargs) == {"input_ids", "attention_mask", "generation_config"}


def test_unsupported_selector_requests_remain_rejected_without_loading(provider, behavior):
    parameters = InferenceParameters(
        max_output_tokens=4, do_sample=False, provider_options={"force_words_ids": [[42]]}
    )
    response = provider.generate(request_for(parameters))
    assert_unsupported(response, InferenceFailureCategory.UNSUPPORTED_PARAMETER, behavior)
    assert response.failure.unsupported_parameter == "force_words_ids"
