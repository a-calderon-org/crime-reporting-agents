"""Tests of LocalModelProvider with synthetic catalogs, caches and runtime test doubles.

Only the runtime loader (``_load_runtime``) is replaced; the provider's own
authorization, request validation, loading decisions and response construction
are the real implementation. No GPU, weights, runtime library or network is used.
"""

import dataclasses
import gc
import inspect
import sys
import types
import weakref
from contextlib import contextmanager
from pathlib import Path

import pytest
from synthetic_models import REV_A, REV_B, make_snapshot

import src.models.provider as provider_module
from src.contracts.configuration import ModelCatalog, ModelCatalogEntry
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
    ModelRequest,
    ModelResponse,
    ParameterStatus,
    SupportStatus,
)
from src.models import LocalExecutionConfig, LocalModelProvider, Precision

MODEL_ID = "org/model-a"
MODEL = ModelReference("huggingface", MODEL_ID, REV_A)
DISABLED = ModelReference("huggingface", "org/model-b", REV_B)
UNDECLARED = ModelReference("huggingface", "org/model-c", REV_A)
PROMPT = "  Report: \n\tstolen bicycle, 5th Ave.  \n"
CATALOG = ModelCatalog(
    "test_catalog",
    "1.0.0",
    (ModelCatalogEntry("alpha", MODEL, True), ModelCatalogEntry("off", DISABLED, False)),
)
BASIC = InferenceParameters(max_output_tokens=16, do_sample=False)


# --- Runtime test doubles ----------------------------------------------------------------

# Inherited generation configuration of the fake model: Transformers 4.46.3 defaults
# for the fields that influence generation-mode selection (GenerationConfig).
DEFAULT_GENERATION_CONFIG = {
    "do_sample": False,
    "num_beams": 1,
    "num_return_sequences": 1,
    "return_dict_in_generate": False,
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 50,
    "penalty_alpha": None,
    "constraints": None,
    "force_words_ids": None,
    "prompt_lookup_num_tokens": None,
    "dola_layers": None,
    "early_stopping": False,
    "num_beam_groups": 1,
    "diversity_penalty": 0.0,
    "length_penalty": 1.0,
    "repetition_penalty": 1.0,
    "max_new_tokens": None,
}


def generation_mode(cfg):
    """Mode selection as documented by GenerationConfig.get_generation_mode (4.46.3)."""
    if cfg["constraints"] is not None or cfg["force_words_ids"] is not None:
        mode = "constrained_beam_search"
    elif cfg["num_beams"] == 1:
        if cfg["do_sample"] is False:
            if (cfg["top_k"] or 0) > 1 and (cfg["penalty_alpha"] or 0) > 0:
                mode = "contrastive_search"
            else:
                mode = "greedy_search"
        else:
            mode = "sample"
    elif cfg["num_beam_groups"] > 1:
        mode = "group_beam_search"
    else:
        mode = "beam_sample" if cfg["do_sample"] else "beam_search"
    if mode in ("greedy_search", "sample"):
        if cfg["prompt_lookup_num_tokens"] is not None:
            mode = "assisted_generation"
        if cfg["dola_layers"] is not None:
            mode = "dola_generation"
    return mode


class GenerateOutput:
    """Stand-in for a ModelOutput: indexing by integer returns the first field."""

    def __init__(self, sequences):
        self.sequences = sequences

    def __getitem__(self, index):
        return (self.sequences,)[index]


class FakeIds:
    def __init__(self, n):
        self.shape = (1, n)
        self.devices = []

    def to(self, device):
        self.devices.append(device)
        return self


class Behavior:
    """Mutable switchboard and call recorder shared by the doubles."""

    def __init__(self):
        self.events = []
        self.fail = {}  # stage -> exception instance
        self.template = "{{ chat }}"
        self.prompt_ids = [1, 2, 3]
        self.new_ids = [7, 8]
        self.decoded = "generated text  \n"
        self.tokenizer_args = None
        self.model_args = None
        self.template_call = None
        self.generate_kwargs = None
        self.decode_call = None
        self.model_device = None
        self.eval_called = False
        self.inference_mode_active = False
        self.generated_in_inference_mode = None
        self.input_ids = None
        self.refs = []
        self.inherited = dict(DEFAULT_GENERATION_CONFIG)
        self.effective_config = None
        self.mode = None
        self.beam_only_warnings = []

    def maybe_fail(self, stage):
        if stage in self.fail:
            error = self.fail[stage]
            raise type(error)(*error.args)  # Fresh instance: no retained traceback.


def build_runtime(b: Behavior):
    class Tokenizer:
        chat_template = None

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            b.events.append("tokenizer")
            b.tokenizer_args = (args, kwargs)
            b.maybe_fail("tokenizer")
            tokenizer = cls()
            tokenizer.chat_template = b.template
            b.refs.append(weakref.ref(tokenizer))
            return tokenizer

        def apply_chat_template(self, conversation, **kwargs):
            b.events.append("template")
            b.template_call = (conversation, kwargs)
            b.maybe_fail("template")
            b.input_ids = FakeIds(len(b.prompt_ids))
            return {"input_ids": b.input_ids, "attention_mask": FakeIds(len(b.prompt_ids))}

        def decode(self, tokens, **kwargs):
            b.events.append("decode")
            b.decode_call = (list(tokens), kwargs)
            b.maybe_fail("decode")
            return b.decoded

    class Model:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            b.events.append("model")
            b.model_args = (args, kwargs)
            b.maybe_fail("model")
            model = cls()
            b.refs.append(weakref.ref(model))
            return model

        def to(self, device):
            b.events.append("to")
            b.model_device = device
            b.maybe_fail("to")
            return self

        def eval(self):
            b.events.append("eval")
            b.eval_called = True
            return self

        def generate(self, **kwargs):
            b.events.append("generate")
            b.generate_kwargs = kwargs
            b.generated_in_inference_mode = b.inference_mode_active
            b.maybe_fail("generate")
            # Request-local configuration: kwargs update a copy of the inherited one.
            cfg = dict(b.inherited)
            cfg.update({k: v for k, v in kwargs.items() if k in cfg})
            b.effective_config = cfg
            b.mode = generation_mode(cfg)
            if cfg["num_beams"] == 1:
                neutral = {"early_stopping": False, "num_beam_groups": 1,
                           "diversity_penalty": 0.0, "length_penalty": 1.0}
                b.beam_only_warnings = [k for k, v in neutral.items() if cfg[k] != v]
            if b.mode == "constrained_beam_search" and cfg["num_beams"] < 2:
                raise RuntimeError("constrained beam search requires multiple beams")
            sequences = [b.prompt_ids + b.new_ids]
            if cfg["return_dict_in_generate"]:
                return GenerateOutput(sequences)
            return sequences

    class Torch:
        bfloat16 = "bfloat16-dtype"

        @staticmethod
        @contextmanager
        def inference_mode():
            b.inference_mode_active = True
            try:
                yield
            finally:
                b.inference_mode_active = False

    return provider_module._Runtime(Torch, Tokenizer, Model)


class OfflineModules:
    """Fake already-initialized Hub and Transformers modules with adjustable state."""

    def __init__(self, monkeypatch):
        self.monkeypatch = monkeypatch
        self.constants = types.ModuleType("huggingface_hub.constants")
        self.constants.HF_HUB_OFFLINE = True
        self.hub = types.ModuleType("huggingface_hub")
        self.hub.constants = self.constants
        self.utils = types.ModuleType("transformers.utils")
        self.utils.is_offline_mode = lambda: True
        self.transformers = types.ModuleType("transformers")
        self.transformers.utils = self.utils

    def install(self):
        for name, module in (
            ("huggingface_hub", self.hub),
            ("huggingface_hub.constants", self.constants),
            ("transformers", self.transformers),
            ("transformers.utils", self.utils),
        ):
            self.monkeypatch.setitem(sys.modules, name, module)

    def hub_online(self):
        self.constants.HF_HUB_OFFLINE = False

    def transformers_online(self):
        self.utils.is_offline_mode = lambda: False


@pytest.fixture
def offline(monkeypatch):
    modules = OfflineModules(monkeypatch)
    modules.install()
    return modules


@pytest.fixture
def behavior(monkeypatch, offline):
    b = Behavior()
    runtime = build_runtime(b)
    b.runtime_loads = 0
    b.offline = offline

    def load():
        b.runtime_loads += 1
        return runtime

    monkeypatch.setattr(provider_module, "_load_runtime", load)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    return b


@pytest.fixture
def cache(tmp_path):
    root = tmp_path / "cache"
    root.mkdir()
    make_snapshot(root, MODEL_ID, REV_A)
    make_snapshot(root, "org/model-b", REV_B)
    return root


@pytest.fixture
def provider(cache):
    return LocalModelProvider(CATALOG, LocalExecutionConfig(cache, "cuda:0", Precision.BF16))


def request_for(parameters=BASIC, messages=None, model=MODEL, request_id="req-1"):
    messages = messages or (ModelMessage(MessageRole.USER, PROMPT),)
    return ModelRequest(request_id, model, tuple(messages), parameters)


def assert_unsupported(response, category, behavior=None):
    assert response.outcome is InferenceOutcome.UNSUPPORTED
    assert response.failure.category is category
    assert response.content is None and response.effective_model is None
    assert response.finish_reason is None
    if behavior is not None:
        assert behavior.events == []  # Nothing loaded, nothing executed.


# --- 7.1 Construction and conformance ----------------------------------------------------


def test_config_is_explicit_immutable_and_validated(tmp_path):
    config = LocalExecutionConfig(tmp_path, "cuda:0", Precision.BF16)
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.device = "cuda:1"
    for args in (("cuda",), ("cpu",), ("auto",), ("cuda:x",), ("cuda:0 ",), ("mps",)):
        with pytest.raises(ValueError):
            LocalExecutionConfig(tmp_path, args[0], Precision.BF16)
    for precision in ("fp16", "bf16", None):
        with pytest.raises(ValueError):
            LocalExecutionConfig(tmp_path, "cuda:0", precision)
    with pytest.raises(TypeError):
        LocalExecutionConfig("cache", "cuda:0", Precision.BF16)
    with pytest.raises(TypeError):
        LocalExecutionConfig(tmp_path, 0, Precision.BF16)
    with pytest.raises(TypeError):
        LocalExecutionConfig(tmp_path)  # No implicit device or precision.


def test_provider_requires_catalog_and_config(tmp_path):
    config = LocalExecutionConfig(tmp_path, "cuda:0", Precision.BF16)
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
    provider = LocalModelProvider(CATALOG, LocalExecutionConfig(tmp_path, "cuda:0", Precision.BF16))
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
    assert caps.role_support(MessageRole.USER) is SupportStatus.SUPPORTED
    assert caps.role_support(MessageRole.SYSTEM) is SupportStatus.UNSUPPORTED
    assert caps.role_support(MessageRole.ASSISTANT) is SupportStatus.UNSUPPORTED
    assert caps.parameter_support("max_output_tokens") is SupportStatus.SUPPORTED
    assert caps.parameter_support("do_sample") is SupportStatus.SUPPORTED
    for name in ("temperature", "top_p", "top_k", "seed", "stop_sequences", "repetition_penalty"):
        assert caps.parameter_support(name) is SupportStatus.UNSUPPORTED
    assert caps.parameter_support("custom", provider_specific=True) is SupportStatus.UNKNOWN
    assert caps.max_context_tokens is None and caps.max_output_tokens is None
    assert caps.token_usage_reporting is SupportStatus.UNKNOWN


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
    missing = LocalModelProvider(CATALOG, LocalExecutionConfig(empty, "cuda:0", Precision.BF16))
    with pytest.raises(CapabilityLookupError) as caught:
        missing.get_capabilities(MODEL)
    assert caught.value.failure.category is InferenceFailureCategory.MODEL_UNAVAILABLE
    assert str(empty) not in caught.value.failure.description

    bad = tmp_path / "bad"
    bad.write_text("not a directory")
    invalid = LocalModelProvider(CATALOG, LocalExecutionConfig(bad, "cuda:0", Precision.BF16))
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
        {"local_files_only": True, "trust_remote_code": False, "torch_dtype": "bfloat16-dtype"},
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
    conversation, kwargs = behavior.template_call
    assert conversation == [{"role": "user", "content": PROMPT}]  # Unchanged, unstripped.
    assert kwargs == {
        "add_generation_prompt": True,
        "tokenize": True,
        "return_dict": True,
        "return_tensors": "pt",
    }  # Native template; no truncation or max_length requested.
    assert "truncation" not in kwargs and "max_length" not in kwargs
    assert behavior.eval_called and behavior.generated_in_inference_mode is True
    assert behavior.generate_kwargs["max_new_tokens"] == 16
    assert behavior.generate_kwargs["do_sample"] is False
    assert behavior.generate_kwargs["num_beams"] == 1
    assert behavior.generate_kwargs["num_return_sequences"] == 1
    assert set(behavior.generate_kwargs) == {
        "input_ids", "attention_mask", "max_new_tokens", *provider_module._GREEDY_GENERATION_ARGUMENTS,
    }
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


def test_parameter_evidence_and_absent_measurements(provider, behavior):
    response = provider.generate(request_for())
    outcomes = {o.name: o for o in response.parameter_outcomes}
    assert set(outcomes) == {"max_output_tokens", "do_sample"}
    assert all(o.status is ParameterStatus.APPLIED for o in outcomes.values())
    assert outcomes["max_output_tokens"].effective_value == 16
    assert outcomes["do_sample"].effective_value is False
    assert response.effective_parameters == InferenceParameters(max_output_tokens=16, do_sample=False)
    assert response.effective_parameters.temperature is None
    usage = response.usage
    assert usage.input_tokens is None and usage.output_tokens is None
    assert usage.total_tokens is None and usage.duration is None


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
    assert response.failure.unsupported_capability == "multi_message_conversation"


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
        (InferenceParameters(max_output_tokens=4, do_sample=True), "do_sample"),
        (InferenceParameters(max_output_tokens=4, do_sample=False, temperature=0.0), "temperature"),
        (InferenceParameters(max_output_tokens=4, do_sample=False, top_p=0.9), "top_p"),
        (InferenceParameters(max_output_tokens=4, do_sample=False, top_k=5), "top_k"),
        (InferenceParameters(max_output_tokens=4, do_sample=False, seed=1), "seed"),
        (InferenceParameters(max_output_tokens=4, do_sample=False, stop_sequences=("x",)), "stop_sequences"),
        (InferenceParameters(max_output_tokens=4, do_sample=False, repetition_penalty=1.1), "repetition_penalty"),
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
        max_output_tokens=4, do_sample=True, temperature=0.5, provider_options={"x": "y"}
    )
    response = provider.generate(request_for(parameters))
    assert {o.name for o in response.parameter_outcomes} == {"do_sample", "temperature", "x"}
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
    assert response.usage.output_tokens is None


def test_non_text_decode_result_fails(provider, behavior):
    behavior.decoded = 42
    response = provider.generate(request_for())
    assert response.failure.provider_error_code == "decoding_failed"


def test_missing_and_invalid_snapshots_are_returned_as_failures(tmp_path, behavior):
    root = tmp_path / "c"
    root.mkdir()
    provider = LocalModelProvider(CATALOG, LocalExecutionConfig(root, "cuda:0", Precision.BF16))
    response = provider.generate(request_for())
    assert response.failure.category is InferenceFailureCategory.MODEL_UNAVAILABLE
    assert str(root) not in response.failure.description
    file_root = tmp_path / "file"
    file_root.write_text("x")
    provider = LocalModelProvider(CATALOG, LocalExecutionConfig(file_root, "cuda:0", Precision.BF16))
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


# --- 7.7 Temporary resource ownership ----------------------------------------------------


def test_references_are_released_after_success(provider, behavior):
    provider.generate(request_for())
    gc.collect()
    assert len(behavior.refs) == 2 and all(ref() is None for ref in behavior.refs)
    assert vars(provider).keys() == {"_catalog", "_config"}


@pytest.mark.parametrize("stage", ["to", "template", "generate", "decode"])
def test_references_are_released_after_failure(provider, behavior, stage):
    behavior.fail[stage] = RuntimeError("boom")
    provider.generate(request_for())
    gc.collect()
    assert behavior.refs and all(ref() is None for ref in behavior.refs)


def test_sequential_requests_reload_and_do_not_reuse_models(provider, behavior):
    provider.generate(request_for(request_id="r1"))
    provider.generate(request_for(request_id="r2"))
    assert behavior.events.count("tokenizer") == 2 and behavior.events.count("model") == 2
    assert len(behavior.refs) == 4
    assert vars(provider).keys() == {"_catalog", "_config"}  # No cache or residency state.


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
    assert behavior.events.count("model") == 2


def test_environment_is_not_modified_and_state_is_not_repaired(provider, behavior, monkeypatch):
    import os

    behavior.offline.hub_online()
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    before = dict(os.environ)
    provider.generate(request_for())
    assert dict(os.environ) == before
    assert behavior.offline.constants.HF_HUB_OFFLINE is False  # Constant not mutated.


# --- Review corrections: output format and inherited decoding mode (B1, B2) ---------------


def test_structured_generation_output_inheritance_cannot_lose_the_continuation(
    provider, behavior
):
    behavior.inherited["return_dict_in_generate"] = True  # Inherited from model config.
    response = provider.generate(request_for())
    assert behavior.generate_kwargs["return_dict_in_generate"] is False  # Explicit tensor output.
    assert behavior.effective_config["return_dict_in_generate"] is False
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
        ({"force_words_ids": [[42]], "num_beams": 4}, "constrained_beam_search"),
        ({"constraints": [object()], "num_beams": 4}, "constrained_beam_search"),
        ({"dola_layers": "high"}, "dola_generation"),
        ({"prompt_lookup_num_tokens": 10}, "assisted_generation"),
        ({"penalty_alpha": 0.6, "top_k": 4}, "contrastive_search"),
    ],
)
def test_inherited_mode_selectors_cannot_replace_greedy_generation(
    provider, behavior, inherited, mode_without_fix
):
    behavior.inherited.update(inherited)
    unfixed = {**behavior.inherited, "do_sample": False, "num_beams": 1}
    assert generation_mode(unfixed) == mode_without_fix  # The inherited selector is real.
    response = provider.generate(request_for())
    assert response.outcome is InferenceOutcome.SUCCESS
    assert behavior.mode == "greedy_search"
    cfg = behavior.effective_config
    assert cfg["num_beams"] == 1 and cfg["do_sample"] is False
    assert cfg["num_return_sequences"] == 1
    assert behavior.generate_kwargs["max_new_tokens"] == 16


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
    assert behavior.mode == "greedy_search"
    assert behavior.beam_only_warnings == []  # Nothing left for validate() to flag.
    cfg = behavior.effective_config
    assert (cfg["early_stopping"], cfg["num_beam_groups"]) == (False, 1)
    assert (cfg["diversity_penalty"], cfg["length_penalty"]) == (0.0, 1.0)


def test_compatible_greedy_configuration_succeeds_and_native_settings_survive(
    provider, behavior
):
    behavior.inherited.update({"repetition_penalty": 1.1})
    snapshot = dict(behavior.inherited)
    request = request_for(InferenceParameters(max_output_tokens=7, do_sample=False))
    response = provider.generate(request)
    assert response.outcome is InferenceOutcome.SUCCESS and behavior.mode == "greedy_search"
    assert behavior.generate_kwargs["max_new_tokens"] == 7
    assert behavior.effective_config["repetition_penalty"] == 1.1  # Native setting preserved.
    assert "repetition_penalty" not in behavior.generate_kwargs
    assert behavior.inherited == snapshot  # The model's configuration is not mutated.


def test_greedy_arguments_never_forward_caller_options(provider, behavior):
    provider.generate(request_for())
    allowed = {"input_ids", "attention_mask", "max_new_tokens", *provider_module._GREEDY_GENERATION_ARGUMENTS}
    assert set(behavior.generate_kwargs) == allowed


def test_unsupported_selector_requests_remain_rejected_without_loading(provider, behavior):
    parameters = InferenceParameters(
        max_output_tokens=4, do_sample=False, provider_options={"force_words_ids": [[42]]}
    )
    response = provider.generate(request_for(parameters))
    assert_unsupported(response, InferenceFailureCategory.UNSUPPORTED_PARAMETER, behavior)
    assert response.failure.unsupported_parameter == "force_words_ids"
