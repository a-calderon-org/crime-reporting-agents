"""Controlled inference conditions of LocalModelProvider (CRA-40).

Runtime test doubles only: no GPU, weights, installed runtime package or network.
Behavior that only a real Transformers/PyTorch/CUDA execution can confirm is listed
in docs/architecture/local-inference.md for CRA-42.
"""

import types
from pathlib import Path

import pytest
from runtime_doubles import (
    BASIC,
    CATALOG,
    CONTEXT,
    GENERATION_CONFIG_4_46_3,
    MODEL,
    MODEL_ID,
    PROMPT,
    SAMPLING,
    SENTINEL,
    UNAVAILABLE,
    FakeGenerationConfig,
    Mode,
    assert_unsupported,
    assistant,
    outcomes_by_name,
    request_for,
    system,
    user,
)
from synthetic_models import REV_A, make_snapshot

import src.models._conditions as conditions
import src.models.provider as provider_module
from src.contracts.models import (
    InferenceFailureCategory,
    InferenceOutcome,
    InferenceParameters,
    MessageRole,
    ModelReference,
    ParameterStatus,
    SupportStatus,
)
from src.models import (
    AttentionImplementation,
    LocalExecutionConfig,
    LocalModelProvider,
    Precision,
    load_model_catalog,
)
from src.models._conditions import RoleProfile

ROOT = Path(__file__).resolve().parents[2]
FULL_ROLES = RoleProfile(system=SupportStatus.SUPPORTED, assistant=SupportStatus.SUPPORTED)
Category = InferenceFailureCategory


def greedy(**extra):
    return InferenceParameters(max_output_tokens=16, do_sample=False, **extra)


def sampling(**extra):
    values = {"max_output_tokens": 16, "do_sample": True, "temperature": 0.7, "seed": 1234}
    values.update(extra)
    return InferenceParameters(**values)


def options(response):
    return dict(response.effective_parameters.provider_options)


def specific(response, name):
    return outcomes_by_name(response)[(name, True)]


def common(response, name):
    return outcomes_by_name(response)[(name, False)]


@pytest.fixture
def full_roles(monkeypatch):
    """Declare SYSTEM and ASSISTANT as established for the synthetic model's template."""
    monkeypatch.setitem(conditions.ROLE_PROFILES, (MODEL_ID, REV_A), FULL_ROLES)


# --- D01/D03: parameter resolution -------------------------------------------------------


def test_valid_greedy_request_resolves_explicit_conditions(provider, behavior):
    response = provider.generate(request_for(greedy(repetition_penalty=1.2)))
    assert response.outcome is InferenceOutcome.SUCCESS
    config = behavior.effective_config
    assert behavior.mode is Mode.GREEDY_SEARCH
    assert (config["do_sample"], config["num_beams"], config["num_return_sequences"]) == (
        False, 1, 1)
    assert config["return_dict_in_generate"] is False
    assert config["max_new_tokens"] == 16
    assert config["repetition_penalty"] == 1.2
    # Sampling-only settings do not participate and are not inherited.
    assert (config["temperature"], config["top_p"], config["top_k"]) == (None, None, None)
    assert behavior.warnings == []  # The resolved configuration is internally consistent.


def test_valid_sampling_request_resolves_explicit_defaults(provider, behavior):
    response = provider.generate(request_for(sampling()))
    assert response.outcome is InferenceOutcome.SUCCESS
    config = behavior.effective_config
    assert behavior.mode is Mode.SAMPLE
    assert config["do_sample"] is True and config["num_beams"] == 1
    assert config["temperature"] == 0.7
    assert config["top_p"] == 1.0  # Explicit neutral default, not inherited.
    assert config["top_k"] == 0  # None must not inherit the backend's top-k filtering.
    assert config["repetition_penalty"] == 1.0
    assert config["max_new_tokens"] == 16
    assert behavior.warnings == []


def test_explicit_sampling_values_replace_defaults(provider, behavior):
    parameters = sampling(top_p=0.9, top_k=40, repetition_penalty=1.1, temperature=0.3)
    assert provider.generate(request_for(parameters)).outcome is InferenceOutcome.SUCCESS
    config = behavior.effective_config
    assert (config["temperature"], config["top_p"], config["top_k"]) == (0.3, 0.9, 40)
    assert config["repetition_penalty"] == 1.1


def test_inherited_native_sampling_settings_never_leak_into_either_strategy(provider, behavior):
    # A Llama-like native configuration: sampling enabled with its own filters.
    behavior.inherited.update(
        {"do_sample": True, "temperature": 0.6, "top_p": 0.9, "top_k": 50, "min_p": 0.1,
         "typical_p": 0.5, "epsilon_cutoff": 0.01, "eta_cutoff": 0.01}
    )
    provider.generate(request_for(greedy()))
    assert behavior.mode is Mode.GREEDY_SEARCH
    assert behavior.effective_config["temperature"] is None
    assert behavior.warnings == []
    provider.generate(request_for(sampling()))
    config = behavior.effective_config
    assert behavior.mode is Mode.SAMPLE
    assert (config["temperature"], config["top_p"], config["top_k"]) == (0.7, 1.0, 0)
    # Additional filters cannot alter the declared sampling policy.
    assert (config["min_p"], config["typical_p"]) == (None, 1.0)
    assert (config["epsilon_cutoff"], config["eta_cutoff"]) == (0.0, 0.0)


def test_inherited_budget_conditions_cannot_contradict_the_output_budget(provider, behavior):
    behavior.inherited.update(
        {"min_length": 500, "min_new_tokens": 300, "max_time": 0.001, "stop_strings": ["x"],
         "max_length": 5}
    )
    assert provider.generate(request_for()).outcome is InferenceOutcome.SUCCESS
    config = behavior.effective_config
    assert (config["min_length"], config["min_new_tokens"]) == (0, None)
    assert (config["max_time"], config["stop_strings"]) == (None, None)
    assert config["max_new_tokens"] == 16


def test_numeric_representation_is_normalized_without_changing_the_value(provider, behavior):
    parameters = sampling(temperature=2, repetition_penalty=1)
    response = provider.generate(request_for(parameters))
    config = behavior.effective_config
    assert config["temperature"] == 2 and type(config["temperature"]) is float
    assert type(config["repetition_penalty"]) is float
    assert response.effective_parameters.temperature == 2  # Same value, no adjustment.


def test_temperature_zero_is_rejected_not_converted_to_greedy(provider, behavior):
    response = provider.generate(request_for(sampling(temperature=0.0)))
    assert_unsupported(response, Category.UNSUPPORTED_PARAMETER, behavior)
    assert response.failure.unsupported_parameter == "temperature"
    assert common(response, "temperature").status is ParameterStatus.UNSUPPORTED


@pytest.mark.parametrize(
    "parameters,message",
    [
        (InferenceParameters(max_output_tokens=4, temperature=0.5), "do_sample"),
        (InferenceParameters(do_sample=False), "max_output_tokens"),
        (InferenceParameters(do_sample=True, max_output_tokens=4, seed=1), "temperature"),
        (InferenceParameters(do_sample=True, max_output_tokens=4, temperature=0.5), "seed"),
    ],
)
def test_missing_mandatory_conditions_are_never_defaulted(provider, behavior, parameters, message):
    response = provider.generate(request_for(parameters))
    assert_unsupported(response, Category.UNSUPPORTED_CAPABILITY, behavior)
    assert response.failure.unsupported_capability == "implicit_generation_conditions"
    assert message in response.failure.description
    assert response.parameter_outcomes == () and response.failure.unsupported_parameter is None


@pytest.mark.parametrize("name", ["temperature", "top_p", "top_k"])
def test_sampling_only_parameters_are_rejected_with_greedy_not_ignored(provider, behavior, name):
    value = {"temperature": 0.5, "top_p": 0.9, "top_k": 5}[name]
    response = provider.generate(request_for(greedy(**{name: value})))
    assert_unsupported(response, Category.UNSUPPORTED_PARAMETER, behavior)
    outcome = common(response, name)
    assert outcome.status is ParameterStatus.UNSUPPORTED and outcome.requested_value == value
    assert "do_sample=False" in outcome.detail


@pytest.mark.parametrize(
    "extra",
    [
        {"frequency_penalty": 0.5},
        {"presence_penalty": 0.5},
        {"stop_sequences": ("x",)},
        {"provider_options": {"num_beams": 4}},
        {"provider_options": {"weight_precision": "fp16"}},  # Evidence names are not options.
    ],
)
def test_unsupported_parameters_are_rejected_not_simulated_or_forwarded(
    provider, behavior, extra
):
    response = provider.generate(request_for(greedy(**extra)))
    assert_unsupported(response, Category.UNSUPPORTED_PARAMETER, behavior)
    assert all(o.status is ParameterStatus.UNSUPPORTED for o in response.parameter_outcomes)
    assert behavior.generate_kwargs is None  # Nothing reached the backend.


def test_parameter_support_does_not_imply_every_value(provider, behavior):
    for seed in (-1, 2**64):
        response = provider.generate(request_for(greedy(seed=seed)))
        assert_unsupported(response, Category.UNSUPPORTED_PARAMETER, behavior)
        assert response.failure.unsupported_parameter == "seed"
    for seed in (0, 2**64 - 1):
        assert provider.generate(request_for(greedy(seed=seed))).outcome is InferenceOutcome.SUCCESS


def test_requested_parameters_are_preserved_unchanged(provider, behavior):
    request = request_for(sampling(top_k=7))
    response = provider.generate(request)
    assert response.requested_parameters is request.parameters
    assert common(response, "top_k").requested_value == 7
    assert common(response, "top_p").requested_value is None  # Default is not a request.


def test_original_model_generation_configuration_is_never_mutated(provider, behavior):
    behavior.inherited.update({"temperature": 0.6, "top_k": 50, "eos_token_id": [1, 2]})
    provider.generate(request_for(sampling()))
    assert behavior.config_after_generate == behavior.config_at_load
    assert behavior.effective_config != behavior.config_at_load


def test_a_request_local_configuration_is_passed_explicitly(provider, behavior):
    provider.generate(request_for(sampling()))
    assert set(behavior.generate_kwargs) == {"input_ids", "attention_mask", "generation_config"}
    assert isinstance(behavior.generate_kwargs["generation_config"], FakeGenerationConfig)


@pytest.mark.parametrize("failure", ["not_honoured", "wrong_mode", "unknown_override"])
def test_unresolvable_generation_configuration_blocks_generation(
    provider, behavior, monkeypatch, failure
):
    if failure == "not_honoured":  # Backend silently ignores an override.
        original = FakeGenerationConfig.update
        monkeypatch.setattr(
            FakeGenerationConfig,
            "update",
            lambda self, **kw: original(self, **{k: v for k, v in kw.items() if k != "top_k"}),
        )
    elif failure == "wrong_mode":
        monkeypatch.setattr(
            FakeGenerationConfig, "get_generation_mode", lambda self, assistant_model=None: Mode.BEAM_SEARCH
        )
    else:  # An override attribute that the backend does not know.
        monkeypatch.setattr(FakeGenerationConfig, "update", lambda self, **kw: dict(kw))
    response = provider.generate(request_for(sampling()))
    assert response.outcome is InferenceOutcome.FAILED
    assert response.failure.provider_error_code == "generation_config_resolution_failed"
    assert "generate" not in behavior.events  # Never run under an unverified strategy.


def test_overrides_use_only_attributes_of_the_transformers_generation_config():
    plan = conditions.resolve_decoding(sampling())
    unknown = set(conditions.generation_overrides(plan)) - set(GENERATION_CONFIG_4_46_3)
    assert unknown == set()


# --- D04/D05: roles and native chat templates --------------------------------------------


def test_user_message_content_reaches_the_native_template_unchanged(provider, behavior):
    provider.generate(request_for())
    conversation, kwargs = behavior.template_call
    assert conversation == [{"role": "user", "content": PROMPT}]
    assert kwargs["add_generation_prompt"] is True and kwargs["tokenize"] is True
    assert behavior.template_calls[0][1] == {"add_generation_prompt": True, "tokenize": False}


@pytest.mark.parametrize(
    "messages,capability",
    [
        ((system("s"), user("u")), "message_role"),
        ((user("u"), assistant("a"), user("u")), "message_role"),
        ((assistant("a"),), "message_role"),
    ],
)
def test_roles_without_evidence_for_the_template_are_rejected(
    provider, behavior, messages, capability
):
    response = provider.generate(request_for(messages=messages))
    assert_unsupported(response, Category.UNSUPPORTED_CAPABILITY, behavior)
    assert response.failure.unsupported_capability == capability
    assert "not been established" in response.failure.description


def test_established_system_and_assistant_sequences_are_carried_unchanged(
    provider, behavior, full_roles
):
    messages = (system("  rules  "), user("q1"), assistant("a1  \n"), user("q2"))
    response = provider.generate(request_for(messages=messages))
    assert response.outcome is InferenceOutcome.SUCCESS
    conversation, _ = behavior.template_call
    assert conversation == [  # Roles, order and exact content; nothing converted or merged.
        {"role": "system", "content": "  rules  "},
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1  \n"},
        {"role": "user", "content": "q2"},
    ]


@pytest.mark.parametrize(
    "messages",
    [
        (assistant("a"), user("u")),  # Must begin with USER.
        (user("u"), user("v")),  # No consecutive same-role turns.
        (user("u"), assistant("a")),  # Must end with USER for the generation prompt.
        (user("u"), system("s"), user("v")),  # SYSTEM only first.
        (system("s"), system("t"), user("u")),
        (system("s"),),
        (system("s"), assistant("a"), user("u")),
    ],
)
def test_invalid_role_sequences_are_rejected_before_loading(
    provider, behavior, full_roles, messages
):
    response = provider.generate(request_for(messages=messages))
    assert_unsupported(response, Category.UNSUPPORTED_CAPABILITY, behavior)
    assert response.failure.unsupported_capability == "message_sequence"


def test_template_that_would_trim_assistant_content_is_rejected_not_altered(
    provider, behavior, monkeypatch
):
    profile = RoleProfile(
        system=SupportStatus.UNSUPPORTED, assistant=SupportStatus.SUPPORTED,
        trims_assistant_content=True,
    )
    monkeypatch.setitem(conditions.ROLE_PROFILES, (MODEL_ID, REV_A), profile)
    response = provider.generate(request_for(messages=(user("u"), assistant("a "), user("v"))))
    assert_unsupported(response, Category.UNSUPPORTED_CAPABILITY, behavior)
    assert response.failure.unsupported_capability == "message_content"
    exact = provider.generate(request_for(messages=(user("u"), assistant("a"), user("v"))))
    assert exact.outcome is InferenceOutcome.SUCCESS


def test_unsupported_system_role_is_never_converted_to_user(provider, behavior, monkeypatch):
    profile = RoleProfile(system=SupportStatus.UNSUPPORTED, assistant=SupportStatus.SUPPORTED)
    monkeypatch.setitem(conditions.ROLE_PROFILES, (MODEL_ID, REV_A), profile)
    response = provider.generate(request_for(messages=(system("s"), user("u"))))
    assert_unsupported(response, Category.UNSUPPORTED_CAPABILITY, behavior)
    assert response.failure.unsupported_capability == "message_role"
    assert "without altering" in response.failure.description


def test_candidate_role_profiles_follow_the_inspected_evidence():
    catalog = load_model_catalog(ROOT / "config" / "models.yaml")
    profiles = {
        entry.model.model_id: conditions.role_profile(entry.model) for entry in catalog.entries
    }
    assert len(profiles) == 3
    for name in ("google/gemma-2-2b-it", "meta-llama/Llama-3.2-3B-Instruct"):
        # Pinned tokenizer configuration was inaccessible: nothing is claimed.
        assert profiles[name].system is SupportStatus.UNKNOWN
        assert profiles[name].assistant is SupportStatus.UNKNOWN
    mistral = profiles["mistralai/Mistral-7B-Instruct-v0.3"]
    assert mistral.system is SupportStatus.UNSUPPORTED  # Template folds it into the last turn.
    assert mistral.assistant is SupportStatus.SUPPORTED and mistral.trims_assistant_content


def test_candidate_capabilities_are_declared_only_where_evidenced(tmp_path):
    catalog = load_model_catalog(ROOT / "config" / "models.yaml")
    cache = tmp_path / "cache"
    cache.mkdir()
    for entry in catalog.entries:
        make_snapshot(cache, entry.model.model_id, entry.model.revision,
                      config_text='{"max_position_embeddings": 8192}')
    provider = LocalModelProvider(catalog, LocalExecutionConfig(cache, "cuda:0", Precision.BF16))
    expected = {
        "google/gemma-2-2b-it": (SupportStatus.UNKNOWN, SupportStatus.UNKNOWN),
        "meta-llama/Llama-3.2-3B-Instruct": (SupportStatus.UNKNOWN, SupportStatus.UNKNOWN),
        "mistralai/Mistral-7B-Instruct-v0.3": (SupportStatus.UNSUPPORTED, SupportStatus.SUPPORTED),
    }
    for entry in catalog.entries:
        caps = provider.get_capabilities(entry.model)
        assert caps.role_support(MessageRole.USER) is SupportStatus.SUPPORTED
        assert (caps.role_support(MessageRole.SYSTEM), caps.role_support(MessageRole.ASSISTANT)) == (
            expected[entry.model.model_id]
        )


def test_profiles_apply_to_the_exact_pinned_revision_only():
    mistral = "mistralai/Mistral-7B-Instruct-v0.3"
    other_revision = ModelReference("huggingface", mistral, "f" * 40)
    assert conditions.role_profile(other_revision).assistant is SupportStatus.UNKNOWN


def test_template_rejection_is_an_unsupported_message_profile(provider, behavior):
    class TemplateError(Exception):  # Name of jinja2's raise_exception error.
        pass

    behavior.fail["template"] = TemplateError("System role not supported /private/path")
    response = provider.generate(request_for())
    assert_unsupported(response, Category.UNSUPPORTED_CAPABILITY)
    assert response.failure.unsupported_capability == "native_template_message_profile"
    assert "private" not in response.failure.description
    assert "model" not in behavior.events  # No weights were loaded.


def test_other_template_failures_remain_provider_errors(provider, behavior):
    behavior.fail["template"] = ValueError("boom")
    response = provider.generate(request_for())
    assert response.outcome is InferenceOutcome.FAILED
    assert response.failure.provider_error_code == "template_preparation_failed"


def test_template_that_discards_a_message_is_rejected_before_loading(provider, behavior, full_roles):
    behavior.render = lambda conversation: "".join(  # Drops everything but the last turn.
        m["content"] for m in conversation[-1:]
    )
    messages = (system("rules"), user("question"))
    response = provider.generate(request_for(messages=messages))
    assert_unsupported(response, Category.UNSUPPORTED_CAPABILITY)
    assert response.failure.unsupported_capability == "native_template_message_preservation"
    assert "model" not in behavior.events


def test_template_that_reorders_messages_is_rejected(provider, behavior, full_roles):
    behavior.render = lambda conversation: "".join(m["content"] for m in reversed(conversation))
    response = provider.generate(request_for(messages=(system("rules"), user("question"))))
    assert response.failure.unsupported_capability == "native_template_message_preservation"


def test_templates_that_strip_surrounding_whitespace_are_accepted(provider, behavior):
    behavior.render = lambda conversation: " ".join(m["content"].strip() for m in conversation)
    assert provider.generate(request_for()).outcome is InferenceOutcome.SUCCESS


def test_there_is_no_fallback_template_or_role_conversion(provider, behavior):
    behavior.template = ""
    response = provider.generate(request_for())
    assert response.failure.unsupported_capability == "native_chat_template"
    assert behavior.template_calls == [] and "model" not in behavior.events


# --- D06: context limit ------------------------------------------------------------------


def with_prompt_tokens(behavior, count):
    behavior.prompt_ids = list(range(count))


def test_request_below_the_limit_succeeds(provider, behavior):
    with_prompt_tokens(behavior, 100)
    assert provider.generate(request_for()).outcome is InferenceOutcome.SUCCESS


def test_request_exactly_at_the_limit_succeeds_and_one_over_fails(provider, behavior):
    with_prompt_tokens(behavior, CONTEXT - 16)
    assert provider.generate(request_for()).outcome is InferenceOutcome.SUCCESS
    behavior.events.clear()
    with_prompt_tokens(behavior, CONTEXT - 15)
    response = provider.generate(request_for())
    assert response.outcome is InferenceOutcome.FAILED
    assert response.failure.category is Category.CONTEXT_LIMIT_EXCEEDED
    assert "model" not in behavior.events and "generate" not in behavior.events
    assert response.content is None and response.effective_parameters == InferenceParameters()


def test_context_overflow_never_truncates_or_reduces_the_output_budget(provider, behavior):
    with_prompt_tokens(behavior, CONTEXT)
    response = provider.generate(request_for())
    assert response.failure.category is Category.CONTEXT_LIMIT_EXCEEDED
    for _, kwargs in behavior.template_calls:  # No truncation or length arguments.
        assert not {"truncation", "max_length", "padding"} & set(kwargs)
    assert behavior.generate_kwargs is None  # No generation with a reduced budget.


def test_the_count_is_the_tokenized_template_output_including_its_tokens(provider, behavior):
    # The text is short, but the native template adds many special tokens.
    with_prompt_tokens(behavior, CONTEXT - 15)
    response = provider.generate(request_for(messages=(user("hi"),)))
    assert response.failure.category is Category.CONTEXT_LIMIT_EXCEEDED


@pytest.mark.parametrize(
    "config_text",
    [
        "{}",
        '{"max_position_embeddings": 0}',
        '{"max_position_embeddings": -5}',
        '{"max_position_embeddings": "4096"}',
        '{"max_position_embeddings": true}',
        '{"max_position_embeddings": 4096.0}',
        '{"max_position_embeddings": 1e30}',
        '{"max_position_embeddings": 1000000000000000019884624838656}',
        '{"sliding_window": 4096}',  # A window is not the context capacity.
        "[1, 2]",
        "not json",
    ],
)
def test_unknown_context_limit_is_rejected_without_claiming_overflow(
    tmp_path, behavior, config_text
):
    root = tmp_path / "c"
    root.mkdir()
    make_snapshot(root, MODEL_ID, REV_A, config_text=config_text)
    provider = LocalModelProvider(CATALOG, LocalExecutionConfig(root, "cuda:0", Precision.BF16))
    response = provider.generate(request_for())
    assert_unsupported(response, Category.UNSUPPORTED_CAPABILITY, behavior)
    assert response.failure.unsupported_capability == "context_limit"
    assert response.failure.category is not Category.CONTEXT_LIMIT_EXCEEDED
    assert behavior.runtime_loads == 0
    assert provider.get_capabilities(MODEL).max_context_tokens is None


def test_tokenizer_sentinel_is_unknown_not_a_limit(provider, behavior):
    behavior.model_max_length = SENTINEL
    with_prompt_tokens(behavior, CONTEXT - 16)
    response = provider.generate(request_for())
    assert response.outcome is InferenceOutcome.SUCCESS
    assert options(response)["context_limit_tokens"] == CONTEXT
    assert "max_position_embeddings" in specific(response, "context_limit_tokens").detail


def test_a_real_tokenizer_limit_can_only_lower_the_effective_limit(provider, behavior):
    behavior.model_max_length = 1000
    with_prompt_tokens(behavior, 1000 - 15)
    response = provider.generate(request_for())
    assert response.failure.category is Category.CONTEXT_LIMIT_EXCEEDED
    behavior.model_max_length = 10**6  # Larger than the architecture: ignored.
    with_prompt_tokens(behavior, CONTEXT - 15)
    assert provider.generate(request_for()).failure.category is Category.CONTEXT_LIMIT_EXCEEDED
    behavior.model_max_length = 1000
    with_prompt_tokens(behavior, 100)
    ok = provider.generate(request_for())
    assert options(ok)["context_limit_tokens"] == 1000
    assert "tokenizer" in specific(ok, "context_limit_tokens").detail


def test_generation_config_max_length_and_sliding_window_are_not_the_context_limit(
    tmp_path, behavior
):
    root = tmp_path / "c"
    root.mkdir()
    make_snapshot(root, MODEL_ID, REV_A,
                  config_text='{"max_position_embeddings": 8192, "sliding_window": 4096}')
    provider = LocalModelProvider(CATALOG, LocalExecutionConfig(root, "cuda:0", Precision.BF16))
    behavior.inherited["max_length"] = 5  # Native GenerationConfig.max_length.
    with_prompt_tokens(behavior, 6000)
    response = provider.generate(request_for())
    assert response.outcome is InferenceOutcome.SUCCESS
    assert options(response)["context_limit_tokens"] == 8192


def test_capabilities_declare_the_conservative_limit_from_snapshot_metadata(tmp_path):
    root = tmp_path / "c"
    root.mkdir()
    make_snapshot(
        root, MODEL_ID, REV_A, config_text='{"max_position_embeddings": 8192}',
        tokenizer_config_text=f'{{"model_max_length": {SENTINEL}}}',
    )
    provider = LocalModelProvider(CATALOG, LocalExecutionConfig(root, "cuda:0", Precision.BF16))
    assert provider.get_capabilities(MODEL).max_context_tokens == 8192
    (root / "models--org--model-a" / "snapshots" / REV_A / "tokenizer_config.json").write_text(
        '{"model_max_length": 2048}'
    )
    assert provider.get_capabilities(MODEL).max_context_tokens == 2048


# --- D07: seeds --------------------------------------------------------------------------


def test_sampling_applies_the_seed_to_the_cpu_and_the_configured_device_only(provider, behavior):
    response = provider.generate(request_for(sampling(seed=777)))
    cpu, cuda, cpu_initial, cuda_initial = behavior.rng_at_generate
    assert cpu == 777 and cuda[0] == 777 and cuda_initial[0] == 777 and cpu_initial == 777
    assert cuda[1] == 300  # The other device is not seeded.
    assert ("cuda.manual_seed", 0) in behavior.torch_calls
    assert common(response, "seed").status is ParameterStatus.APPLIED
    assert response.effective_parameters.seed == 777


def test_the_seeded_device_is_the_configured_one(cache, behavior):
    provider = LocalModelProvider(CATALOG, LocalExecutionConfig(cache, "cuda:1", Precision.BF16))
    provider.generate(request_for(sampling(seed=5)))
    _, cuda, _, _ = behavior.rng_at_generate
    assert cuda[1] == 5 and cuda[0] == 200


def test_rng_state_is_restored_after_success(provider, behavior):
    provider.generate(request_for(sampling(seed=777)))
    assert behavior.rng.snapshot() == (100, {0: 200, 1: 300})


def test_rng_state_is_restored_after_generation_failure(provider, behavior):
    behavior.fail["generate"] = RuntimeError("boom")
    response = provider.generate(request_for(sampling(seed=777)))
    assert response.failure.provider_error_code == "generation_failed"
    assert behavior.rng.snapshot() == (100, {0: 200, 1: 300})


def test_rng_state_is_restored_after_interruption(provider, behavior):
    behavior.fail["generate"] = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        provider.generate(request_for(sampling(seed=777)))
    assert behavior.rng.snapshot() == (100, {0: 200, 1: 300})


def test_a_seed_that_is_not_established_is_never_reported_and_state_is_restored(
    provider, behavior
):
    behavior.ignore_cuda_seed = True  # manual_seed silently does nothing.
    response = provider.generate(request_for(sampling(seed=777)))
    assert response.outcome is InferenceOutcome.FAILED
    assert response.failure.provider_error_code == "seed_not_established"
    assert "generate" not in behavior.events
    assert behavior.rng.snapshot() == (100, {0: 200, 1: 300})


@pytest.mark.parametrize(
    "stage,code",
    [("capture", "rng_state_unavailable"), ("restore_cuda", "rng_state_not_restored"),
     ("restore_cpu", "rng_state_not_restored"), ("seed_cpu", "seed_not_established")],
)
def test_rng_handling_failures_are_structured(provider, behavior, stage, code):
    behavior.fail[stage] = RuntimeError("/private/path")
    response = provider.generate(request_for(sampling()))
    assert response.outcome is InferenceOutcome.FAILED
    assert response.failure.provider_error_code == code
    assert response.content is None and "private" not in response.failure.description


def test_greedy_without_a_seed_touches_no_random_state(provider, behavior):
    response = provider.generate(request_for(greedy()))
    assert behavior.torch_calls == []
    assert common(response, "seed").status is ParameterStatus.NOT_APPLICABLE
    assert response.effective_parameters.seed is None


def test_greedy_accepts_an_optional_seed_and_records_it_truthfully(provider, behavior):
    response = provider.generate(request_for(greedy(seed=9)))
    assert behavior.rng_at_generate[0] == 9
    assert common(response, "seed").effective_value == 9
    assert "not guaranteed" in common(response, "seed").detail
    assert behavior.rng.snapshot() == (100, {0: 200, 1: 300})


def test_sequential_requests_do_not_alter_each_others_random_state(provider, behavior):
    provider.generate(request_for(sampling(seed=1), request_id="r1"))
    provider.generate(request_for(sampling(seed=2), request_id="r2"))
    assert behavior.rng_at_generate[0] == 2
    assert behavior.rng.snapshot() == (100, {0: 200, 1: 300})


def test_the_seed_api_that_seeds_every_device_is_not_used(provider, behavior):
    provider.generate(request_for(sampling()))
    called = {name for name, _ in behavior.torch_calls}
    assert not any("manual_seed_all" in name for name in called)
    assert "cuda.manual_seed" in called and "default_generator.manual_seed" in called


# --- D08: requested and effective evidence -----------------------------------------------


def test_greedy_evidence_distinguishes_applied_inapplicable_and_defaulted(provider, behavior):
    behavior.inherited.update({"eos_token_id": [1, 107], "pad_token_id": 0})
    response = provider.generate(request_for(greedy()))
    for name in ("temperature", "top_p", "top_k"):
        outcome = common(response, name)
        assert outcome.status is ParameterStatus.NOT_APPLICABLE and outcome.effective_value is None
    penalty = common(response, "repetition_penalty")
    assert penalty.status is ParameterStatus.APPLIED
    assert penalty.requested_value is None and penalty.effective_value == 1.0  # Provider default.
    assert common(response, "do_sample").requested_value is False
    assert response.effective_parameters.temperature is None
    assert options(response) == {
        "decoding_strategy": "greedy_search",
        "num_beams": 1,
        "num_return_sequences": 1,
        "return_dict_in_generate": False,
        "weight_precision": "bf16",
        "attention_implementation": "eager",
        "device": "cuda:0",
        "eos_token_id": (1, 107),
        "pad_token_id": 0,
        "inherited_generation_settings": (),
        "context_limit_tokens": CONTEXT,
    }


def test_sampling_evidence_records_requested_and_effective_values(provider, behavior):
    response = provider.generate(request_for(sampling(top_p=0.9, repetition_penalty=1.3)))
    temperature = common(response, "temperature")
    assert (temperature.requested_value, temperature.effective_value) == (0.7, 0.7)
    top_p = common(response, "top_p")
    assert (top_p.requested_value, top_p.effective_value) == (0.9, 0.9)
    top_k = common(response, "top_k")
    assert top_k.requested_value is None and top_k.effective_value == 0  # Explicit default.
    assert "default" in top_k.detail
    assert specific(response, "decoding_strategy").effective_value == "sample"
    assert response.effective_parameters == InferenceParameters(
        do_sample=True, max_output_tokens=16, temperature=0.7, top_p=0.9, top_k=0,
        repetition_penalty=1.3, seed=1234,
        provider_options=response.effective_parameters.provider_options,
    )


def test_unavailable_effective_conditions_stay_unconfirmed(provider, behavior):
    behavior.report.update(
        {"dtype": UNAVAILABLE, "attention": UNAVAILABLE, "device": UNAVAILABLE}
    )
    response = provider.generate(request_for())  # No eos / pad in the native configuration.
    assert response.outcome is InferenceOutcome.SUCCESS
    for name in ("weight_precision", "attention_implementation", "device", "eos_token_id",
                 "pad_token_id"):
        outcome = specific(response, name)
        assert outcome.status is ParameterStatus.UNCONFIRMED
        assert outcome.effective_value is None
        assert name not in options(response)  # Never a fabricated or neutral value.
    assert "decoding_strategy" in options(response)


def test_inherited_settings_that_remain_in_effect_are_disclosed_by_name(provider, behavior):
    behavior.inherited.update({"no_repeat_ngram_size": 3, "bad_words_ids": [[5]],
                               "renormalize_logits": True, "guidance_scale": 1})
    response = provider.generate(request_for())
    assert options(response)["inherited_generation_settings"] == (
        "no_repeat_ngram_size", "bad_words_ids", "renormalize_logits")
    assert behavior.effective_config["no_repeat_ngram_size"] == 3  # Preserved, not overridden.


def test_disclosure_is_unconfirmed_when_a_setting_cannot_be_read():
    config = types.SimpleNamespace()
    assert conditions.disclose_inherited(config) is None
    assert conditions.disclose_inherited(FakeGenerationConfig()) == ()


def test_the_inherited_configuration_is_not_a_request_interface(provider, behavior):
    behavior.inherited.update({"no_repeat_ngram_size": 3})
    response = provider.generate(request_for())
    assert response.requested_parameters.provider_options == {}
    assert "no_repeat_ngram_size" not in options(response)


def test_adjusted_is_never_used_and_finish_reason_stays_unknown(provider, behavior):
    for parameters in (greedy(), greedy(seed=1), sampling(), sampling(top_k=3, top_p=0.5)):
        response = provider.generate(request_for(parameters))
        assert response.outcome is InferenceOutcome.SUCCESS
        assert all(o.status is not ParameterStatus.ADJUSTED for o in response.parameter_outcomes)
        assert response.finish_reason.value == "unknown"
        assert response.usage.input_tokens is None


def test_evidence_exposes_no_prompt_output_path_or_backend_object(provider, behavior, cache):
    response = provider.generate(request_for(sampling()))
    text = repr(response.parameter_outcomes) + repr(response.effective_parameters)
    for secret in (PROMPT.strip(), behavior.decoded.strip(), str(cache), "tmp", "0x"):
        assert secret not in text


def test_unsupported_and_failed_responses_carry_no_effective_conditions(provider, behavior):
    rejected = provider.generate(request_for(greedy(top_k=3)))
    assert rejected.effective_parameters == InferenceParameters()
    behavior.fail["generate"] = RuntimeError("boom")
    failed = provider.generate(request_for(sampling()))
    assert failed.effective_parameters == InferenceParameters() and failed.parameter_outcomes == ()


# --- D09: explicit precision and attention implementation --------------------------------


def test_execution_configuration_declares_eager_attention_explicitly(tmp_path):
    config = LocalExecutionConfig(tmp_path, "cuda:0", Precision.BF16)
    assert config.attention_implementation is AttentionImplementation.EAGER
    assert config == LocalExecutionConfig(
        tmp_path, "cuda:0", Precision.BF16, AttentionImplementation.EAGER
    )
    assert [member.value for member in AttentionImplementation] == ["eager"]
    for value in ("eager", "sdpa", "flash_attention_2", None):
        with pytest.raises(ValueError):
            LocalExecutionConfig(tmp_path, "cuda:0", Precision.BF16, value)


def test_loader_receives_explicit_precision_attention_and_no_fallback_arguments(
    provider, behavior
):
    provider.generate(request_for())
    _, kwargs = behavior.model_args
    assert kwargs["torch_dtype"] == "bfloat16-dtype" and kwargs["attn_implementation"] == "eager"
    assert not {"device_map", "low_cpu_mem_usage", "quantization_config", "load_in_8bit",
                "load_in_4bit"} & set(kwargs)
    assert behavior.model_device == "cuda:0"


@pytest.mark.parametrize(
    "key,value,code",
    [("dtype", "float16-dtype", "effective_precision_mismatch"),
     ("attention", "sdpa", "effective_attention_mismatch"),
     ("device", "cuda:1", "effective_device_mismatch")],
)
def test_effective_state_conflicting_with_the_configuration_is_rejected(
    provider, behavior, key, value, code
):
    behavior.report[key] = value
    response = provider.generate(request_for())
    assert response.outcome is InferenceOutcome.FAILED
    assert response.failure.provider_error_code == code
    assert response.content is None and "generate" not in behavior.events
    assert behavior.events.count("model") == 1  # No substitution or second load.


def test_a_load_failure_is_not_retried_with_another_implementation(provider, behavior):
    behavior.fail["model"] = ValueError("attn_implementation sdpa unavailable")
    response = provider.generate(request_for())
    assert response.failure.provider_error_code == "model_load_failed"
    assert behavior.events.count("model") == 1
    assert behavior.model_args[1]["attn_implementation"] == "eager"


def test_weight_precision_evidence_does_not_claim_bf16_execution(provider, behavior):
    detail = specific(provider.generate(request_for()), "weight_precision").detail
    assert "does not show" in detail


# --- D10: reproducibility limitations ----------------------------------------------------


def test_reproducibility_limitations_are_documented():
    text = (ROOT / "docs" / "architecture" / "local-inference.md").read_text(encoding="utf-8")
    section = text[text.index("### Controlled inference conditions"):text.index("### Schema (version 1)")]
    for phrase in (
        "Reproducibility limitations",
        "does not guarantee identical output",
        "CRA-42",
        "Phase 09",
        "not executed",
    ):
        assert phrase in section


def test_pytorch_state_is_never_claimed_to_guarantee_identical_samples(provider, behavior):
    detail = common(provider.generate(request_for(sampling())), "seed").detail
    assert "identical output is not guaranteed" in detail
