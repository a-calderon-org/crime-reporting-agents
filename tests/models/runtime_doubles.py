"""Runtime test doubles for LocalModelProvider tests.

The doubles follow the behavior of Transformers 4.46.3 that matters to the provider
(reviewed against its source) without reproducing the generation engine:

* ``FakeGenerationConfig`` has exactly the 4.46.3 ``GenerationConfig`` attributes and
  defaults, ``update`` sets only existing attributes, validates and returns the unused
  ones, and ``validate`` reproduces the relevant checks and warnings.
* ``Model.generate`` deep-copies the configuration it is given, applies leftover
  keyword arguments through ``update`` and rejects any it cannot use, as
  ``_prepare_generation_config`` and ``_validate_model_kwargs`` do.
* The ``torch`` double models CPU and per-CUDA-device random-number-generator state.
  It deliberately has no ``manual_seed`` that seeds every device.

No GPU, weights, runtime library or network is used.
"""

import copy
import types
import warnings
import weakref
from contextlib import contextmanager
from enum import Enum

from synthetic_models import REV_A, REV_B

import src.models.provider as provider_module
from src.contracts.configuration import ModelCatalog, ModelCatalogEntry
from src.contracts.models import (
    InferenceOutcome,
    InferenceParameters,
    MessageRole,
    ModelMessage,
    ModelReference,
    ModelRequest,
)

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
SAMPLING = InferenceParameters(
    max_output_tokens=16, do_sample=True, temperature=0.7, seed=1234
)
CONTEXT = 4096  # max_position_embeddings of the synthetic model-a snapshot
CONFIG_TEXT = f'{{"max_position_embeddings": {CONTEXT}}}'
SENTINEL = int(1e30)  # Transformers' VERY_LARGE_INTEGER for an unknown tokenizer limit

# --- GenerationConfig of Transformers 4.46.3 ---------------------------------------------

GENERATION_CONFIG_4_46_3 = {
    "max_length": 20, "max_new_tokens": None, "min_length": 0, "min_new_tokens": None,
    "early_stopping": False, "max_time": None, "stop_strings": None, "do_sample": False,
    "num_beams": 1, "num_beam_groups": 1, "penalty_alpha": None, "dola_layers": None,
    "use_cache": True, "cache_implementation": None, "cache_config": None,
    "return_legacy_cache": None, "temperature": 1.0, "top_k": 50, "top_p": 1.0, "min_p": None,
    "typical_p": 1.0, "epsilon_cutoff": 0.0, "eta_cutoff": 0.0, "diversity_penalty": 0.0,
    "repetition_penalty": 1.0, "encoder_repetition_penalty": 1.0, "length_penalty": 1.0,
    "no_repeat_ngram_size": 0, "bad_words_ids": None, "force_words_ids": None,
    "renormalize_logits": False, "constraints": None, "forced_bos_token_id": None,
    "forced_eos_token_id": None, "remove_invalid_values": False,
    "exponential_decay_length_penalty": None, "suppress_tokens": None,
    "begin_suppress_tokens": None, "forced_decoder_ids": None, "sequence_bias": None,
    "token_healing": False, "guidance_scale": None, "low_memory": None,
    "watermarking_config": None, "num_return_sequences": 1, "output_attentions": False,
    "output_hidden_states": False, "output_scores": False, "output_logits": None,
    "return_dict_in_generate": False, "pad_token_id": None, "bos_token_id": None,
    "eos_token_id": None, "encoder_no_repeat_ngram_size": 0, "decoder_start_token_id": None,
    "is_assistant": False, "num_assistant_tokens": 20,
    "num_assistant_tokens_schedule": "constant", "assistant_confidence_threshold": 0.4,
    "prompt_lookup_num_tokens": None, "max_matching_ngram_size": None, "generation_kwargs": {},
    "_from_model_config": False, "_commit_hash": None, "transformers_version": "4.46.3",
}


class Mode(str, Enum):
    GREEDY_SEARCH = "greedy_search"
    SAMPLE = "sample"
    CONTRASTIVE_SEARCH = "contrastive_search"
    ASSISTED_GENERATION = "assisted_generation"
    DOLA_GENERATION = "dola_generation"
    BEAM_SEARCH = "beam_search"
    BEAM_SAMPLE = "beam_sample"
    GROUP_BEAM_SEARCH = "group_beam_search"
    CONSTRAINED_BEAM_SEARCH = "constrained_beam_search"


class FakeGenerationConfig:
    """The 4.46.3 ``GenerationConfig`` attributes with ``update``/``validate``/mode."""

    def __init__(self, **values):
        for name, default in GENERATION_CONFIG_4_46_3.items():
            setattr(self, name, copy.deepcopy(default))
        for name, value in values.items():
            if name not in GENERATION_CONFIG_4_46_3:
                raise AssertionError(f"{name!r} is not a 4.46.3 GenerationConfig attribute")
            setattr(self, name, value)

    def to_dict(self):
        return copy.deepcopy(dict(vars(self)))

    def update(self, **kwargs):
        unused = {}
        for name, value in kwargs.items():
            if hasattr(self, name):
                setattr(self, name, value)
            else:
                unused[name] = value
        self.validate()
        return unused

    def validate(self):
        if self.max_new_tokens is not None and self.max_new_tokens <= 0:
            raise ValueError("`max_new_tokens` must be greater than 0")
        if self.do_sample is False:
            for flag, neutral in (("temperature", 1.0), ("top_p", 1.0), ("typical_p", 1.0),
                                  ("epsilon_cutoff", 0.0), ("eta_cutoff", 0.0)):
                value = getattr(self, flag)
                if value is not None and value != neutral:
                    warnings.warn(f"`do_sample` is False but `{flag}` is {value}", UserWarning)
            if self.min_p is not None:
                warnings.warn("`do_sample` is False but `min_p` is set", UserWarning)
            if self.top_k is not None and self.top_k != 50 and self.penalty_alpha is None:
                warnings.warn(f"`do_sample` is False but `top_k` is {self.top_k}", UserWarning)
        if self.num_beams == 1:
            for flag, neutral in (("early_stopping", False), ("num_beam_groups", 1),
                                  ("diversity_penalty", 0.0), ("length_penalty", 1.0)):
                value = getattr(self, flag)
                if value is not None and value != neutral:
                    warnings.warn(f"`num_beams` is 1 but `{flag}` is {value}", UserWarning)
            if self.constraints is not None:
                warnings.warn("`num_beams` is 1 but `constraints` is set", UserWarning)
        elif (self.constraints is not None or self.force_words_ids is not None) and self.do_sample:
            raise ValueError("constrained beam search is incompatible with do_sample")
        if self.num_return_sequences != 1 and self.num_beams == 1 and self.do_sample is False:
            raise ValueError("Greedy methods do not support `num_return_sequences` != 1")

    def get_generation_mode(self, assistant_model=None):
        if self.constraints is not None or self.force_words_ids is not None:
            mode = Mode.CONSTRAINED_BEAM_SEARCH
        elif self.num_beams == 1:
            if self.do_sample is False:
                if (self.top_k is not None and self.top_k > 1
                        and self.penalty_alpha is not None and self.penalty_alpha > 0):
                    mode = Mode.CONTRASTIVE_SEARCH
                else:
                    mode = Mode.GREEDY_SEARCH
            else:
                mode = Mode.SAMPLE
        elif self.num_beam_groups > 1:
            mode = Mode.GROUP_BEAM_SEARCH
        else:
            mode = Mode.BEAM_SAMPLE if self.do_sample else Mode.BEAM_SEARCH
        if mode in (Mode.GREEDY_SEARCH, Mode.SAMPLE):
            if assistant_model is not None or self.prompt_lookup_num_tokens is not None:
                mode = Mode.ASSISTED_GENERATION
            if self.dola_layers is not None:
                mode = Mode.DOLA_GENERATION
        return mode


# --- Runtime doubles ---------------------------------------------------------------------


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


UNAVAILABLE = object()  # The loaded model does not report this state.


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
        self.template_call = None  # The last (tokenizing) template call.
        self.template_calls = []
        self.tokenize_call = None
        self.render = lambda conversation: "".join(
            f"<{m['role']}>{m['content']}" for m in conversation
        )
        self.generate_kwargs = None
        self.decode_call = None
        self.model_device = None
        self.eval_called = False
        self.inference_mode_active = False
        self.generated_in_inference_mode = None
        self.input_ids = None
        self.refs = []
        self.model_refs = []
        self.live_models_at_load = []  # Earlier models still alive at each model load.
        self.on_model_load = lambda model: None  # Lets a test retain a loaded model.
        self.model_max_length = SENTINEL
        self.inherited = {}  # Overrides of the 4.46.3 defaults in the model's own config.
        self.config_at_load = None
        self.config_after_generate = None
        self.effective_config = None
        self.mode = None
        self.warnings = []
        self.report = {}  # "dtype" | "attention" | "device" -> value or UNAVAILABLE
        self.rng = RngState()
        self.rng_at_generate = None
        self.torch_calls = []
        self.ignore_cuda_seed = False  # manual_seed silently does nothing
        self.assistant_stopping_active = None

    def maybe_fail(self, stage):
        if stage in self.fail:
            error = self.fail[stage]
            raise type(error)(*error.args)  # Fresh instance: no retained traceback.


class RngState:
    """CPU and per-device CUDA generator state of the ``torch`` double."""

    def __init__(self):
        self.cpu = 100
        self.cpu_initial = 100
        self.cuda = {0: 200, 1: 300}
        self.cuda_initial = {0: 200, 1: 300}
        self.current = 0

    def snapshot(self):
        return (self.cpu, dict(self.cuda))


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
            tokenizer.model_max_length = b.model_max_length
            b.refs.append(weakref.ref(tokenizer))
            return tokenizer

        def apply_chat_template(self, conversation, **kwargs):
            b.events.append("template")
            b.template_call = (conversation, kwargs)
            b.template_calls.append(b.template_call)
            b.maybe_fail("template")
            if kwargs.get("tokenize") is False:
                return b.render(conversation)
            b.input_ids = FakeIds(len(b.prompt_ids))
            return {"input_ids": b.input_ids, "attention_mask": FakeIds(len(b.prompt_ids))}

        def __call__(self, text, **kwargs):
            b.events.append("tokenize")
            b.tokenize_call = (text, kwargs)
            b.maybe_fail("tokenize")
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
            b.live_models_at_load.append(sum(ref() is not None for ref in b.model_refs))
            b.maybe_fail("model")
            model = cls()
            model.generation_config = FakeGenerationConfig(**b.inherited)
            model._requested_attention = kwargs.get("attn_implementation")
            model._device = None
            b.config_at_load = model.generation_config.to_dict()
            b.refs.append(weakref.ref(model))
            b.model_refs.append(weakref.ref(model))
            b.on_model_load(model)
            return model

        def _reported(self, key, actual):
            value = b.report.get(key, actual)
            if value is UNAVAILABLE:
                raise AttributeError(key)
            return value

        @property
        def dtype(self):
            return self._reported("dtype", Torch.bfloat16)

        @property
        def device(self):
            return self._reported("device", self._device)

        @property
        def config(self):
            return types.SimpleNamespace(
                _attn_implementation=self._reported("attention", self._requested_attention)
            )

        def to(self, device):
            b.events.append("to")
            b.model_device = device
            b.maybe_fail("to")
            self._device = device
            return self

        def eval(self):
            b.events.append("eval")
            b.eval_called = True
            return self

        def generate(self, **kwargs):
            b.events.append("generate")
            b.generate_kwargs = dict(kwargs)
            b.generated_in_inference_mode = b.inference_mode_active
            b.rng_at_generate = (b.rng.cpu, dict(b.rng.cuda), b.rng.cpu_initial,
                                 dict(b.rng.cuda_initial))
            b.maybe_fail("generate")
            # 4.46.3 _prepare_generation_config: deep copy, then update with the rest.
            cfg = copy.deepcopy(kwargs.pop("generation_config", None) or self.generation_config)
            inputs = {k: kwargs.pop(k) for k in ("input_ids", "attention_mask") if k in kwargs}
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                leftover = cfg.update(**kwargs)
            b.warnings = [str(w.message) for w in caught]
            if leftover:  # _validate_model_kwargs
                raise ValueError(f"The following `model_kwargs` are not used: {sorted(leftover)}")
            assert inputs
            b.effective_config = cfg.to_dict()
            b.mode = cfg.get_generation_mode()
            b.config_after_generate = self.generation_config.to_dict()
            if b.mode == Mode.CONSTRAINED_BEAM_SEARCH and cfg.num_beams < 2:
                raise RuntimeError("constrained beam search requires multiple beams")
            # 4.46.3 _get_stopping_criteria: an assistant-mode configuration adds a
            # ConfidenceCriteria that can end generation after the first new token.
            threshold = cfg.assistant_confidence_threshold
            b.assistant_stopping_active = bool(
                cfg.is_assistant and threshold is not None and threshold > 0
            )
            new_ids = b.new_ids[:1] if b.assistant_stopping_active else b.new_ids
            sequences = [b.prompt_ids + new_ids]
            if cfg.return_dict_in_generate:
                return GenerateOutput(sequences)
            return sequences

    class CudaNamespace:
        @staticmethod
        def get_rng_state(device):
            b.torch_calls.append(("cuda.get_rng_state", device))
            return b.rng.cuda[int(str(device).split(":")[1])]

        @staticmethod
        def set_rng_state(state, device):
            b.torch_calls.append(("cuda.set_rng_state", device))
            b.maybe_fail("restore_cuda")
            b.rng.cuda[int(str(device).split(":")[1])] = state

        @staticmethod
        @contextmanager
        def device(device):
            previous = b.rng.current
            b.rng.current = int(str(device).split(":")[1])
            try:
                yield
            finally:
                b.rng.current = previous

        @staticmethod
        def manual_seed(seed):
            b.torch_calls.append(("cuda.manual_seed", b.rng.current))
            b.maybe_fail("seed_cuda")
            if b.ignore_cuda_seed:
                return
            b.rng.cuda[b.rng.current] = seed
            b.rng.cuda_initial[b.rng.current] = seed

        @staticmethod
        def initial_seed():
            return b.rng.cuda_initial[b.rng.current]

    class DefaultGenerator:
        @staticmethod
        def manual_seed(seed):
            b.torch_calls.append(("default_generator.manual_seed", None))
            b.maybe_fail("seed_cpu")
            b.rng.cpu = seed
            b.rng.cpu_initial = seed

    class Torch:
        bfloat16 = "bfloat16-dtype"
        cuda = CudaNamespace
        default_generator = DefaultGenerator

        @staticmethod
        def get_rng_state():
            b.torch_calls.append(("get_rng_state", None))
            b.maybe_fail("capture")
            return b.rng.cpu

        @staticmethod
        def set_rng_state(state):
            b.torch_calls.append(("set_rng_state", None))
            b.maybe_fail("restore_cpu")
            b.rng.cpu = state

        @staticmethod
        def initial_seed():
            return b.rng.cpu_initial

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
        import sys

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


def request_for(parameters=BASIC, messages=None, model=MODEL, request_id="req-1"):
    messages = messages or (ModelMessage(MessageRole.USER, PROMPT),)
    return ModelRequest(request_id, model, tuple(messages), parameters)


def user(text):
    return ModelMessage(MessageRole.USER, text)


def assistant(text):
    return ModelMessage(MessageRole.ASSISTANT, text)


def system(text):
    return ModelMessage(MessageRole.SYSTEM, text)


def assert_unsupported(response, category, behavior=None):
    assert response.outcome is InferenceOutcome.UNSUPPORTED
    assert response.failure.category is category
    assert response.content is None and response.effective_model is None
    assert response.finish_reason is None
    if behavior is not None:
        assert behavior.events == []  # Nothing loaded, nothing executed.


def outcomes_by_name(response):
    return {(o.name, o.provider_specific): o for o in response.parameter_outcomes}
