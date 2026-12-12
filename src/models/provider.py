"""Concrete local inference provider (CRA-39).

``LocalModelProvider`` is the single implementation of the existing
``ModelProvider`` protocol. It authorizes a request against the validated model
catalog, resolves the exact local snapshot, loads tokenizer and causal language
model from that snapshot only and runs one basic greedy generation.

Dependency isolation
    Transformers and PyTorch are imported only inside :func:`_load_runtime`
    (plus the narrowly authorized delayed reads of the Hub offline constant in
    :func:`_verify_effective_offline`),
    when a generation is actually executed. Importing this module, constructing
    the provider and looking up capabilities import and load nothing.

Supported generation profile (restricted, CRA-39)
    Exactly one ``USER`` message, explicit ``do_sample=False`` and an explicit
    positive ``max_output_tokens``. Every other stated condition is rejected
    before any model is loaded; nothing is ignored, defaulted or adjusted.

Offline prerequisite
    ``HF_HUB_OFFLINE=1`` and ``TRANSFORMERS_OFFLINE=1`` must already be set in
    the process environment *before* the runtime is imported (the libraries read
    them at import time). The provider never sets them itself. If they are not
    set, or if the Hub or Transformers modules were already initialized online,
    generation fails closed with a ``PROVIDER_ERROR`` (``offline_not_established``)
    before further runtime initialization. After the runtime is imported, the
    effective state is verified through ``huggingface_hub.constants.HF_HUB_OFFLINE``
    and ``transformers.utils.is_offline_mode()``; both must be ``True`` before any
    tokenizer or model is loaded. An unavailable or indeterminate reading is
    rejected. Nothing is mutated or repaired: recovery is a fresh Python process
    configured offline. This is a state check, not a network sandbox. Model loaders additionally receive ``local_files_only=True`` and
    ``trust_remote_code=False`` and a local filesystem path, never a repository
    identifier.

Failure mapping (all descriptions are fixed, sanitized English text; no backend
exception text, path, prompt or generated content is ever included)

    ========================================  ===================================
    condition                                 representation
    ========================================  ===================================
    other provider, role/message profile,
    missing mandatory condition, no native
    chat template                             UNSUPPORTED_CAPABILITY (UNSUPPORTED)
    unsupported stated parameter or option    UNSUPPORTED_PARAMETER (UNSUPPORTED)
    undeclared/disabled/invalid model,
    missing snapshot or artifacts             MODEL_UNAVAILABLE (FAILED)
    invalid/unsafe/unreadable cache           PROVIDER_ERROR (FAILED)
    offline prerequisite or runtime missing   PROVIDER_ERROR (FAILED)
    load, placement, template, generation,
    decoding failure                          PROVIDER_ERROR (FAILED)
    out of memory (``OutOfMemoryError``,
    ``MemoryError``)                          RESOURCE_EXHAUSTED (FAILED)
    ========================================  ===================================

    ``generate`` returns these as ``ModelResponse``; ``get_capabilities`` raises
    ``CapabilityLookupError`` carrying the same structured failure.

Resource ownership
    Tokenizer, model and tensors live only in the local frame of one request and
    are released when it ends, including on failure. Nothing is cached or reused.
    Dropping references does not prove that GPU memory was reclaimed (CRA-41).
"""

import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from ..contracts.configuration import ModelCatalog
from ..contracts.models import (
    CapabilityLookupError,
    FinishReason,
    InferenceFailure,
    InferenceFailureCategory,
    InferenceOutcome,
    InferenceParameters,
    MessageRole,
    Modality,
    ModalitySupport,
    ModelCapabilities,
    ModelReference,
    ModelRequest,
    ModelResponse,
    ParameterOutcome,
    ParameterStatus,
    ParameterSupport,
    RoleSupport,
    SupportStatus,
)
from ..contracts.models import COMMON_PARAMETER_NAMES
from .configuration import OPERATIONAL_PROVIDER_ID, ModelCatalogError, UnsupportedProviderError
from .resolution import (
    CacheAccessError,
    DisabledModelError,
    InvalidCacheLayoutError,
    ModelResolutionError,
    SnapshotNotFoundError,
    UndeclaredModelError,
    resolve_local_snapshot,
)

_DEVICE = re.compile(r"cuda:\d+")
_OFFLINE_VARIABLES = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
_SUPPORTED_PARAMETERS = ("max_output_tokens", "do_sample")

# Request-local generate() arguments that establish ordinary single-sequence greedy
# decoding regardless of the model's inherited generation configuration. Transformers
# 4.46.3 applies generate() keyword arguments to a deep copy of that configuration
# (generation/utils.py, _prepare_generation_config), so the model's own configuration
# is never mutated. Selectors, per GenerationConfig.get_generation_mode:
#   num_beams / do_sample          greedy requires num_beams == 1 and do_sample False
#   constraints, force_words_ids   any non-None value selects constrained beam search
#   penalty_alpha                  with top_k > 1 selects contrastive search
#   prompt_lookup_num_tokens       selects assisted generation
#   dola_layers                    selects DoLa decoding
# Beam-only settings (early_stopping, num_beam_groups, diversity_penalty,
# length_penalty) are reset to their neutral values because validate() flags them
# when num_beams == 1. return_dict_in_generate=False makes generate() return the
# sequence tensor that continuation extraction slices.
_GREEDY_GENERATION_ARGUMENTS: dict[str, Any] = {
    "do_sample": False,
    "num_beams": 1,
    "num_return_sequences": 1,
    "return_dict_in_generate": False,
    "temperature": None,
    "top_p": None,
    "top_k": None,
    "penalty_alpha": None,
    "constraints": None,
    "force_words_ids": None,
    "prompt_lookup_num_tokens": None,
    "dola_layers": None,
    "early_stopping": False,
    "num_beam_groups": 1,
    "diversity_penalty": 0.0,
    "length_penalty": 1.0,
}


class Precision(StrEnum):
    """Numerical precision of model weights. Only BF16 is a candidate (CRA-39)."""

    BF16 = "bf16"


@dataclass(frozen=True)
class LocalExecutionConfig:
    """Explicit, immutable local execution conditions.

    Nothing is defaulted or detected: the caller states every field. The values
    are candidate conditions, not verified runtime capabilities.

    Attributes:
        cache_root: Existing local Hugging Face cache root.
        device: Explicit CUDA device such as ``"cuda:0"``. No CPU or automatic
            selection exists.
        precision: Explicit numerical precision.
    """

    cache_root: Path
    device: str
    precision: Precision

    def __post_init__(self) -> None:
        if not isinstance(self.cache_root, Path):
            raise TypeError(f"cache_root must be a Path, got {type(self.cache_root).__name__}")
        if type(self.device) is not str:
            raise TypeError(f"device must be a str, got {type(self.device).__name__}")
        if not _DEVICE.fullmatch(self.device):
            raise ValueError("device must be an explicit CUDA device such as 'cuda:0'")
        if not isinstance(self.precision, Precision):
            raise ValueError("precision must be a supported Precision (only BF16)")


@dataclass(frozen=True)
class _Runtime:
    torch: Any
    tokenizer_class: Any
    model_class: Any


def _offline_failure() -> "_Failure":
    return _Failure(
        InferenceFailure(
            InferenceFailureCategory.PROVIDER_ERROR,
            "Offline execution is not established. Start a fresh Python process with "
            "HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1 set before the inference runtime "
            "is initialized.",
            provider_error_code="offline_not_established",
        )
    )


def _require_offline() -> None:
    """Fail closed before runtime initialization unless offline is configured.

    Requires both environment variables to be ``"1"``. Where the Hugging Face
    Hub or Transformers modules were already initialized in this process, their
    effective state must already be offline; an already initialized online
    runtime is rejected before anything else is imported. Nothing is repaired.
    """
    if any(os.environ.get(name) != "1" for name in _OFFLINE_VARIABLES):
        raise _offline_failure()
    hub = sys.modules.get("huggingface_hub.constants")
    utils = sys.modules.get("transformers.utils")
    try:
        online = (hub is not None and getattr(hub, "HF_HUB_OFFLINE", None) is not True) or (
            utils is not None and getattr(utils, "is_offline_mode")() is not True
        )
    except Exception:
        online = True  # Indeterminate is treated as not offline.
    if online:
        raise _offline_failure()


def _verify_effective_offline() -> None:
    """Verify the effective offline state of the initialized runtime.

    Reads ``huggingface_hub.constants.HF_HUB_OFFLINE`` and
    ``transformers.utils.is_offline_mode()``. Both must be exactly ``True``;
    unavailable, failing or non-boolean readings are indeterminate and rejected.
    This is a state check of the imported libraries, not a network sandbox, and
    it does not mutate or repair any library state.
    """
    try:
        from huggingface_hub import constants
        from transformers.utils import is_offline_mode

        offline = constants.HF_HUB_OFFLINE is True and is_offline_mode() is True
    except Exception:
        offline = False
    if not offline:
        raise _offline_failure()


def _load_runtime() -> _Runtime:
    """Import the inference runtime. The only place Transformers and PyTorch are imported."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    return _Runtime(torch, AutoTokenizer, AutoModelForCausalLM)


class _Failure(Exception):
    """Internal control flow carrying a structured failure. Never public."""

    def __init__(
        self, failure: InferenceFailure, outcomes: tuple[ParameterOutcome, ...] = ()
    ) -> None:
        super().__init__(failure.description)
        self.failure = failure
        self.outcomes = outcomes


def _is_resource_exhaustion(error: BaseException) -> bool:
    return isinstance(error, MemoryError) or type(error).__name__ == "OutOfMemoryError"


def _guarded(
    call: Callable[[], Any],
    code: str,
    description: str,
    *,
    missing_is_unavailable: bool = False,
) -> Any:
    """Run one backend stage; map any ordinary exception to a sanitized failure.

    Process-interruption exceptions (``BaseException``) are not caught. The
    failure is raised outside the ``except`` block so no backend exception is
    retained as context.
    """
    try:
        return call()
    except Exception as error:
        exhausted = _is_resource_exhaustion(error)
        unavailable = missing_is_unavailable and isinstance(error, OSError)
    if exhausted:
        failure = InferenceFailure(
            InferenceFailureCategory.RESOURCE_EXHAUSTED,
            "The backend ran out of memory during local inference.",
            provider_error_code=code,
        )
    elif unavailable:
        failure = InferenceFailure(
            InferenceFailureCategory.MODEL_UNAVAILABLE,
            "Required local model artifacts are missing or unreadable in the authorized snapshot.",
            provider_error_code=code,
        )
    else:
        failure = InferenceFailure(
            InferenceFailureCategory.PROVIDER_ERROR, description, provider_error_code=code
        )
    raise _Failure(failure) from None


def _resolution_failure(error: Exception) -> InferenceFailure:
    """Sanitized failure for a catalog authorization or snapshot resolution error."""
    category = InferenceFailureCategory.MODEL_UNAVAILABLE
    if isinstance(error, UnsupportedProviderError):
        return InferenceFailure(
            InferenceFailureCategory.UNSUPPORTED_CAPABILITY,
            "The provider is not supported by the local model provider.",
            unsupported_capability="provider",
        )
    if isinstance(error, UndeclaredModelError):
        description, code = "The requested model is not declared in the catalog.", "undeclared"
    elif isinstance(error, DisabledModelError):
        description, code = "The requested model is disabled in the catalog.", "disabled"
    elif isinstance(error, SnapshotNotFoundError):
        description, code = "The local snapshot of the requested model is not available.", "snapshot_not_found"
    elif isinstance(error, InvalidCacheLayoutError):
        category = InferenceFailureCategory.PROVIDER_ERROR
        description, code = "The local model cache has an unsupported or unsafe layout.", "invalid_cache_layout"
    elif isinstance(error, CacheAccessError):
        category = InferenceFailureCategory.PROVIDER_ERROR
        description, code = "The local model cache could not be accessed.", "cache_access_error"
    elif isinstance(error, ModelResolutionError):
        category = InferenceFailureCategory.PROVIDER_ERROR
        description, code = "The requested model could not be resolved locally.", "resolution_error"
    else:  # Identity policy violations (invalid identifier or missing exact revision).
        description, code = "The requested model identity is invalid for local execution.", "invalid_identity"
    return InferenceFailure(category, description, provider_error_code=code)


def _unsupported_capability(capability: str, description: str) -> InferenceFailure:
    return InferenceFailure(
        InferenceFailureCategory.UNSUPPORTED_CAPABILITY,
        description,
        unsupported_capability=capability,
    )


class LocalModelProvider:
    """Exclusively local ``ModelProvider`` over Transformers and PyTorch.

    Example (requires a future authorized runtime environment; not executed)::

        provider = LocalModelProvider(
            catalog=catalog,
            execution_config=LocalExecutionConfig(
                cache_root=Path("/path/to/hf/cache"), device="cuda:0", precision=Precision.BF16
            ),
        )
        response = provider.generate(
            ModelRequest(
                "req-1",
                ModelReference("huggingface", "org/model", "<40-char revision>"),
                (ModelMessage(MessageRole.USER, "Hello"),),
                InferenceParameters(max_output_tokens=64, do_sample=False),
            )
        )
    """

    def __init__(self, catalog: ModelCatalog, execution_config: LocalExecutionConfig) -> None:
        if not isinstance(catalog, ModelCatalog):
            raise TypeError(f"catalog must be a ModelCatalog, got {type(catalog).__name__}")
        if not isinstance(execution_config, LocalExecutionConfig):
            raise TypeError(
                "execution_config must be a LocalExecutionConfig, "
                f"got {type(execution_config).__name__}"
            )
        self._catalog = catalog
        self._config = execution_config

    # --- Capabilities ----------------------------------------------------------------------

    def get_capabilities(self, model: ModelReference) -> ModelCapabilities:
        """Declare what this provider's restricted path supports for an authorized model.

        Requires catalog authorization and a resolvable local snapshot; loads no
        weights and imports no runtime. Context and output limits, token-usage
        reporting and model-specific role support remain undeclared (unknown).
        """
        if not isinstance(model, ModelReference):
            raise TypeError(f"model must be a ModelReference, got {type(model).__name__}")
        failure = self._authorize(model)[1]
        if failure is not None:
            raise CapabilityLookupError(failure) from None

        supported, unsupported = SupportStatus.SUPPORTED, SupportStatus.UNSUPPORTED
        return ModelCapabilities(
            input_modalities=(ModalitySupport(Modality.TEXT, supported),),
            output_modalities=(ModalitySupport(Modality.TEXT, supported),),
            message_roles=(
                RoleSupport(MessageRole.USER, supported),
                RoleSupport(MessageRole.SYSTEM, unsupported),
                RoleSupport(MessageRole.ASSISTANT, unsupported),
            ),
            parameters=tuple(
                ParameterSupport(name, supported if name in _SUPPORTED_PARAMETERS else unsupported)
                for name in COMMON_PARAMETER_NAMES
            ),
        )

    def _authorize(self, model: ModelReference) -> tuple[Path | None, InferenceFailure | None]:
        try:
            path = resolve_local_snapshot(self._catalog, model, self._config.cache_root)
        except ModelCatalogError as error:
            failure = _resolution_failure(error)
        else:
            return path, None
        return None, failure

    # --- Generation ------------------------------------------------------------------------

    def generate(self, request: ModelRequest) -> ModelResponse:
        """Run one restricted greedy generation; failures are returned, not raised."""
        if not isinstance(request, ModelRequest):
            raise TypeError(f"request must be a ModelRequest, got {type(request).__name__}")
        try:
            return self._generate(request)
        except _Failure as signal:
            failure, outcomes = signal.failure, signal.outcomes
        return self._failure_response(request, failure, outcomes)

    def _generate(self, request: ModelRequest) -> ModelResponse:
        self._check_profile(request)  # Raises before any model is touched.
        path, failure = self._authorize(request.model)
        if failure is not None:
            raise _Failure(failure)
        assert path is not None
        _require_offline()
        runtime = _guarded(
            _load_runtime,
            "runtime_unavailable",
            "The inference runtime is unavailable or incompatible.",
        )
        _verify_effective_offline()  # Before any tokenizer or model artifact is loaded.
        return self._run(request, runtime, str(path))

    def _check_profile(self, request: ModelRequest) -> None:
        if request.model.provider_id != OPERATIONAL_PROVIDER_ID:
            raise _Failure(
                _unsupported_capability(
                    "provider", "The provider is not supported by the local model provider."
                )
            )
        messages = request.messages
        if len(messages) != 1:
            raise _Failure(
                _unsupported_capability(
                    "multi_message_conversation",
                    "Only a request with exactly one message is supported.",
                )
            )
        if messages[0].role is not MessageRole.USER:
            raise _Failure(
                _unsupported_capability(
                    "message_role", "Only a USER message is supported by the basic profile."
                )
            )

        parameters = request.parameters
        rejected = tuple(
            (name, provider_specific)
            for name, provider_specific in parameters.stated()
            if provider_specific or name not in _SUPPORTED_PARAMETERS
        )
        if parameters.do_sample is True:
            rejected = (("do_sample", False), *rejected)
        if rejected:
            outcomes = tuple(
                ParameterOutcome(
                    name,
                    ParameterStatus.UNSUPPORTED,
                    requested_value=parameters.value_of(name, provider_specific=provider_specific),
                    detail="Not supported by the basic local generation profile.",
                    provider_specific=provider_specific,
                )
                for name, provider_specific in rejected
            )
            raise _Failure(
                InferenceFailure(
                    InferenceFailureCategory.UNSUPPORTED_PARAMETER,
                    "A requested parameter is not supported by the basic local generation profile.",
                    unsupported_parameter=rejected[0][0],
                ),
                outcomes,
            )

        if parameters.do_sample is None or parameters.max_output_tokens is None:
            raise _Failure(
                _unsupported_capability(
                    "implicit_generation_conditions",
                    "The basic profile requires explicit do_sample=False and max_output_tokens; "
                    "no defaults are applied.",
                )
            )

    def _run(self, request: ModelRequest, runtime: _Runtime, snapshot: str) -> ModelResponse:
        """Load, generate and decode. All runtime objects stay local to this frame."""
        tokenizer = model = encoded = inputs = output = generated = None
        try:
            tokenizer = _guarded(
                lambda: runtime.tokenizer_class.from_pretrained(
                    snapshot, local_files_only=True, trust_remote_code=False
                ),
                "tokenizer_load_failed",
                "The local tokenizer could not be loaded.",
                missing_is_unavailable=True,
            )
            if not getattr(tokenizer, "chat_template", None):
                raise _Failure(
                    _unsupported_capability(
                        "native_chat_template",
                        "The model tokenizer provides no native chat template.",
                    )
                )
            model = _guarded(
                lambda: runtime.model_class.from_pretrained(
                    snapshot,
                    local_files_only=True,
                    trust_remote_code=False,
                    torch_dtype=getattr(runtime.torch, "bfloat16"),
                ),
                "model_load_failed",
                "The local model could not be loaded.",
                missing_is_unavailable=True,
            )
            model = _guarded(
                lambda: model.to(self._config.device),
                "device_placement_failed",
                "The model could not be placed on the configured device.",
            )
            _guarded(model.eval, "model_eval_failed", "The model could not enter evaluation mode.")

            conversation = [{"role": "user", "content": request.messages[0].content}]
            encoded = _guarded(
                lambda: tokenizer.apply_chat_template(
                    conversation,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                ),
                "template_preparation_failed",
                "The conversation could not be prepared with the native chat template.",
            )
            inputs = _guarded(
                lambda: {key: value.to(self._config.device) for key, value in encoded.items()},
                "device_placement_failed",
                "The model inputs could not be placed on the configured device.",
            )

            def run_generation() -> Any:
                with runtime.torch.inference_mode():
                    return model.generate(
                        **inputs,
                        max_new_tokens=request.parameters.max_output_tokens,
                        **_GREEDY_GENERATION_ARGUMENTS,
                    )

            output = _guarded(run_generation, "generation_failed", "Text generation failed.")

            def decode() -> str:
                prompt_length = inputs["input_ids"].shape[-1]
                continuation = output[0][prompt_length:]
                text = tokenizer.decode(
                    continuation, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
                if type(text) is not str:
                    raise TypeError("decoded output is not text")
                return text

            generated = _guarded(decode, "decoding_failed", "Generated tokens could not be decoded.")
            return self._success_response(request, generated)
        finally:
            tokenizer = model = encoded = inputs = output = None  # noqa: F841

    @staticmethod
    def _success_response(request: ModelRequest, content: str) -> ModelResponse:
        limit = request.parameters.max_output_tokens
        return ModelResponse(
            request_id=request.request_id,
            requested_model=request.model,
            outcome=InferenceOutcome.SUCCESS,
            requested_parameters=request.parameters,
            effective_model=request.model,  # Loaded from this snapshot; not hash-verified.
            content=content,
            finish_reason=FinishReason.UNKNOWN,
            effective_parameters=InferenceParameters(max_output_tokens=limit, do_sample=False),
            parameter_outcomes=(
                ParameterOutcome(
                    "max_output_tokens",
                    ParameterStatus.APPLIED,
                    requested_value=limit,
                    effective_value=limit,
                    detail="Passed to the backend as max_new_tokens.",
                ),
                ParameterOutcome(
                    "do_sample",
                    ParameterStatus.APPLIED,
                    requested_value=False,
                    effective_value=False,
                    detail="Single-sequence greedy generation was requested from the backend.",
                ),
            ),
        )

    @staticmethod
    def _failure_response(
        request: ModelRequest,
        failure: InferenceFailure,
        outcomes: tuple[ParameterOutcome, ...] = (),
    ) -> ModelResponse:
        unsupported = failure.category in (
            InferenceFailureCategory.UNSUPPORTED_CAPABILITY,
            InferenceFailureCategory.UNSUPPORTED_PARAMETER,
        )
        return ModelResponse(
            request_id=request.request_id,
            requested_model=request.model,
            outcome=InferenceOutcome.UNSUPPORTED if unsupported else InferenceOutcome.FAILED,
            requested_parameters=request.parameters,
            parameter_outcomes=outcomes,
            failure=failure,
        )


__all__ = ["LocalExecutionConfig", "LocalModelProvider", "Precision"]
