# Local Inference Foundation

This document records the approved Phase 03 design for local model inference and the preparation made in CRA-37. It distinguishes what exists from what is approved and not yet built.

**Current state:** the [local model catalog](#local-model-catalog) (CRA-38), the [`LocalModelProvider`](#localmodelprovider) (CRA-39), its [controlled inference conditions](#controlled-inference-conditions) (CRA-40), and its [model lifecycle](#model-lifecycle) and [inference measurements](#inference-measurements) (CRA-41, implemented locally and pending owner review) exist. The provider is verified only through test doubles: Transformers and PyTorch are not installed in the development environment, and no model has been downloaded, loaded, or run. Functional compatibility is unverified until CRA-42.

## Scope and Principle

The research evaluates language models and generation architectures, not inference engines. Phase 03 therefore uses one engine so that engine variability does not enter the comparison.

| Approved decision | Meaning |
|---|---|
| Hugging Face Transformers is the only inference engine; PyTorch is the computational framework | No other engine is integrated, and vLLM is not used by the project |
| Exclusively local inference | Inference runs on local model artifacts, with no automatic network access or download |
| One concrete provider, `LocalModelProvider` | A single implementation of the existing `ModelProvider` protocol |
| `ModelProvider` stays the consumer-facing boundary | Consumers never depend on the provider or on the engine |
| Explicit local configuration and pinned model and tokenizer revisions | No implicit latest version |
| Sequential inference, one model resident at a time | No concurrent models or batching across models |
| BF16 as the initial precision candidate, no quantization | Subject to runtime verification |
| Python 3.11 baseline | Initial compatibility baseline |

Model acquisition is a separate preparation operation requiring authorization. It is never part of inference.

### Not Part of Phase 03

Provider-routing gateways, provider registries, multiple-adapter infrastructure, remote inference providers and SDKs, vLLM integration, automatic provider selection, model substitution, fallback, retries, silent input truncation, silent parameter adjustment, inference servers, REST APIs, and distributed application infrastructure.

### Future Extensibility

The `ModelProvider` protocol and the model contracts are provider-independent and stay so. Another implementation, such as a remote one, remains architecturally possible. It is not a planned Phase 03 deliverable, and it would need its own authorization and design.

## Dependency Direction

```mermaid
flowchart LR
    C["Future consumers<br/>(agents, orchestrator)"] --> PB["ModelProvider boundary<br/>(contract)"]
    LP["LocalModelProvider<br/>(implemented, CRA-39)"]
    LP -.->|"implements"| PB
    LP --> TP["Transformers and PyTorch"]
```

`LocalModelProvider` may contain small internal modules for configuration, parameter handling, model lifecycle, measurements, and structured failure handling. CRA-40 added one: `src/models/_conditions.py`, a private, runtime-free module holding the parameter policy, role profiles, context-limit derivation, seed validation, generation-config overrides, and parameter evidence, so that `provider.py` keeps only runtime and orchestration code. It imports neither Transformers nor PyTorch. These are internal responsibilities, not provider-routing layers. The contracts-first direction, independent evaluation, one-way trace architecture, explicit configuration, research profile isolation, and single-process programmatic architecture are unchanged.

## Environments

| | Personal development computer | Shared experimental workstation |
|---|---|---|
| Use | Source, configuration validation, unit, contract, and synthetic integration tests, documentation, Git and Jira workflows | Authorized, controlled functional inference only |
| Needs | Python 3.11 and `requirements-dev.txt` | The provisional `requirements.txt` and a compatible GPU stack |
| Does not need | CUDA, GPU, model weights, Transformers, PyTorch, external services, network access during tests | |
| Hardware and OS | Not assumed to match the workstation | Verified when used |

A successful installation or test run on the development computer shows nothing about runtime compatibility on the workstation. Real inference on the workstation is not part of automated testing.

### Shared GPU Procedure

The workstation is shared and hosts an unrelated GPU workload that must be preserved. A functional inference session follows this policy:

1. Obtain coordinated authorization.
2. Where authorized, temporarily suspend the unrelated GPU workload.
3. Verify that GPU resources are available.
4. Run controlled local inference.
5. Release every resource held by the project.
6. Restore the original workload.
7. Verify that the restoration succeeded.

These are administrative operations outside the application architecture. Application code contains no service-management scripts or privileged commands.

## Dependency Status

Dependencies are in two declarations, both using Python, `venv`, and `pip` with no other dependency-management framework:

| File | Purpose | Installed by |
|---|---|---|
| `requirements-dev.txt` | Development, configuration validation, and GPU-independent tests: Pytest, pytest-asyncio, PyYAML | Developers |
| `requirements.txt` | Provisional local inference runtime: Transformers, PyTorch, PyYAML | Authorized functional inference runs on the experimental workstation |

PyYAML appears in both because configuration is read by both environments. The Contract Tests CI job installs PyYAML 6.0.4 by hash because the model catalog loader needs it.

The runtime versions are classified as follows:

| Level | Content | Status |
|---|---|---|
| Documented compatibility requirements | The Gemma 2 architecture needs Transformers 4.42.0 or later, so the previously declared `transformers==4.41.2` could not load it. The `meta-llama/Llama-3.2-3B-Instruct` model card documents conversational inference with Transformers 4.43.0 or later ([source](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct#use-with-transformers)); this is documented model support, not proof of compatibility with the complete experimental runtime, and the provisional project candidate is 4.46.3. Mistral 7B Instruct v0.3 has no stricter requirement. | To be confirmed against model cards and release notes during CRA-42 |
| Candidate combination | `transformers==4.46.3`, `torch>=2.6.0`, `pyyaml>=6.0` | Declared, provisional |
| Verified on the development computer | Only `requirements-dev.txt`: Python 3.11 with Pytest, pytest-asyncio, and PyYAML. The runtime packages are not installed. | Verified |
| Awaiting workstation verification | PyTorch build and CUDA compatibility, BF16 execution, Transformers with each candidate model, host and GPU memory use | Pending, CRA-42 |

PyTorch 2.6.0 with CUDA 12.4 was observed in an existing workstation environment. That observation does not make it a permanent choice. Accelerate is no longer declared: `LocalModelProvider` places the model with direct PyTorch `model.to(device)` and uses neither `device_map` nor `low_cpu_mem_usage`. The legacy `src/model_runner.py`, which stays unchanged and unauthorized for new executions, may rely on Accelerate; removing the declaration can therefore break that legacy path, which is not restored. No quantization, audio, or multimodal dependency is declared.

Neither file is a fully locked environment: only direct dependencies are pinned or bounded, and transitive versions are resolved at installation. Do not call an environment reproducible until its resolution is captured.

## Approved Requirements for Later Work Items

These are requirements for later implementation. Those assigned to CRA-40 are implemented in the [controlled inference conditions](#controlled-inference-conditions), and measurement in the [inference measurements](#inference-measurements), except for the loading time noted there; the others are not current behavior.

- **Explicit parameters.** Record the effective generation parameters actually used. Where the backend supplies a default, state it explicitly rather than leaving it implicit.
- **Chat templates.** Use each model's own chat template.
- **Message-role compatibility (CRA-40, implemented; see [roles](#message-roles-and-native-chat-templates)).** Never silently convert an unsupported `SYSTEM` message into a `USER` message. Validate the roles the model supports, preserve the input information, reject an incompatible request explicitly, and use the appropriate chat template. Distinguish semantic input equivalence from tokenization equivalence. Gemma 2 role support must be checked against the actual cached tokenizer template.
- **Context limits.** Enforce the model's context limit. Never truncate input silently.
- **Revisions.** Pin the model and tokenizer revisions.
- **Seeds and reproducibility.** Record seeds and the limits of reproducibility.
- **Precision and attention.** Record numerical precision and, where relevant, the attention implementation.
- **Measurement.** Record provenance and scope, and separate model-loading time from inference time.
- **Functional success.** Functional success of inference is distinct from report quality.
- **Functional success requirement.** Recording the outcome of testing all three candidate models is not itself successful integration. Phase 03 closes only with functional inference through `LocalModelProvider` for each of the three candidate models, or with an explicitly approved project-owner exception backed by documented technical evidence. A failure that is correctly represented is still a failure. Verification belongs to CRA-42.

The three existing candidates are `google/gemma-2-2b-it`, `meta-llama/Llama-3.2-3B-Instruct`, and `mistralai/Mistral-7B-Instruct-v0.3`. They are integration candidates, not the final benchmark selection. Their pinned revisions and the catalog schema are in the [local model catalog](#local-model-catalog).

## Local Model Catalog

Implemented in CRA-38 by `src/models/` (`configuration.py`, `resolution.py`). It depends only on `src/contracts/`, the standard library, and PyYAML (loading only); the contracts do not import it. It needs no model cache, weights, Transformers, PyTorch, GPU, or network, and it does not itself implement `LocalModelProvider`, which consumes it.

## LocalModelProvider

Implemented in CRA-39 by `src/models/provider.py` and exported from `src/models`. One concrete class structurally conforming to the existing `ModelProvider` protocol (`get_capabilities`, `generate`), plus its own `release` (CRA-41); no protocol, contract, factory, registry, gateway, or second provider was added. Consumers see only `ModelRequest` and `ModelResponse`.

### Construction and execution configuration

```python
# Requires a future authorized runtime environment (CRA-42); not executed here.
provider = LocalModelProvider(
    catalog=catalog,  # validated ModelCatalog
    execution_config=LocalExecutionConfig(
        cache_root=Path("/path/to/hf/cache"),  # explicit, never defaulted
        device="cuda:0",                       # explicit CUDA device
        precision=Precision.BF16,              # explicit weight precision
        attention_implementation=AttentionImplementation.EAGER,  # explicit, required
    ),
)
response = provider.generate(
    ModelRequest(
        "req-1",
        ModelReference("huggingface", "org/model", "<40-character revision>"),
        (ModelMessage(MessageRole.USER, "Hello"),),
        InferenceParameters(max_output_tokens=64, do_sample=False),
    )
)
```

`LocalExecutionConfig` is immutable. Device, precision, and attention implementation are never selected implicitly: no automatic detection, CPU fallback, precision conversion, FP16, quantization, offloading, SDPA or FlashAttention fallback, or distributed execution. `cuda:0`, BF16, and eager attention are candidate conditions, not verified capabilities. Eager is the only `AttentionImplementation`. The field has no default: omitting it raises `TypeError` at construction, so the condition is always stated by the caller. Unsupported values raise `ValueError` at construction. Constructing or importing the provider loads nothing.

### Local-only loading and runtime isolation

Every load uses the path returned by `resolve_local_snapshot(catalog, model, cache_root)`, so catalog membership, enabled state, and the exact revision are enforced. Tokenizer and model are loaded from that same path with `local_files_only=True` and `trust_remote_code=False`; the model also receives `torch_dtype` (BF16) and `attn_implementation` (`"eager"`). There is no download, mutable revision, other cache, substitution, or remote code. A snapshot that resolves is not proof that the artifacts are complete or compatible; missing artifacts surface as a structured failure.

Offline prerequisite: `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` must be set in the environment before the runtime is initialized, because the libraries read them at import and keep that state. The provider never sets them, mutates library constants, reloads modules, or repairs a runtime initialized online. Enforcement is fail-closed with `PROVIDER_ERROR` / `offline_not_established` and a fixed description:

1. Before the runtime is initialized, both environment variables must equal `"1"`. If the Hugging Face Hub or Transformers modules are already initialized in the process, their effective state (`huggingface_hub.constants.HF_HUB_OFFLINE`, `transformers.utils.is_offline_mode()`) must already be offline.
2. After the runtime is imported, both effective states are verified and must be exactly `True`, before any tokenizer or model is loaded. An unavailable, failing, or non-boolean reading is indeterminate and rejected.

Recovery is to start a fresh Python process with the offline configuration established before runtime initialization. A correctly initialized offline runtime is accepted for sequential requests. This check complements `local_files_only=True` and the local snapshot path; it is a state check of the imported libraries, not an operating-system network sandbox, and it does not protect against third-party code that alters global runtime state. Reading the Hub flag uses `huggingface_hub`, an existing transitive dependency of Transformers; it is not declared as a direct dependency, and the resolved versions are verified in CRA-42.

Transformers and PyTorch are imported only inside `_load_runtime()` in `provider.py`, when a generation executes. Importing `src.models`, constructing the provider, resolving snapshots, and looking up capabilities import neither. Only `provider.py` may import Transformers, PyTorch, or (lazily, to read the offline flag) `huggingface_hub`.

### Controlled inference conditions

Implemented in CRA-40 inside the existing `LocalModelProvider` (`src/models/provider.py`, with the private `src/models/_conditions.py`). No production contract, provider, registry, or framework was added; `InferenceParameters`, `ParameterOutcome`, `ModelCapabilities`, and `InferenceFailure` are used unchanged. A condition the caller states is honoured or rejected through a structured failure. Nothing is ignored, defaulted, adjusted, truncated, converted, or retried. A contract value of `None` means "unspecified", never "disabled", "neutral", or "zero".

The Transformers behavior described below was reviewed against the 4.46.3 source (the project candidate) without installing it. The installed version is verified only in CRA-42.

#### Supported parameters

| Parameter | Support |
|---|---|
| `do_sample` | Supported, mandatory |
| `temperature` | Sampling only; mandatory and positive for sampling |
| `top_p`, `top_k` | Sampling only |
| `repetition_penalty` | Supported |
| `max_output_tokens` | Supported, mandatory, passed as `max_new_tokens` |
| `seed` | Supported; mandatory for sampling, optional for greedy |
| `frequency_penalty`, `presence_penalty` | Unsupported; never simulated through `repetition_penalty` |
| `stop_sequences` | Unsupported in CRA-40 |
| Provider options | Unsupported; nothing a consumer states is forwarded to Transformers |

Support for a parameter does not mean support for every value or combination. Beyond the contract's structural validation, the provider rejects a positive-temperature violation under sampling (temperature zero is not converted to greedy decoding), sampling-only parameters stated with `do_sample=False`, and seeds outside `0` to `2**64-1` (PyTorch would remap negative seeds, which would modify the requested value). The backend requires `temperature`, `top_p`, and `repetition_penalty` as floats. An integer is converted only if the float is exactly equal; an integer that would be rounded (for example `2**53 + 1`) or overflows is rejected before anything is loaded with `UNSUPPORTED_PARAMETER` and an `UNSUPPORTED` outcome. A value is never rounded, and the requested value is never altered.

#### Greedy and sampling policy

| Parameter | Greedy | Sampling |
|---|---|---|
| `do_sample` | Explicit `False` | Explicit `True` |
| `temperature` | Not applicable | Explicit positive value |
| `top_p` | Not applicable | Requested, or explicit default `1.0` |
| `top_k` | Not applicable | Requested, or explicit default `0` (no filtering) |
| `repetition_penalty` | Requested, or explicit default `1.0` | Requested, or explicit default `1.0` |
| `max_output_tokens` | Explicit positive integer | Explicit positive integer |
| `seed` | Optional | Mandatory |
| `num_beams`, `num_return_sequences` | 1 | 1 |
| `return_dict_in_generate` | `False` | `False` |

The defaults are provider policy, not backend inheritance: in 4.46.3 the backend's own `top_k` default is 50 and an omitted `top_k` would otherwise filter. A missing mandatory condition is `UNSUPPORTED_CAPABILITY` (`implicit_generation_conditions`); a stated but unusable parameter is `UNSUPPORTED_PARAMETER` with an `UNSUPPORTED` outcome. `max_output_tokens` is an upper bound, not a guarantee of that many generated tokens.

#### Request-local GenerationConfig resolution

For each request the provider deep-copies the loaded model's own `generation_config`, applies explicit overrides with `GenerationConfig.update`, reads every override back, checks that `get_generation_mode()` is exactly `greedy_search` or `sample`, and passes the result as `generation_config=`. The model's configuration is never mutated, and in 4.46.3 an explicit configuration also bypasses the legacy path that can reassign `model.generation_config`. If an override is unknown, not honoured, or the resulting strategy differs, generation does not run (`PROVIDER_ERROR`, `generation_config_resolution_failed`).

| Kind | Settings |
|---|---|
| Controlled per request | `do_sample`, `max_new_tokens`, `temperature`, `top_p`, `top_k`, `repetition_penalty`, `num_beams=1`, `num_return_sequences=1`, `return_dict_in_generate=False` |
| Controlled to exclude other strategies | `penalty_alpha`, `constraints`, `force_words_ids`, `prompt_lookup_num_tokens`, `dola_layers` cleared; beam-only `early_stopping`, `num_beam_groups`, `diversity_penalty`, `length_penalty` neutral (so neither strategy becomes beam, contrastive, constrained, assisted, or DoLa decoding); `is_assistant=False` and `assistant_confidence_threshold` cleared, because in 4.46.3 an assistant-mode configuration with a positive threshold adds a confidence stopping criterion that can end ordinary generation early |
| Controlled so an undeclared filter cannot alter sampling | `min_p` cleared, `typical_p=1.0`, `epsilon_cutoff=0.0`, `eta_cutoff=0.0` |
| Controlled so an inherited value cannot contradict the output budget | `min_length=0`, `min_new_tokens`, `max_time`, `stop_strings` cleared |
| Preserved, recorded with their resolved value when non-neutral | `no_repeat_ngram_size`, `encoder_no_repeat_ngram_size`, `encoder_repetition_penalty`, `bad_words_ids`, `sequence_bias`, `suppress_tokens`, `begin_suppress_tokens`, `forced_bos_token_id`, `forced_eos_token_id`, `forced_decoder_ids`, `exponential_decay_length_penalty`, `renormalize_logits`, `remove_invalid_values`, `guidance_scale`, `token_healing`, `watermarking_config`, `use_cache`, `cache_implementation`, `cache_config`, `generation_kwargs` (one `inherited_<setting>` entry each; see [evidence](#requested-and-effective-parameter-evidence)) |
| Preserved | Special tokens (`eos_token_id`, `pad_token_id`, `bos_token_id`) and cache settings such as a model's native `cache_implementation`; `eos_token_id` and `pad_token_id` are recorded when set |
| Not observable | `pad_token_id` left unset natively is resolved from `eos_token_id` by the backend during generation preparation; that value is reported as unconfirmed |

Sampling filters (`temperature`, `top_k`, `top_p`, `min_p`, `typical_p`, `epsilon_cutoff`, `eta_cutoff`) are applied by 4.46.3 only when `do_sample` is true, which is why they stay neutral and unused under greedy decoding.

#### Message roles and native chat templates

The tokenizer's own chat template from the exact authorized snapshot is used with the generation prompt, with the original roles, order, and content. There is no fallback template, no role conversion, and no domain prompt construction. The provider does not claim tokenization equivalence: semantically equivalent messages produce different token counts on different tokenizers, and constructing equivalent benchmark inputs belongs to downstream consumers.

A supported sequence is an optional leading `SYSTEM` message followed by strictly alternating `USER` and `ASSISTANT` turns that begin and end with `USER`. `SYSTEM` and `ASSISTANT` are accepted only for a model whose exact `(model_id, revision)` has a role profile with that role established. Anything else is rejected before any model is loaded with `UNSUPPORTED_CAPABILITY`: `message_role` (a role without established support), `message_sequence` (invalid order), `message_content` (content a template would trim), `native_chat_template` (none exists), `native_template_message_profile` (the template raised its own rejection), or `native_template_message_preservation` (see below).

| Candidate (pinned revision) | `USER` | `SYSTEM` | `ASSISTANT` | Evidence |
|---|---|---|---|---|
| `google/gemma-2-2b-it` | Supported | Unknown | Unknown | The pinned `tokenizer_config.json` is in a restricted repository and returned HTTP 401 anonymously; the template was not inspected. |
| `meta-llama/Llama-3.2-3B-Instruct` | Supported | Unknown | Unknown | Same: HTTP 401; not inspected. |
| `mistralai/Mistral-7B-Instruct-v0.3` | Supported | Unsupported | Supported, alternating only | The pinned template was inspected. It accepts a leading system message but merges it into the final user turn (`[INST] <system>\n\n<user>[/INST]`), relocating and combining it. After that, roles must alternate, `ASSISTANT` content is trimmed (content with surrounding whitespace is therefore rejected, not altered), and it defines no separate generation prompt (the `[/INST]` ending serves). |

`USER` for Gemma and Llama is the accepted CRA-39 single-message profile and is not new template evidence. Their `SYSTEM` and `ASSISTANT` support stays unknown and such messages are rejected, not guessed, until CRA-42 inspects the actual cached templates; the Gemma 2 requirement in this document is unchanged. Mistral's `[TOOL_CALLS]` and tool roles are out of scope: only the three contract roles exist.

#Preservation is verified exactly, without whitespace normalization or substring search. The provider renders the real conversation once and a probe conversation of the same roles whose contents are unique sentinels. The probe's rendering is the template's content-independent markup. It must contain every sentinel exactly once and in order, and substituting the exact supplied contents into it must reproduce the real rendering byte for byte. That rejects a template that trims or escapes content, drops, repeats, merges, or reorders turns, regardless of repeated or overlapping message text. The validated rendering is then tokenized once, with `add_special_tokens=False` and without truncation or padding, as 4.46.3's own `apply_chat_template` does, so the checked text is the tokenized text. A template that inherently alters content (for example by trimming) therefore makes a request with such content unsupported instead of silently transforming it. Whether the Gemma and Llama templates do so is unknown until CRA-42. The check cannot show that a role was not reinterpreted, and it does not judge the template's own markup.

#### Context-limit enforcement

Before any weights are loaded, with the tokenized template output (including its special tokens and the generation prompt): `input_tokens + max_output_tokens <= effective_context_limit`. An excess is `CONTEXT_LIMIT_EXCEEDED` (`FAILED`); nothing is truncated, reduced, or substituted. The same input count is reported as [usage](#inference-measurements).

The limit is derived from authorized snapshot metadata, never invented:

* **Architectural limit (required):** `max_position_embeddings` in the snapshot's `config.json`, a positive integer. A sliding-window size is a different quantity and is not used; neither is `GenerationConfig.max_length`.
* **Tokenizer limit (optional):** `model_max_length`. A value at or above `10**20` is a Transformers sentinel (`int(1e30)` by default) meaning unknown, not a limit and not unlimited; a real value can only lower the effective limit.

If the architectural limit is missing or invalid, execution is rejected before the runtime is imported with `UNSUPPORTED_CAPABILITY` (`context_limit`). An unknown limit is never reported as overflow. `get_capabilities` declares the same value as `max_context_tokens`, or leaves it unknown.

#### Seed handling

A seed is validated against `0` to `2**64-1` and never altered. Sampling requires one; greedy permits one. `torch.manual_seed` seeds every CUDA device, which could not then be fully restored, so the provider instead captures and later restores exactly two states, the CPU generator and the configured CUDA device, and seeds exactly those (`default_generator.manual_seed` and `torch.cuda.manual_seed` under that device). It reads `initial_seed()` back from both before generation and rejects the request (`seed_not_established`) if either differs. Restoration runs on success, failure, and interruption; a restoration failure is reported (`rng_state_not_restored`) rather than ignored. The informational `initial_seed()` value is not restored; the generator state, which determines later draws, is. Other devices, Python's `random`, and NumPy are untouched, and no global deterministic setting is changed. Execution is sequential.

#### Requested and effective parameter evidence

Requested parameters are returned untouched. Effective values come only from the validated plan (explicit defaults included) or from backend state that was read back; a requested value is never copied into an effective record, and `ADJUSTED` is never used.

| Outcome | Meaning here |
|---|---|
| `APPLIED` | Effective value established (a default has no requested value) |
| `UNSUPPORTED` | An explicitly requested condition cannot be honoured |
| `UNCONFIRMED` | Not available; no value is fabricated |
| `NOT_APPLICABLE` | Does not participate: sampling parameters under greedy decoding; `seed` when none was requested |

Provider-specific evidence (these names are not accepted as request options): `decoding_strategy`, `num_beams`, `num_return_sequences`, `return_dict_in_generate`, `weight_precision`, `attention_implementation`, `device`, `eos_token_id`, `pad_token_id`, `context_limit_tokens`, and one `inherited_<setting>` entry for each preserved inherited setting that differs from its neutral value. Each such entry carries the resolved value as a bounded structured value (lists become tuples, mappings need `str` keys, and a backend object is represented only through its own `to_dict()`). The bound is structural and is enforced during a single iterative traversal before anything is frozen or copied: at most 1,024 nodes, counting every scalar, every container (empty ones included) and every mapping key once per occurrence (a repeated reference is counted each time), and at most 16 levels of nesting. Traversal stops at the first node over the budget, uses no Python recursion, and rejects a container that contains itself. A repeated reference that is not a cycle is accepted while within the budget. A setting that cannot be read or represented faithfully, exceeds the bound, is cyclic or too deep, or is rejected by the evidence contract is reported as `UNCONFIRMED` with no value. The bounds apply to what a backend object's `to_dict()` returns; the cost of `to_dict()` itself is not bounded, and the size of a single string is not limited. A neutral setting adds no entry, so an absent entry means "read and neutral". Not every possible backend setting is recorded: only the fixed, listed set that can affect the supported execution path. The finish reason stays `UNKNOWN`, there are no usage measurements, and no prompt, output, backend object, or absolute path is recorded.

#### Precision and attention

The model loads with explicit `torch_dtype` BF16 and `attn_implementation="eager"` through the supported 4.46.3 path, with direct `model.to(device)` placement, no `device_map`, quantization, offloading, CPU fallback, or SDPA/FlashAttention fallback. After loading, `model.dtype`, `model.config._attn_implementation`, and `model.device` are read. A value conflicting with the configuration fails the request (`effective_precision_mismatch`, `effective_attention_mismatch`, `effective_device_mismatch`); an unavailable one is reported as unconfirmed. A reported BF16 weight dtype is not proof that every operation runs in BF16, and eager-attention compatibility, memory, and BF16 behavior are unverified until CRA-42.

#### Failure mapping

| Condition | Representation |
|---|---|
| Other provider, unestablished role, invalid sequence or content, missing mandatory condition, unknown context limit, no native chat template, template rejection or message loss | `UNSUPPORTED` outcome, `UNSUPPORTED_CAPABILITY` |
| Unsupported stated parameter, option, combination, or out-of-range seed | `UNSUPPORTED` outcome, `UNSUPPORTED_PARAMETER` with an `UNSUPPORTED` parameter outcome |
| Input plus output budget over the context limit | `FAILED`, `CONTEXT_LIMIT_EXCEEDED` |
| Undeclared, disabled, or invalid model; missing snapshot or artifacts | `FAILED`, `MODEL_UNAVAILABLE` |
| Invalid, unsafe, or unreadable cache | `FAILED`, `PROVIDER_ERROR` |
| Offline prerequisite or runtime unavailable | `FAILED`, `PROVIDER_ERROR` |
| Tokenizer or model loading, device placement, template, tokenization, generation configuration, seeding or restoration, generation, or decoding failure; effective precision, attention, or device mismatch | `FAILED`, `PROVIDER_ERROR` |
| Previous model still referenced after its release (`release_failed`) | `FAILED`, `PROVIDER_ERROR` |
| Out of memory (`OutOfMemoryError` or a subclass, `MemoryError`) | `FAILED`, `RESOURCE_EXHAUSTED` |

Descriptions are fixed English text with a stable `provider_error_code`; backend exception text, paths, prompts, and generated content are never included. Process-interruption exceptions are not caught. The `provider_error_code` identifies the stage, so exhaustion while loading, placing, and generating stays distinguishable. Exhaustion is recognized by exception type only, never by message text, so a backend that reports it as a generic error is a `PROVIDER_ERROR`. The effect of each failure on the loaded model is described in [model lifecycle](#model-lifecycle).

#### Reproducibility limitations

Applying a seed does not guarantee identical output. Identical seeds do not imply identical samples across different models, and reproducibility is not guaranteed across devices, libraries, library versions, or numerical implementations (BF16 arithmetic, kernels, and atomic operations can differ). Different tokenizers yield different token counts from equivalent text. CRA-40 makes conditions explicit, validated, and recorded; it does not establish experimental reproducibility.

| Level | Scope | Status |
|---|---|---|
| CRA-40, controlled implementation | Explicit request resolution, validated generation conditions, capability and role compatibility, context enforcement, seed handling, requested and effective evidence, explicit precision and attention | Implemented; verified only with test doubles |
| CRA-42, functional verification | Installed dependency versions, actual cached tokenizer templates, candidate-model compatibility, effective generation configuration, actual seed behavior, CUDA and BF16 compatibility, eager attention, functional inference, absence of network activity | Not executed |
| Phase 09, experimental reproducibility | Repeated controlled executions, model and architecture comparisons, variability analysis, interpretation | Not started |

#### Usage examples (not executed)

```python
# Not executed: requires an authorized runtime environment (CRA-42).
greedy = InferenceParameters(max_output_tokens=256, do_sample=False)
sampled = InferenceParameters(
    max_output_tokens=256, do_sample=True, temperature=0.7, top_p=0.9, seed=1234
)  # top_k omitted: the explicit default 0 applies and is recorded as such.
messages = (ModelMessage(MessageRole.USER, "Hello"),)
response = provider.generate(ModelRequest("req-1", model, messages, sampled))
# On success, response.parameter_outcomes holds, per parameter, the requested and effective
# values, for example top_k: APPLIED, requested None, effective 0.
# An unknown context limit, or SYSTEM for a model without established support, instead
# returns an UNSUPPORTED response with an UNSUPPORTED_CAPABILITY failure.
```

#### Verification and deferred responsibilities

Behavior is verified only with synthetic catalogs and caches and runtime test doubles (`tests/models/`, with `runtime_doubles.py` reflecting the relevant 4.46.3 behavior); no GPU, weights, runtime library, or network is used. This does not establish Transformers, PyTorch, CUDA, BF16, or model compatibility.

CRA-42 must confirm with the real runtime: installed versions against the reviewed 4.46.3 behavior (`GenerationConfig.update`, `get_generation_mode`, explicit `generation_config`, logits-processor activation, `apply_chat_template`); the actual cached templates and roles of Gemma 2 and Llama 3.2 (unknown here) and Mistral's reviewed template; real `config.json` and tokenizer limits of the three models; that `model.dtype`, `config._attn_implementation`, and `model.device` report as assumed; eager attention and BF16 on CUDA, including Gemma 2's sliding-window and hybrid-cache behavior; seeding behavior of `torch.cuda.manual_seed` and state restoration; that offline loading makes no network request; functional inference; that a dropped model is actually unreferenced and its GPU memory reusable before the next load, including any cache the backend keeps on the model between requests; that a reused model behaves like a freshly loaded one; and that the returned sequence and the generation duration mean what [inference measurements](#inference-measurements) states on CUDA.

### Model lifecycle

Implemented in CRA-41 inside `LocalModelProvider`. At most one model is resident per provider; execution is sequential, and the provider is not thread-safe.

| State | Meaning | Next request |
|---|---|---|
| Empty | No model was loaded, or the last one is confirmed unreferenced | Loads |
| Resident | A loaded, placed, and verified model is published with its tokenizer | Reuses it if compatible, otherwise releases it and then loads |
| Uncertain | A model was dropped but something still references it | Repeats the check; `release_failed` and no load until the model is gone |

- **Loading.** Construction and capability lookup load nothing. The first request that passes the parameter, role, authorization, offline, template, and context checks loads the model. It is published only after placement, evaluation mode, and the effective-state check succeed.
- **Compatibility key.** The exact `ModelReference` (provider, model, revision) and the whole `LocalExecutionConfig` (cache root, device, precision, attention implementation). The other loader arguments are constant. Generation parameters are request-local and not part of the key. Precision, attention, and device are read back at load, and that reading is the evidence of every request served by the same instance.
- **Switching.** An incompatible request is validated first, with its own tokenizer, so a rejected request leaves the resident untouched. The resident is then released before the replacement is loaded. If loading fails, no model is resident and the previous one is not restored. Two tokenizers, never two models, can exist briefly during validation.
- **Release.** `LocalModelProvider.release()` is idempotent and safe when nothing is loaded. It belongs to the concrete class; the `ModelProvider` protocol is unchanged. It drops the references, runs a garbage collection only if the model is still alive, and returns `None` or an `InferenceFailure` (`PROVIDER_ERROR`, `release_failed`).
- **Memory.** `None` from `release()` means that the Python model object is gone, not that GPU memory was returned to the device. The CUDA cache is not emptied. A model object that fails inside the backend loader, before it is returned, cannot be tracked.

| Failure | Resident model |
|---|---|
| Request rejected, or any failure before the first device operation (authorization, offline state, template, tokenization, context limit) | Kept |
| Replacement loading, placement, or verification | None: the previous one was already released and the new one is never published |
| Input placement, generation configuration, random state, generation (including out of memory), or decoding; interruption during any of them | Discarded, because the backend state is not proven safe |

Discarding is conservative: some of these failures would leave the model usable, at the cost of one reload by the next request. Nothing is retried. A request reports its own failure; if the cleanup after it is uncertain, the next `release()` or loading attempt reports `release_failed`.

### Inference measurements

Implemented in CRA-41 through the existing `InferenceUsage`. Every measurement is `LOCALLY_OBSERVED` with scope `PROVIDER_EXECUTION`.

| Field | Definition |
|---|---|
| `input_tokens` | Length of the tokenized native-template rendering given to the model, including template, special, and generation-prompt tokens. The same count is used for the context limit. |
| `output_tokens` | Token identifiers returned after the prompt, including special tokens such as end of sequence, which the returned text omits. It is not the token count of the returned text. |
| `duration` | Wall-clock seconds of the completed `model.generate` call, from the monotonic `time.perf_counter`. |
| `total_tokens` | Never reported: a sum would not be an observation. |

`duration` excludes model loading, input preparation, seeding, and decoding. It is host time, not GPU kernel time: no CUDA synchronization is forced. `InferenceUsage` has a single duration, so loading time and total request time are not reported; they are not mixed into this value. The separate loading time listed in the [requirements](#approved-requirements-for-later-work-items) therefore remains unrecorded under the current contract.

An unavailable measurement is `None`; zero is only an observed zero, such as an empty continuation. A failed request keeps what was observed before the failure: for example, a context-limit rejection reports `input_tokens`, and a decoding failure also reports `output_tokens` and `duration`. A generation that fails has no duration. Because usage is now reported, `get_capabilities` declares `token_usage_reporting` as `SUPPORTED`.

### Schema (version 1)

```yaml
schema_version: 1
catalog_id: local_model_catalog
version: "1.0.0"

models:
  - name: gemma_2b
    provider: huggingface
    model_id: google/gemma-2-2b-it
    revision: "299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8"
    enabled: true
```

| Field | Meaning |
|---|---|
| `schema_version` | Serialization format version. Only the integer `1` is accepted |
| `catalog_id` | Stable identity of the catalog |
| `version` | Version of the declared contents. Any change to the contents requires an explicitly updated value; nothing generates or manages versions |
| `name` | Unique alias, referred to by experiment declarations (`ModelCatalogEntry.alias`) |
| `provider` | Exactly `huggingface` in the operational catalog. It names the existing model identity; it does not authorize Hugging Face API inference, network access, or downloads |
| `model_id` | `namespace/repository` |
| `revision` | Mandatory full 40-character lowercase hexadecimal commit identifier |
| `enabled` | Boolean authorization for assignment |

Each record becomes a `ModelCatalogEntry` with a `ModelReference(provider, model_id, revision)`, and the file becomes a `ModelCatalog`. Existing contract behavior (immutability, unique aliases, unique exact references, `entry`, `entry_for`) is reused unchanged. The generic contracts still allow unknown revisions; only the operational catalog does not.

The three revisions were observed in the experimental workstation cache. Their presence in the catalog does not establish cryptographic integrity, artifact completeness, or functional compatibility.

### Validation

The loader uses PyYAML safe parsing and rejects, without normalizing or skipping anything: malformed YAML; empty or multi-document files; a non-mapping top level; unknown or missing fields; duplicate mapping keys; unsupported or Boolean schema versions; wrong scalar types; empty catalogs; explicit YAML tags; anchors, aliases, and merge keys; ambiguous Boolean spellings (`yes`, `no`, `on`, `off`); providers other than `huggingface`; missing, null, mutable (`main`, tags, `latest`), abbreviated, uppercase, or malformed revisions; and duplicate aliases or model references.

Supported model identifier subset: exactly `namespace/repository`, where each component has at most 96 ASCII letters, digits, `.`, `_`, or `-`, starts and ends with a letter or digit, and contains neither `--` (the cache directory separator) nor `..`. URLs, absolute paths, backslashes, traversal, and extra separators are therefore rejected. Hugging Face names outside this subset are intentionally unsupported.

### Configured, enabled, resolved, verified

| State | Meaning | CRA-38 |
|---|---|---|
| Configured | Structurally declared in a valid catalog | Yes |
| Enabled | `enabled: true`; authorized for assignment | Yes |
| Locally resolved | The exact snapshot location was found in a supplied cache | Yes |
| Functionally verified | Loading and inference actually succeeded | No (CRA-42) |

A valid catalog loads without a cache. An enabled model whose snapshot is missing is not an invalid catalog: the condition is reported when that model is requested for resolution. A disabled model stays declared but cannot be resolved, and a catalog with only disabled models is valid. No availability field exists in the YAML, and nothing selects another model when one is disabled or unavailable.

### Local snapshot resolution

`resolve_local_snapshot(catalog, model, cache_root)` is the execution-facing interface. It verifies that `model` (exact provider, model identifier, and revision) is declared in `catalog` through `ModelCatalog.entry_for` and enabled, and only then looks at the filesystem. A lower-level lookup exists but is private. The cache root is supplied by the caller; no path is stored in configuration and no environment variable or default location is consulted.

Supported layout (Hugging Face cache):

```text
<cache_root>/models--<namespace>--<repository>/
    blobs/
    refs/
    snapshots/<exact_revision>/
```

The exact declared revision is looked up directly. Mutable `refs` are not consulted, and no other revision, repository, or cache root is searched. Resolution is read-only: it creates, repairs, and modifies nothing, and uses no Hugging Face client, Transformers, PyTorch, or network.

Safeguards: the cache root must be an existing directory (a symbolic link to one is accepted and its target becomes the authorized location); the repository, `snapshots`, and snapshot directories must exist and resolve to exactly their expected location inside it; and the snapshot must contain a readable regular `config.json`. That file may be a symbolic link, as in real Hugging Face caches, if it resolves to a regular file inside the same repository's `blobs/` directory. Broken, looping, or escaping links are rejected.

A successful result means only that the exact snapshot directory exists and has a readable regular `config.json`. It does not show that weights or the tokenizer are present or compatible, or that content is intact.

### Errors

All failures derive from `ModelCatalogError`: `CatalogConfigurationError` (with `UnsupportedProviderError` and `InvalidModelIdentityError`) for the catalog, and `ModelResolutionError` for resolution (`UndeclaredModelError`, `DisabledModelError`, `SnapshotNotFoundError`, `InvalidCacheLayoutError`, `CacheAccessError`). Messages are concise and omit filesystem paths. They are not mapped to `ModelResponse` or inference failures; that belongs to CRA-39.

### Usage

```python
from pathlib import Path

from src.models import load_model_catalog, resolve_local_snapshot

catalog = load_model_catalog(Path("config/models.yaml"))
entry = catalog.entry("gemma_2b")  # explicit selection; None if undeclared
snapshot = resolve_local_snapshot(catalog, entry.model, Path("/path/to/hf-cache"))
```

The cache path above is a placeholder for a location the caller authorizes. The example runs no inference and does not imply that the snapshot is complete or functionally verified.

### Legacy runner restriction

`src/model_runner.py` and `src/utils.py` are unchanged and are not authorized for new experimental executions. Their direct model loading does not establish local-only execution, and `src/utils.py` does not enforce the catalog policy. They are not wrapped or reused as the future provider and remain pending verified replacement and controlled retirement in CRA-43. This does not technically prevent every source path from accessing the network.

## Legacy Replacement Strategy

`src/model_runner.py` and `src/utils.py` are preserved unchanged during CRA-37. They are not wrapped as the new provider, and no parallel permanent inference path is introduced.

Known incompatibilities with the approved architecture:

| Legacy behavior | Conflict |
|---|---|
| Hard-coded per-model generation defaults | Parameters must be explicit and recorded |
| Silent input truncation | Context limits must be enforced explicitly |
| FP16 execution on GPU | BF16 is the initial candidate |
| Implicit CPU fallback | No automatic fallback |
| Model cache keyed without revision or execution configuration | Revision and execution identity must be explicit |
| Domain-specific output cleanup | Outside the inference boundary |
| Unstructured execution results | The model contracts require structured responses and failures |
| Limited inference evidence | Measurements and provenance are required |
| `src/utils.py` reads model YAML without catalog validation | A validated catalog is required |

Replacement sequence:

1. CRA-37: preserve the legacy files and document this strategy.
2. CRA-38: introduce the validated local model catalog (implemented locally; the legacy files stay unchanged).
3. CRA-39: introduce the concrete local provider.
4. CRA-40: controlled inference conditions (implemented).
5. CRA-41: complete lifecycle, measurement, and failure handling (implemented locally; pending owner review).
6. CRA-42: verify functional replacement.
7. CRA-43: retire obsolete legacy components where replacement has been established.

Retirement requires an established replacement for each responsibility, verified in CRA-42. It is not decided here.

## Test Organization

Suites are `tests/domain/`, `tests/contracts/`, `tests/integration/`, and `tests/models/`. `tests/models/` tests the operational model catalog (loader, snapshot resolution, the versioned `config/models.yaml`, and dependency boundaries) with synthetic catalogs and temporary synthetic Hugging Face cache directories, and blocks network access.

The **Contract Tests** job runs, as separate unfiltered steps, `python -m pytest tests/domain tests/contracts`, `python -m pytest tests/integration`, and `python -m pytest tests/models`. It installs Pytest and PyYAML 6.0.4 by hash and no inference runtime package.

The required check names stay **Static Validation** and **Contract Tests**. No new required job is introduced, and the repository ruleset is unchanged. Tests remain GPU-independent, download no models, use no external inference service, and use controlled test doubles instead of runtime inference packages where those suffice.
