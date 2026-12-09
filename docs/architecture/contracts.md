# Conceptual Contracts

This document describes the contracts through which components interact and the responsibilities each contract carries. The domain contracts are implemented in `src/domain/` and are described as built. Every other contract below is conceptual: no Python classes exist for it, and its names and fields are not final. Contracts are defined and tested in Phase 02; see [overview.md](overview.md#status-terminology) for status terminology.

Domain contract names (for example `CaseFact`) are the names of the implemented classes. Identifiers of other contracts written in code font are **provisional contract names**: they fix vocabulary for the documentation and may change when those contracts are implemented.

## Contract Principles

- A contract states what a component promises to provide or accept, not how it does so.
- Contracts depend on no concrete component. They sit at the bottom of the [dependency graph](components.md#dependency-direction).
- Contracts are expressed in Python for single-process, programmatic use.
- Each contract is introduced together with its contract tests.

## Domain Contracts

Status: **Implemented** (Phase 02, work item CRA-28) in `src/domain/`. The entities are immutable, structurally validated, and use only the Python standard library. They import no provider, agent, orchestrator, evaluator, exporter, or legacy model module.

| Contract | Module | Represents |
|---|---|---|
| `InputArtifact` | `artifacts.py` | One original or derived input (text, audio, form, or document) with its source reference and language. |
| `FactObservation` | `facts.py` | One piece of information attributed to one source artifact, with its evidence status. |
| `CaseFact` | `facts.py` | One extensible piece of case information, its information status, and its observations. |
| `CaseContext` | `case.py` | An immutable snapshot of the consolidated information about one case. |
| `ClarificationRequest` | `clarification.py` | A request for additional information about specific facts, and its resolution state. |
| `ConversationState` | `conversation.py` | Where an interaction stands: stage, collected input, and clarification requests. |
| `ReportSection` | `report.py` | Generated narrative for one section, with references to the facts it draws on. |
| `ReportDocument` | `report.py` | An ordered report with an explicit completeness definition, independent of any output format. |

Controlled categories live in `enums.py`; immutable structured values in `values.py`. Report types, fact keys, and section types are open strings, not enumerations.

### Fields

| Contract | Fields |
|---|---|
| `InputArtifact` | `artifact_id`, `kind: InputKind`, `source_reference`, `language`, `content`, `content_reference`, `media_type`, `derived_from` |
| `FactObservation` | `observation_id`, `value`, `source_artifact_id`, `evidence_status: EvidenceStatus`, `source_locator`, `verification_reference` |
| `CaseFact` | `fact_id`, `key`, `status: InformationStatus`, `observations`, `selected_observation_id`, `resolution_reference` |
| `CaseContext` | `case_id`, `report_type`, `revision`, `artifacts`, `facts` |
| `ClarificationRequest` | `request_id`, `case_id`, `target_fact_ids`, `question`, `status: ClarificationStatus`, `response_artifact_ids`, `resolution_note` |
| `ConversationState` | `conversation_id`, `case_id`, `context_revision`, `stage: ConversationStage`, `collected_artifact_ids`, `clarification_requests` |
| `ReportSection` | `section_id`, `section_type`, `content`, `source_fact_ids` |
| `ReportDocument` | `report_id`, `case_id`, `context_revision`, `report_type`, `language`, `sections`, `required_section_types`, `status: ReportStatus` |

### Enumerations

All members are string-valued with stable lowercase values (for example `pending_clarification`).

| Enumeration | Members |
|---|---|
| `InformationStatus` | `SUPPLIED`, `UNKNOWN`, `CONTRADICTORY`, `PENDING_CLARIFICATION`, `NOT_APPLICABLE` |
| `EvidenceStatus` | `REPORTED`, `VERIFIED`, `UNVERIFIED` |
| `InputKind` | `TEXT`, `AUDIO`, `FORM`, `DOCUMENT` |
| `ClarificationStatus` | `OPEN`, `RESOLVED`, `UNRESOLVED`, `CANCELLED` |
| `ConversationStage` | `COLLECTING_INPUT`, `CONSOLIDATING_CONTEXT`, `CLARIFYING`, `GENERATING_SECTIONS`, `ASSEMBLING_REPORT`, `COMPLETED`, `FAILED`, `CANCELLED` |
| `ReportStatus` | `PARTIAL`, `COMPLETE` |

`COMPLETED` refers to completion of the structured report workflow; export is outside it.

### Relationships

```text
CaseContext ──┬── InputArtifact[]            (derived_from → other artifacts of the context)
              └── CaseFact[] ── FactObservation[] ── source_artifact_id → InputArtifact
ConversationState ── ClarificationRequest[]  (target_fact_ids → CaseFact.fact_id, by reference)
ReportDocument ── ReportSection[]            (source_fact_ids → CaseFact.fact_id, by reference)
```

`ConversationState` and `ReportDocument` refer to a case by `case_id` and `context_revision`. They do not embed the `CaseContext`.

### Information Status

A `CaseFact` is always in exactly one of the following states. The distinction is part of the data, not a convention in prose. Missing information is never inferred from a value being `False`, `0`, empty, or `None`.

| State | Meaning | Structural rule |
|---|---|---|
| Supplied | Stated by a user or input source. | At least one observation. One observation is the unambiguous value. Several require an explicit `selected_observation_id` and a `resolution_reference`, and all observations are kept. |
| Unknown | Not provided. | No observations and no selection. |
| Contradictory | Two or more sources conflict. | At least two observations, none selected. |
| Pending clarification | A clarification request is open for it. | Any number of earlier observations are kept, none selected. |
| Not applicable | Does not apply to this case. | No observations and no selection. Distinct from Unknown. |

Generated narrative is not a case-fact state. It belongs to a `ReportSection`, which keeps it separate from source information.

The domain does not detect or resolve conflicts, and equal values are never treated as agreement. When a clarification ends without resolving a gap or conflict, the later conversation workflow represents the information explicitly as Unknown or Contradictory. That workflow is not implemented.

### Provenance Rules

- Every observation identifies the input artifact it came from (`source_artifact_id`), and optionally the location within it (`source_locator`).
- A **reported statement** (what someone said) is distinct from an **independently verified fact**. `EvidenceStatus` is declared by whoever supplies the observation. A constructor never infers it, and it is not derived from the information status.
- `VERIFIED` requires a `verification_reference`, and only `VERIFIED` observations may carry one. The reference records attribution only. It does not show that a verification took place.
- Generated content never silently becomes authoritative source information. A `ReportSection` is not an observation, and no domain entity converts one into the other.
- Unresolved information stays represented as unresolved.

### Immutable Values

All domain entities are frozen dataclasses. Because `frozen=True` is shallow, every collection and structured value is also converted on construction:

- Sequences become tuples, and mappings become `FrozenMap`, an immutable, hashable mapping with `str` keys. Inputs are copied, so later changes to a caller's list or dictionary never reach an entity.
- A structured value is `None`, `bool`, `int`, a finite `float`, `str`, a tuple of structured values, or a `FrozenMap`. Anything else, including `bytes`, sets, arbitrary objects, non-finite numbers, non-`str` keys, and self-referencing containers, is rejected.
- Booleans, numbers, strings, `None`, and empty collections keep their stored types. Equality follows Python semantics, so `True == 1`; it must not be read as semantic agreement.
- A top-level `FactObservation.value` may not be `None`, because missing information is expressed through `InformationStatus`. `None` is allowed inside structures.

### Structural Validation

Wrong types raise `TypeError`. Well-typed but structurally invalid values raise `ValueError`. Nothing is silently coerced, including enumeration values passed as strings.

- **Identifiers** (ids, keys, report and section types, languages) are non-empty printable strings without surrounding whitespace. They are assigned by the caller. No constructor generates identifiers or timestamps.
- **`InputArtifact`:** text keeps its exact text and is not blank; forms keep a structured mapping; audio and document artifacts require a `content_reference` and embed no content; text and form artifacts carry no `content_reference`. References must not embed credentials (a structural heuristic, not a secret scanner). `derived_from` has no duplicates and never names the artifact itself. Nothing is read, resolved, transcribed, or extracted.
- **`CaseContext`:** unique artifact identifiers, fact identifiers, and fact keys; every observation source and every derivation source resolves within the snapshot; derivation chains are acyclic; `revision` is a non-negative integer. A changed context is a new snapshot constructed by the caller. Revisions are not managed automatically.
- **`ClarificationRequest`:** at least one unique target fact; a non-blank question; `RESOLVED` requires a response artifact; `OPEN` carries no `resolution_note`; `UNRESOLVED` stays distinct from `CANCELLED`.
- **`ConversationState`:** unique request identifiers; every request belongs to the same case; `COMPLETED`, `FAILED`, and `CANCELLED` states hold no open request. A request's status is never inferred from the stage, and no stage transition is enforced.
- **`ReportSection`:** carries no agent, model, or provider attribution. Source fact references are unique. Narrative may be empty for an unwritten section.
- **`ReportDocument`:** section order is preserved; section identifiers are unique. `COMPLETE` requires a non-empty `required_section_types` and, for every required type, at least one section of that type with non-empty narrative in all sections of that type. `PARTIAL` permits missing or empty required sections. No section type is required for every report. Completeness is structural and says nothing about factual, linguistic, or legal correctness.

An entity does not resolve references to information it does not own. For example, `ReportSection.source_fact_ids` and `ClarificationRequest.target_fact_ids` are checked against a `CaseContext` only by a future composition boundary.

### Not Implemented

The domain contracts hold data and structural invariants only. There is no case repository or persistence, context consolidation or update service, automatic revision management, conflict detection, clarification question generation, conversation history storage, stage transition enforcement, report assembly, serialization, rendering, export, or quality evaluation. See [overview.md](overview.md#current-implementation-status).

### Running the Domain Tests

The contract tests are in `tests/domain/` and use Pytest from `requirements-dev.txt`. From the repository root:

```bash
python -m pytest tests/domain
```

## Model Abstraction Contracts

Status: **Planned: Phase 02**.

Together they form the common inference boundary between agents and models.

| Responsibility | Description |
|---|---|
| Inference request | A provider-independent description of what to generate: input, requested inference parameters, and the model reference. |
| Inference response | A provider-independent result: generated output, effective parameters, token usage and latency where available, and outcome. |
| Model identification | A model identifier and revision reference that is sufficient to name the exact model used. |
| Capabilities and limitations | What a model supports and does not support, declared by its adapter. |
| Requested versus effective parameters | Both are visible, so that any difference between what was asked and what was applied is observable. |
| Unsupported handling | An unsupported capability or parameter yields an explicit outcome. It is never silently discarded. |
| Usage and latency | Observable measurements. When unavailable, they are marked unavailable rather than estimated. |
| Execution failure | A structured failure with its origin, not a raw provider exception. |
| Model assignment | The mapping from agents to models; supports one model for all agents or different models per agent. |

Agents depend on these contracts only. They never import a provider SDK.

## Agent Contract

Status: **Planned: Phase 02**.

A single execution contract is shared by the Introduction, Development, and Conclusion agents.

- **Input:** explicitly defined context from the case context, the assigned model reference, the assigned skills, and run-level configuration relevant to the agent.
- **Output:** a structured section result, or a structured failure.
- **Guarantees:** the agent uses only the context and skills it was given; it records which skills and model it used.

The contract carries no agent-specific subclasses. Differences between agents come from responsibilities, context, instructions, and skills.

## Skill Contract

Status: **Planned: Phase 02**.

- **Identity:** each skill has an identifier and a version.
- **Declaration:** each skill states its responsibilities and the inputs it expects, in a `SKILL.md` file.
- **Configuration:** assignment of skills to agents is configured independently of agent code.
- **Traceability:** the identifier and version of every skill used in a run appear in the execution record.
- **Restrictions:** a skill carries instructions only. It cannot execute arbitrary code, access credentials, select providers, or modify experimental conditions.

## Orchestration Contract

Status: **Planned: Phase 02**.

A strategy-neutral contract that a deterministic orchestrator and an LLM-based orchestrator can both satisfy. It covers explicit agent selection and execution order, model and skill assignments, context distribution, clarification handling, section result collection, failure propagation, and trace collection. See [orchestration.md](orchestration.md).

## Conversation and Input Contracts

Status: **Implemented** as data representations (`InputArtifact`, `ClarificationRequest`, `ConversationState`; see [Domain Contracts](#domain-contracts)). **Planned: later phases** for conversation history, state transitions, and clarification behavior.

- Separate representation of conversation state, consolidated case context, original input artifacts, and clarification requests. Conversation history has no representation yet.
- Input artifacts for text, audio, structured forms, and documents, each with a source reference and, when known, a language.
- Bounded clarification: a clarification process has an explicit end, and information still missing at that point stays explicitly unresolved. The domain represents this end state; the bounding workflow is planned for later phases.

See [data-flow.md](data-flow.md).

## Configuration and Experiment Contracts

Status: **Planned: Phase 02**.

- Operational configuration: available models, agent-model assignments, inference parameters, skill assignments, orchestration strategies, and language.
- Experiment definition: an explicit, complete description of the conditions of a run. See [experimental-architecture.md](experimental-architecture.md).
- Research profiles are descriptive and are not an input to either contract. See [configuration.md](configuration.md).

## Execution Trace and Error Contracts

Status: **Planned: Phase 02**.

An execution record describes one run. Its content is listed in [experimental-architecture.md](experimental-architecture.md#traceability). Its rules are:

- Unavailable measurements are explicitly represented as unavailable.
- Records contain no credentials, API keys, authentication tokens, or other operational secrets.
- Errors share one structured form that identifies where a failure originated: input, model, agent, skill, orchestration, assembly, or export.

## Report Structure and Export Contracts

Status: **Implemented** for the structured representation (`ReportSection`, `ReportDocument`; see [Domain Contracts](#domain-contracts)); **Planned: later phases** for assembly and serialization.

- A `ReportDocument` is assembled from `ReportSection` results only.
- The structured representation does not depend on JSON, PDF, or DOCX. Each format is a separate serialization of it.
- No document templates or rendering dependencies are defined at this stage.

## Interface Responsibility Summary

| Interface | Provided by | Used by |
|---|---|---|
| Inference boundary | Model gateway and adapters | Agents |
| Agent execution | Agents | Orchestrator |
| Orchestration | Orchestration strategies | Experimental execution |
| Skill resolution | Skills registry | Orchestrator, agents |
| Case context | Conversation state and case context | Orchestrator |
| Input artifact production | Multimodal input layer | Conversation state and case context |
| Report assembly | Report assembly | Orchestrator |
| Export | Report export | Orchestrator, experimental execution |
| Trace emission | Execution trace | All generation components, one way |
| Artifact access | Execution trace and report artifacts | Independent evaluation |
