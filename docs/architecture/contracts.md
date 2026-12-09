# Conceptual Contracts

This document describes the contracts through which components interact and the responsibilities each contract carries. It is conceptual. No Python classes exist, and the names and fields below are not final. Contracts are defined and tested in Phase 02; see [overview.md](overview.md#status-terminology) for status terminology.

Identifiers written in code font (for example `CaseFact`) are **provisional contract names**. They fix vocabulary for the documentation and may change when the contracts are implemented.

## Contract Principles

- A contract states what a component promises to provide or accept, not how it does so.
- Contracts depend on no concrete component. They sit at the bottom of the [dependency graph](components.md#dependency-direction).
- Contracts are expressed in Python for single-process, programmatic use.
- Each contract is introduced together with its contract tests.

## Domain Contracts

Status: **Planned: Phase 02**.

| Provisional name | Represents |
|---|---|
| `CaseContext` | The consolidated information about one case that agents draw on. |
| `InputArtifact` | One original input (text, audio, form, or document) with its source reference and language. |
| `CaseFact` | One piece of case information together with its source provenance and information status. |
| `ClarificationRequest` | A question raised because information is missing, contradictory, or ambiguous, and its resolution state. |
| `ConversationState` | Where an interaction stands: what has been collected, what is pending, and whether clarification has ended. |
| `ReportSection` | The structured result of one agent: section kind, content, and the references needed for traceability. |
| `ReportDocument` | A complete report assembled from sections, independent of any output format. |

### Information Status

A `CaseFact` is always in exactly one of the following states. The distinction is part of the data, not a convention in prose.

| State | Meaning |
|---|---|
| Supplied | Stated by a user or input source. |
| Unknown | Not provided. |
| Contradictory | Two or more sources conflict. |
| Pending clarification | A clarification request is open for it. |
| Not applicable | Does not apply to this case. |

Generated narrative is not a case-fact state. It belongs to a `ReportSection`, which keeps it separate from source information.

### Provenance Rules

- Every fact identifies the input artifact, or other source, it came from.
- A **reported statement** (what someone said) is distinct from an **independently verified fact**. The contracts do not convert one into the other.
- Generated content never silently becomes authoritative source information. Any later promotion of generated content to source information is an explicit, attributed act.
- Unresolved information stays represented as unresolved.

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

Status: **Planned: Phase 02**.

- Separate representation of conversation history, conversation state, consolidated case context, original input artifacts, and pending clarification requests.
- Input artifacts for text, audio, structured forms, and documents, each with a language and a source reference.
- Bounded clarification: a clarification process has an explicit end, and information still missing at that point stays explicitly unresolved.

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

Status: **Planned: Phase 02** for the structured representation (`ReportSection`, `ReportDocument`); **Planned: later phases** for assembly and serialization.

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
