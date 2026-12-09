# Central Orchestration

This document describes the central orchestrator and the interchangeable boundary through which orchestration strategies operate. The orchestrator and its strategies are **Planned**: only the contract is scheduled for Phase 02, and no strategy is implemented. See [overview.md](overview.md#status-terminology) for status terminology.

## Role

The central orchestrator coordinates the generation of one report. It is the only component that decides which agent runs, with which context, model, and skills, and in what order. Agents do not select or invoke one another.

## Responsibilities

| Responsibility | Description |
|---|---|
| Agent selection and order | Decide which agents run and in what sequence, explicitly. |
| Model and skill assignments | Apply the configured model reference and skill assignments to each agent. |
| Context distribution | Give each agent explicitly defined context drawn from the case context. |
| Clarification handling | Surface open clarification requests and honor the bounded-clarification rule. See [data-flow.md](data-flow.md#bounded-clarification). |
| Section result collection | Collect the structured section result from each agent. |
| Failure propagation | Propagate failures in a defined, structured way rather than hiding them. |
| Trace collection | Emit execution records for every decision and step. |

The orchestrator does not call providers, process input media, render documents, or read evaluation results.

## Interchangeable Strategies

Orchestration is a boundary with more than one possible implementation. Both strategies below operate through the same orchestration contract.

| Strategy | Role | Status |
|---|---|---|
| Deterministic orchestration | A controlled reference implementation with a fixed, explicit sequence. | Planned: later phases |
| LLM-based orchestration | An experimental strategy in which a model participates in deciding the coordination. | Planned: later phases |

The architecture:

- Does not require an LLM-based orchestrator.
- Does not make deterministic orchestration permanently mandatory.
- Treats the strategy as an experimental variable selected by configuration. See [experimental-architecture.md](experimental-architecture.md).
- Applies the same traceability to both strategies, including the decisions an LLM-based orchestrator makes.

A model used by an LLM-based orchestrator is reached through the same model gateway contract as an agent's model, and is recorded in the execution record in the same way.

## Orchestration Boundary

```mermaid
flowchart TD
    CFG["Run configuration<br/>(strategy, assignments)"]
    CTX["Case context"]
    CONTRACT["Orchestration contract"]
    DET["Deterministic strategy"]
    LLM["LLM-based strategy"]
    AG["Agents"]
    SEC["Structured section results"]
    TR["Execution trace"]

    CFG --> CONTRACT
    CTX --> CONTRACT
    DET -. "implements" .-> CONTRACT
    LLM -. "implements" .-> CONTRACT
    CONTRACT --> AG
    AG --> SEC
    CONTRACT -. "emits records" .-> TR
    AG -. "emits records" .-> TR
```

The contract receives its configuration and the case context as explicit inputs. Strategy-specific logic lives behind the contract; nothing outside it depends on which strategy is in use.

## Execution Sequence

A report generation run proceeds as follows. The sequence describes the target behavior of any strategy; a strategy may differ in how it decides the order, not in the information exchanged.

```mermaid
sequenceDiagram
    participant X as Experiment or caller
    participant O as Orchestrator
    participant C as Case context
    participant A as Agent
    participant G as Model gateway
    participant R as Report assembly
    participant T as Trace

    X->>O: configuration and case reference
    O->>C: request consolidated context
    C-->>O: case context and open clarifications
    loop for each selected agent
        O->>A: assigned context, model reference, skills
        A->>G: inference request
        G-->>A: inference response or structured failure
        A-->>O: section result or structured failure
        O-->>T: execution record
    end
    O->>R: section results
    R-->>O: structured report document
    O-->>T: execution record
```

## Failure Handling

- A failure from an agent, model, or skill is returned as a structured failure carrying its origin.
- The orchestrator records the failure and applies the configured behavior for that situation. It does not substitute invented content for a missing section.
- A partially completed run is recorded as partial, with the sections that completed and the failure that stopped the rest.

## Boundaries

- Operates on the case context supplied to it. It does not modify original input artifacts.
- Strategy and assignments come from configuration. See [configuration.md](configuration.md).
- Evaluation results are never an input. See [experimental-architecture.md](experimental-architecture.md#independent-evaluation-boundary).
- The state machine, scheduling engine, and execution strategies are not designed here. This document fixes responsibilities and boundaries only.
