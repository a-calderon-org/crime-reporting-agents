# Central Orchestration

This document describes the central orchestrator and the interchangeable boundary through which orchestration strategies operate. The orchestration contracts are **Implemented** (Phase 02, work item CRA-31) in `src/contracts/orchestration/` and described in [contracts.md](contracts.md#orchestration-contracts). The orchestrator and its strategies are **Planned**: no strategy is implemented or has been executed, and no experimental result has been produced. See [overview.md](overview.md#status-terminology) for status terminology.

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
| Trace collection | Record every decision and step, and emit events one way through a trace sink. |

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

A model used by an LLM-based orchestrator is reached through the same `ModelProvider` boundary as an agent's model, and is recorded in the execution record in the same way.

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
    participant G as Model provider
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

## Fixed Plans and Execution Failures

- A fixed plan must cover every required section type before execution begins. Agents producing only optional sections need not appear in it.
- Without a fixed plan, coordination proceeds through incremental decisions.
- A fixed plan is executed as a prefix, in order. A blocked step stops execution and is never skipped, even under `CONTINUE_INDEPENDENT`. An interrupted valid plan yields `PARTIAL` or `FAILED`.
- `EXECUTED` dependencies establish that the predecessor ran, not that it succeeded or produced a usable section. `SUCCEEDED` dependencies require `SUCCESS`. `FAIL_FAST` takes precedence over both.
- Execution failures are recorded in the result. Invalid experimental configurations, such as a plan that cannot produce a required section, are rejected before execution.

## Coordination and Experimental Authority

Experimental configuration fixes the available agents, agent and coordination model assignments, inference parameters, skill assignments, base instructions, context distribution constraints, execution budgets, failure policies, and required section types. These arrive as an explicit `OrchestrationRequest`.

Within that request an orchestrator may only:

- Select authorized agents.
- Order them within the declared dependencies and ordering constraints.
- Distribute authorized context.

It does not introduce agents, replace models, change inference parameters, add, remove, substitute, or reorder skills, modify base instructions, widen its context, override budgets, modify configuration, or read evaluation results or research profiles. `validate_orchestration_result` checks declared compliance with these boundaries after the fact; enforcing them while running belongs to the future orchestrator.

## Contract Mapping

| Responsibility | Contract |
|---|---|
| Strategy identity | `OrchestrationDescriptor`, `OrchestrationStrategy` |
| Agent selection and order | `OrchestrationPlan`, `OrchestrationStep`, `OrchestrationDecision`, `AgentDependency`, `OrderingConstraint` |
| Model and skill assignments | `AgentAssignment` |
| Context distribution | `ContextDistributionPolicy`, `AgentContextConstraint` |
| Clarification handling | `ClarificationPolicy` with the domain `ConversationState` and `ClarificationRequest` |
| Section result collection | `AgentExecutionRecord`, `OrchestrationResult` |
| Failure propagation | `FailurePropagationPolicy`, `OrchestrationFailure` |
| Trace collection | `OrchestrationEvent`, `OrchestrationTraceSink` |
| Common interface | `Orchestrator`, `validate_orchestration_result` |

The execution sequence above remains the target behavior. Report assembly is outside the orchestration contracts: `OrchestrationResult` carries section results, not a `ReportDocument`.
