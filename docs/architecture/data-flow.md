# Information Flows and Conversational Boundaries

This document describes how information moves through the system, and where the conversational boundaries lie. All flows described here are **Planned**: no flow is operational today. The data they carry is represented by the implemented domain contracts. See [overview.md](overview.md#status-terminology) for status terminology and [contracts.md](contracts.md) for the concepts involved.

## Conversational Concepts

Five concepts are kept separate.

| Concept | Meaning |
|---|---|
| Conversation history | The ordered record of what was exchanged in the interaction. |
| Conversation state | Where the interaction stands: what has been collected, what is pending, whether clarification has ended. |
| Consolidated case context | The current, structured view of the case: its facts with provenance and information status. |
| Original input artifacts | The inputs exactly as supplied, kept unchanged. |
| Pending clarification requests | Open questions about missing, contradictory, or ambiguous information. |

Consolidated case context is derived from the input artifacts. Nothing derived replaces the original artifact.

## Supported Inputs

| Input kind | Notes |
|---|---|
| Text | Free-text statements. |
| Audio | Spoken statements; a derived text form does not replace the original audio artifact. |
| Structured forms | Field-based input. |
| Documents | Supporting documents. |

Input and report languages are configurable. The language of user-supplied information is never altered in the original artifact.

Audio transcription, document extraction, and multilingual processing are not implemented.

## End-to-End Flow

```mermaid
flowchart TD
    A["1. Input collection<br/>(text, audio, forms, documents)"]
    B["2. Case information consolidation"]
    C{"3. Missing or contradictory<br/>information?"}
    D["4. Clarification request"]
    E{"Information<br/>supplied?"}
    F["Mark information as<br/>explicitly unresolved"]
    G["5. Report section generation<br/>(Introduction, Development, Conclusion)"]
    H["6. Report assembly"]
    I["7. Report export<br/>(JSON, PDF, DOCX)"]

    A --> B
    B --> C
    C -->|"no"| G
    C -->|"yes, and clarification is appropriate"| D
    C -->|"yes, but clarification is not appropriate"| F
    D --> E
    E -->|"yes"| B
    E -->|"no, or limit reached"| F
    F --> G
    G --> H
    H --> I
```

### Steps

1. **Input collection.** The input layer turns each input into an input artifact that keeps its source reference and language.
2. **Case information consolidation.** Facts from the artifacts are consolidated into the case context. Each fact keeps its provenance and an information status.
3. **Identification of missing or contradictory information.** The conversation component finds gaps and conflicts. Contradictory facts are kept side by side with their sources; neither is discarded.
4. **Clarification, when appropriate.** A clarification request is raised. A supplied answer is added as a new input artifact and consolidation repeats.
5. **Report section generation.** The orchestrator gives each agent explicitly defined context, and each agent returns a structured section result. The shapes of both are the [agent contracts](contracts.md#agent-and-skill-contracts).
6. **Report assembly.** Section results are combined into a structured report document.
7. **Report export.** The structured document is serialized as JSON, PDF, or DOCX.

### Bounded Clarification

Clarification does not continue indefinitely. A clarification process ends when the information is supplied, when the user states it cannot be supplied, or when a configured limit is reached. Information still missing at that point is not guessed. It remains in the case context as **unknown**, **pending**, **contradictory**, or **not applicable**, and generation proceeds with it represented as such.

## Information Provenance Through the Flow

```mermaid
flowchart LR
    SRC["Input artifact<br/>(original source)"] --> FACT["Case fact<br/>(reported statement,<br/>status, provenance)"]
    FACT --> CTX["Case context"]
    CTX --> AGENT["Agent"]
    AGENT --> SEC["Report section<br/>(generated narrative)"]
    SEC --> DOC["Report document"]
```

The flow runs in one direction. Generated narrative appears at the section stage and does not flow back into the case context as source information.

## Boundaries

- **Input to generation.** Input processing is independent of the generation agents. Agents receive case context, never raw media.
- **Case context to agents.** Agents receive only the context the orchestrator assigns to them. See [orchestration.md](orchestration.md) for context distribution.
- **Agents to assembly.** Assembly consumes structured section results only.
- **Assembly to export.** Serialization works from the structured document and does not alter its content.
- **Generation to evaluation.** Evaluation reads generated reports and execution records after generation. Nothing flows from evaluation back to generation. See [experimental-architecture.md](experimental-architecture.md#independent-evaluation-boundary).

## Distinction from Experimental Flow

This document covers the flow for producing one report. The flow that runs many configured runs and relates results to conditions is described in [experimental-architecture.md](experimental-architecture.md).
