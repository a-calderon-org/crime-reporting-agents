# Information Flows and Conversational Boundaries

This document describes how information moves through the system, and where the conversational boundaries lie. All flows described here are **Planned**: no flow is operational today. The data they carry is represented by the implemented domain, input, and conversation contracts. See [overview.md](overview.md#status-terminology) for status terminology and [contracts.md](contracts.md) for the concepts involved.

## Conversational Concepts

Five concepts are kept separate.

| Concept | Meaning |
|---|---|
| Conversation history | The ordered record of what was exchanged in the interaction. |
| Conversation state | Where the interaction stands: its stage, what has been collected, and the clarification requests. |
| Consolidated case context | The current, structured view of the case: its facts with provenance and information status. |
| Original input artifacts | The inputs exactly as supplied, kept unchanged. |
| Pending clarification requests | Open questions about missing, contradictory, or ambiguous information. |

Consolidated case context is derived from the input artifacts. Nothing derived replaces the original artifact.

A [`ConversationSnapshot`](contracts.md#conversation-snapshot) relates these concepts, with the language policy and the clarification budget, without merging them. A conversation evolves as a series of immutable snapshots in which earlier messages, artifacts, observations, and requests are preserved.

## Supported Inputs

| Input kind | Notes |
|---|---|
| Text | Free-text statements. |
| Audio | Spoken statements; a derived text form does not replace the original audio artifact. |
| Structured forms | Field-based input. |
| Documents | Supporting documents. |

Accepted input languages, the conversation language, and the report language are configured separately through a [`LanguagePolicy`](contracts.md#language-policy). The language of user-supplied information is never altered in the original artifact.

Transcripts, extracted text, translations, and normalized forms are derived artifacts that name their sources. [Input processing](contracts.md#input-contracts) may also propose candidate observations. They are not accepted case information and cannot be marked as verified.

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

Clarification does not continue indefinitely. The question budget is explicit, each communicated request consumes one unit, and the end of the process is [declared with a reason](contracts.md#bounded-clarification-and-termination), such as the information being supplied, the user being unable to supply it, or the limit being reached. Information still missing at that point is not guessed. It remains in the case context as **unknown**, **pending**, **contradictory**, or **not applicable**, and generation proceeds with it represented as such.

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
- **Conversation to orchestration.** The orchestration request takes the case context, the conversation state, and the report language from the snapshot. Conversation history and clarification accounting are not passed to agents. See [handoff to generation](contracts.md#handoff-to-generation).
- **Case context to agents.** Agents receive only the context the orchestrator assigns to them. See [orchestration.md](orchestration.md) for context distribution.
- **Agents to assembly.** Assembly consumes structured section results only.
- **Assembly to export.** Serialization works from the structured document and does not alter its content.
- **Generation to evaluation.** Evaluation reads generated reports and execution records after generation. Nothing flows from evaluation back to generation. See [experimental-architecture.md](experimental-architecture.md#independent-evaluation-boundary).

## Distinction from Experimental Flow

This document covers the flow for producing one report. The flow that runs many configured runs and relates results to conditions is described in [experimental-architecture.md](experimental-architecture.md).
