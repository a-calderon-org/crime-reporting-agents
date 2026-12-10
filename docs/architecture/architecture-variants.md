# Architecture Variants

This document describes how an architecture variant is configured. The contracts are **implemented** in `src/contracts/configuration/` as immutable data with structural validation. Nothing executes a variant: no agent, orchestrator, loader, or runner exists. See [overview.md](overview.md#status-terminology) for status terminology.

An `ArchitectureConfiguration` has an identifier, a version, a variant, the required report structure, and the conditions of every model consumer. A consumer is anything that uses a model: the monolithic generator, a report-generation agent, or an LLM-based orchestrator.

## Variants

| `ArchitectureVariant` | Report-generation models | Declares | Must not declare |
|---|---|---|---|
| `MONOLITHIC` | One model produces the complete report in one intended generation. | `MonolithicGeneration` (generator, model assignment, instructions), one context rule | Agents, orchestrator, execution policy, enabled skills |
| `SINGLE_MODEL_MULTI_AGENT` | Every agent uses the same provider, model, and known revision. | At least two agents, orchestrator, execution policy, context rules | A monolithic generation |
| `MULTI_MODEL_MULTI_AGENT` | At least two agents have demonstrably different model identities. | The same as above | A monolithic generation |

The monolithic baseline is not three agents sharing a model: it has no agent decomposition and no orchestration.

The classification concerns report-generation models only.

- A coordination model does not change it. A single-model arrangement stays single-model when its orchestrator uses another model. The coordination model stays separately assigned and traceable.
- Aliases, parameters, skill versions, and consumer identifiers do not change it. One model at two temperatures is still one model.

## Model Identity

The experimental identity of a model is its `ModelReference`: provider, model identifier, and revision. The rules apply to every configured agent, however many there are.

| Introduction | Development | Conclusion | Classification (illustrative models) |
|---|---|---|---|
| Gemma v1 | Gemma v1 | Gemma v1 | Single-model |
| Gemma v1 | Gemma v2 | Gemma v1 | Multi-model |
| Gemma v2 | Gemma v2 | Gemma v2 | Single-model |
| Gemma v1 | Mistral v1 | Llama v1 | Multi-model |

An **unknown revision** shows neither that two uses of one model are the same nor that they differ. Different providers or model identifiers are different identities whatever the revisions.

| Situation | Result |
|---|---|
| Single-model with any unknown revision and no definite difference | Incomplete |
| Multi-model, every agent assigned, no definite difference, and some unknown revision | Incomplete |
| Multi-model with a definite difference | Established, even if some revision is unknown |

`unresolved()` names each revision that prevents the classification, so such a condition can be a draft but not ready. A definite contradiction is rejected in a draft too. No revision is invented or looked up. A reference without a revision is not a reproducible identity, even where the classification is established or the monolithic baseline needs none. The records of `config/models.yaml` carry no revision.

Factor detection compares references as written. Two unspecified revisions are the same request, which does not show that the same weights ran.

## Model Assignments

Models are declared in a `ModelCatalog` of `ModelCatalogEntry` records (alias, `ModelReference`, enabled), which correspond to the records of `config/models.yaml`. Assignments reuse `ModelAssignment`:

| Consumer | Where it is declared |
|---|---|
| Monolithic generator | `MonolithicGeneration.model_assignment` |
| Report-generation agent | `AgentAssignment.model_assignment` |
| LLM-based orchestrator | `OrchestrationDescriptor.model_assignment` |

Every assignment states its requested `InferenceParameters`. An `ExperimentDefinition` checks that each assigned reference is exactly a declared, enabled catalog model. An unknown revision does not match a specified one. Nothing selects a model, and a declared model need not be used.

## Skills

`skill_mode` makes skills a factor of its own.

| `SkillMode` | Rule |
|---|---|
| `DISABLED` | Every agent assignment has an empty skill list. |
| `ENABLED` | Agents carry exact `SkillReference` versions, in order. With no skill assigned anywhere the configuration is incomplete. |

Base instructions stay on the `AgentAssignment`; skill instructions stay in each `SkillDefinition`. One skill identifier and version may not stand for two different definitions. The monolithic baseline runs no agent skills.

## Orchestration

The orchestration contracts are reused: `OrchestrationDescriptor` for identity and strategy, `OrchestrationPolicy` for limits, dependencies, ordering, clarification, and failure propagation.

| Strategy | Coordination model | `max_coordination_inferences` |
|---|---|---|
| `DETERMINISTIC` | None | 0 |
| `LLM_BASED` | Explicit assignment and parameters | Positive |

See [orchestration.md](orchestration.md). No scheduling or strategy is implemented.

## Context Distribution

A `ContextConfiguration` holds one `ContextRule` per report-generation consumer. A rule is reusable across cases because it names semantic fact keys (`CaseFact.key`), not the fact identifiers of a case. Two aspects are configured independently:

| Aspect | Field | Values |
|---|---|---|
| Case facts | `fact_access`, `fact_keys`, `fact_projection` | `ALL_FACTS`, or `SELECTED_KEYS` with the listed keys; `FIXED` or `SUBSET` |
| Earlier generated sections | `previous_section_sources` | Agents whose sections may be supplied; empty means none |

The three usual arrangements are combinations of these:

| Arrangement | Rule |
|---|---|
| Full | `ALL_FACTS`, no sources |
| Selective | `SELECTED_KEYS` with explicit keys |
| Sequential | Either kind of fact access, plus sources |

Earlier generated narrative can reveal information beyond the facts a consumer was assigned. An experiment on selective context has to account for this when it also grants access to earlier sections.

A declaration is not a resolved policy. The case-specific form remains `ContextDistributionPolicy`. `validate_context_policy` checks that a policy supplied for a case authorizes exactly what was declared; nothing builds one.

## Compatible and Incompatible Combinations

| Combination | Result |
|---|---|
| Monolithic with agents, orchestration, enabled skills, or previous sections | Rejected |
| Single-model with definitely different identities | Rejected |
| Multi-model with demonstrably one identity | Rejected once every agent is assigned |
| Unknown revision that prevents the classification | Allowed in a draft, listed by `unresolved()` |
| Deterministic orchestration with a coordination model or allowance | Rejected |
| LLM-based orchestration without a model or with no allowance | Rejected |
| Disabled skills with assigned skills | Rejected |
| Context rule, dependency, or ordering naming an undeclared agent | Rejected |
| Required section types that the assigned agents or execution limit cannot produce | Rejected |
| A model decision that is still open | Allowed in a draft, listed by `unresolved()` |

## Declaring a Variant in YAML

`config/architectures/` holds one **draft** declaration per variant: `monolithic.yaml`, `single_model_multi_agent.yaml`, and `multi_model_multi_agent.yaml`. Keys under `architecture` are the fields of `ArchitectureConfiguration`; `unresolved` lists the open decisions. No model, skill, orchestrator, or context choice has been made.

These files show how a variant will be selected. Nothing parses them, resolves their references, or merges them, and they are not executable.

Illustrative excerpt of a completed context block (not an approved choice):

```yaml
context:
  rules:
    - consumer_id: conclusion
      fact_access: selected_keys
      fact_keys: [synthetic_outcome]        # illustrative key
      fact_projection: fixed
      previous_section_sources: [introduction, development]
```

## Isolating Architecture Factors

A `ComparisonDeclaration` names the conditions compared and the `ExperimentalFactor` values that vary. Once all of them are ready, the declared factors must be exactly those that differ, so a comparison cannot claim control that it does not have.

| To study | Vary | Hold fixed |
|---|---|---|
| Model choice | `MODEL_ASSIGNMENT` | Decomposition, each role's parameters, skills, orchestration, context |
| Single-model against multi-model | `MODEL_ASSIGNMENT` | The same |
| Skills | `SKILLS` | Everything else |
| Orchestration strategy | `ORCHESTRATION` | Everything else, including generation models |
| Context distribution | `CONTEXT_DISTRIBUTION` | Everything else |

Roles may request different parameters, for example a longer output limit for the development section. A controlled model substitution keeps the parameters of each role. See [experimental-architecture.md](experimental-architecture.md#parameter-override-policy).

Some contrasts change several factors by nature. A monolithic baseline against a multi-agent arrangement differs in `AGENT_DECOMPOSITION`, `INSTRUCTIONS`, and `ORCHESTRATION`, and possibly more; all must be declared. Planned multi-factor designs are equally valid.

Model-parameter optimization is a separate study from architecture comparison. See [experimental-architecture.md](experimental-architecture.md#parameter-override-policy) and [computational-budgets.md](computational-budgets.md).
