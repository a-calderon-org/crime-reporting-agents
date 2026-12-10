# Computational Budgets

This document describes budget configuration. The contracts are **implemented** in `src/contracts/configuration/` as immutable data with structural validation. Nothing counts tokens, monitors resources, estimates cost, or enforces a limit. No definitive budget value has been approved; **every number in this document is illustrative**.

## Comparison Modes

A `BudgetConfiguration` has an identifier, a version, a `BudgetComparisonMode`, matched dimensions, `ResourceLimits`, and an accounting scope.

| Mode | Meaning |
|---|---|
| `EQUIVALENT` | Conditions are compared under explicitly matched resource limits. |
| `NATURAL` | Each condition runs under its own configured limits. It is not unlimited execution. |

## Resource Dimensions

| `ResourceDimension` | Unit | Scope of the limit |
|---|---|---|
| `TOTAL_INFERENCE_CALLS` | Inference calls | One report-generation run |
| `TOTAL_INPUT_TOKENS` | Input tokens | One report-generation run |
| `TOTAL_OUTPUT_TOKENS` | Output tokens | One report-generation run |

A limit that is not stated is `None`: it is unspecified at the aggregate level, not zero and not unlimited. Stated limits are positive integers; booleans and non-integers are rejected.

## Equivalent Budgets

An equivalent budget declares at least one matched dimension and a limit for each. Only the matched dimensions must agree across compared conditions.

| Condition (illustrative) | Matched: output tokens | Unmatched: input tokens | Compared with A |
|---|---|---|---|
| A | 3000 | 6000 | — |
| B | 3000 | 6000 | Comparable |
| C | 3000 | 18000 | Comparable with `COMPUTATIONAL_BUDGET` declared as varied |
| D | 3000 | not stated | Comparable with `COMPUTATIONAL_BUDGET` declared as varied |
| E | 2500 | 6000 | Rejected: matched limit differs, whatever is declared |

A difference in an unmatched limit is a difference between conditions, so the comparison names it. An unstated limit and a finite one are different configured conditions. Identifiers and version labels alone are not a budget difference, and observed consumption plays no part.

`validate_equivalent_budgets` requires the same matched dimensions, the same matched limits, and the same accounting scope. A draft that has not stated its dimensions or limits is incomplete rather than mismatched.

## Natural Configurations

A natural budget has no matched dimension. The other limits of a condition still apply:

| Limit | Contract |
|---|---|
| Output tokens of one inference | `InferenceParameters.max_output_tokens` |
| Agent executions and coordination inferences | `OrchestrationPolicy` |
| Clarification questions | `ClarificationLimits` |

A structurally complete condition states `max_output_tokens` for every model consumer. When compared natural budgets state different aggregate limits, `COMPUTATIONAL_BUDGET` is a varied factor and must be declared.

## Accounting Scope

The scope is explicit in `includes_coordination_inferences` and `includes_failed_inferences`.

- An equivalent budget must include both. Otherwise an LLM-based orchestrator or a retry-prone configuration would receive resources the comparison does not see.
- A natural budget states what its aggregate limits count.

These quantities are distinct and must not be substituted for one another:

| Quantity | Note |
|---|---|
| Agent executions | One execution may involve several inference calls. |
| Report-generation inference calls | Calls that produce report content. |
| Coordination inference calls | Calls made by an LLM-based orchestrator. |
| Failed inference calls | Consume resources and count in an equivalent budget. |
| Input tokens, output tokens | Separate dimensions. |
| Clarification questions | Bounded by `ClarificationLimits`; not an inference budget. |
| Observed execution duration | A measurement, not a configurable budget. |

## Limits Are Not Consumption

- A configured limit is a requested ceiling. It says nothing about what a run used.
- Equal ceilings do not establish equal consumption.
- A measurement a provider does not report is unavailable, never zero and never silently estimated. A run with unavailable usage cannot be shown to have respected a token budget.
- Equal token counts do not establish equal computation. Models differ in size, architecture, tokenizer, and implementation, so the same number of tokens can mean different FLOPs, duration, monetary cost, and hardware use.

Observed consumption belongs to execution records, which are defined by a later work item.

## Declaring a Budget in YAML

`config/budgets/equivalent.yaml` and `config/budgets/natural.yaml` are **draft** declarations whose keys under `budget` are the fields of `BudgetConfiguration`. The equivalent draft has no matched dimension or limit yet. Nothing loads either file.

Illustrative excerpt of a completed equivalent budget (not an approved value):

```yaml
budget:
  mode: equivalent
  matched_dimensions: [total_output_tokens]
  limits:
    total_inference_calls: null
    total_input_tokens: null
    total_output_tokens: 1200      # illustrative
  includes_coordination_inferences: true
  includes_failed_inferences: true
```

## Budgets and Parameter Optimization

Optimizing the parameters of each model is a separate experimental study with its own search budget (`max_trials_per_model`). A search budget is not a generation budget: the limits above apply to report-generation runs, not to the search that selected the parameters. See [experimental-architecture.md](experimental-architecture.md#parameter-override-policy).

## Related Documents

- [architecture-variants.md](architecture-variants.md) — what is being compared.
- [experimental-architecture.md](experimental-architecture.md) — experiment definitions and comparisons.
