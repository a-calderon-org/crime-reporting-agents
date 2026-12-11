"""Run-level resource evidence and its coverage.

Per-inference tokens and durations stay in ``InferenceUsage``. Nothing here
times, counts tokens, aggregates or estimates cost. An unavailable value is
``None``, never zero.
"""

from dataclasses import dataclass

from ..errors import reject_sensitive_content
from ..models import DurationMeasurement, MeasurementScope, MeasurementSource
from ._validation import (
    freeze_instances,
    optional_count,
    optional_instance,
    require_instance,
    require_unique,
)
from .enums import ConsumerRole, MeasurementCoverage, TokenDimension, TotalBasis


@dataclass(frozen=True)
class ObservedCount:
    """A number of recorded occurrences and how much it covers.

    With ``PARTIAL`` coverage the value is a lower bound. With ``UNAVAILABLE``
    there is no value.
    """

    value: int | None
    coverage: MeasurementCoverage

    def __post_init__(self) -> None:
        optional_count(self.value, "value")
        require_instance(self.coverage, MeasurementCoverage, "coverage")
        if (self.value is None) != (self.coverage is MeasurementCoverage.UNAVAILABLE):
            raise ValueError("a value is absent exactly when coverage is unavailable")


@dataclass(frozen=True)
class TokenTotal:
    """A supplied token sum with its basis, coverage and accounting scope.

    The accounting scope is the set of inference roles and whether unsuccessful
    calls count. A ``PARTIAL`` sum is a lower bound and not the total of its
    scope. Nothing is computed, and no per-call value is derived from a total.

    ``PER_CALL`` sums recorded calls in scope that share one source and one
    measurement scope, which ``ExecutionRecord`` verifies. ``INDEPENDENT`` is an
    aggregate observed as such: it needs no per-call measurement, and call counts
    are given only when known. Declaring it ``COMPLETE`` states that it covers
    its whole accounting scope, which requires a known measurement scope. Report
    it as ``PARTIAL`` when that cannot be established.

    Attributes:
        dimension: Input, output or independently observed total tokens.
        coverage: Coverage of the sum over its accounting scope.
        basis: Per-call measurements or an independent aggregate.
        roles: Inference roles in scope, at least one.
        includes_unsuccessful: Whether unsuccessful calls are in scope.
        count: Summed tokens; ``None`` when unavailable.
        calls_observed: Calls the sum covers, when known.
        calls_in_scope: Calls that occurred in scope, when known.
        source: Who produced the measurement.
        measurement_scope: What the measurement covers.
    """

    dimension: TokenDimension
    coverage: MeasurementCoverage
    basis: TotalBasis
    roles: tuple[ConsumerRole, ...]
    includes_unsuccessful: bool
    count: int | None = None
    calls_observed: int | None = None
    calls_in_scope: int | None = None
    source: MeasurementSource | None = None
    measurement_scope: MeasurementScope | None = None

    def __post_init__(self) -> None:
        require_instance(self.dimension, TokenDimension, "dimension")
        require_instance(self.coverage, MeasurementCoverage, "coverage")
        require_instance(self.basis, TotalBasis, "basis")
        roles = freeze_instances(self.roles, ConsumerRole, "roles")
        if not roles:
            raise ValueError("roles must name at least one inference role")
        require_unique(roles, "roles")
        object.__setattr__(self, "roles", roles)
        require_instance(self.includes_unsuccessful, bool, "includes_unsuccessful")
        for name in ("count", "calls_observed", "calls_in_scope"):
            optional_count(getattr(self, name), name)
        optional_instance(self.source, MeasurementSource, "source")
        optional_instance(self.measurement_scope, MeasurementScope, "measurement_scope")

        provenance = (self.source is not None, self.measurement_scope is not None)
        if self.coverage is MeasurementCoverage.UNAVAILABLE:
            if self.count is not None or self.calls_observed is not None or any(provenance):
                raise ValueError("an unavailable total carries no count, calls or provenance")
            return
        if self.count is None:
            raise ValueError(f"a {self.coverage.value} total requires a count")
        if self.basis is TotalBasis.PER_CALL:
            self._check_per_call(all(provenance))
        else:
            self._check_independent(all(provenance))

    def _check_per_call(self, has_provenance: bool) -> None:
        if self.calls_observed is None:
            raise ValueError("a per-call total requires calls_observed")
        if self.calls_observed and not has_provenance:
            raise ValueError("observed calls require source and measurement_scope")
        if self.coverage is MeasurementCoverage.COMPLETE:
            if self.calls_in_scope != self.calls_observed:
                raise ValueError("a complete total observes every call in scope")
            if self.calls_observed == 0 and self.count != 0:
                raise ValueError("no call cannot produce tokens")
        else:
            self._check_partial_calls()

    def _check_independent(self, has_provenance: bool) -> None:
        if not has_provenance:
            raise ValueError("an independent total requires source and measurement_scope")
        if self.coverage is MeasurementCoverage.COMPLETE:
            if self.measurement_scope is MeasurementScope.UNKNOWN:
                raise ValueError("a total of unknown measurement scope cannot be complete")
            if self.calls_observed != self.calls_in_scope:
                raise ValueError("a complete total observes every call in scope")
            if self.calls_observed == 0 and self.count != 0:
                raise ValueError("no call cannot produce tokens")
        elif self.calls_observed is not None:
            self._check_partial_calls()

    def _check_partial_calls(self) -> None:
        if self.calls_observed == 0:
            raise ValueError("a partial total observes at least one call")
        if self.calls_in_scope is not None and self.calls_in_scope <= self.calls_observed:
            raise ValueError("a partial total observes fewer calls than are in scope")


@dataclass(frozen=True)
class ExecutionDuration:
    """End-to-end duration of the whole run, observed as one measurement.

    ``DurationMeasurement`` describes one inference, and its scopes do not cover
    a run, so this is a separate type. It is never a sum of inference durations.
    """

    seconds: float
    source: MeasurementSource

    def __post_init__(self) -> None:
        # The numeric and provenance rules are those of the inference measurement.
        DurationMeasurement(self.seconds, self.source, MeasurementScope.UNKNOWN)


@dataclass(frozen=True)
class ResourceEvidence:
    """What was observed about the resources of one run.

    Attributes:
        inference_coverage: ``COMPLETE`` when every inference call of the run, in
            every role, is recorded, ``PARTIAL`` when some may be missing, ``UNAVAILABLE`` when
            calls were not observed.
        agent_coverage: The same for agent executions.
        token_totals: Supplied token sums; may be empty.
        execution_duration: End-to-end duration, or ``None``.
        clarification_questions: Questions asked, or ``None`` when not known.
    """

    inference_coverage: MeasurementCoverage
    agent_coverage: MeasurementCoverage
    token_totals: tuple[TokenTotal, ...] = ()
    execution_duration: ExecutionDuration | None = None
    clarification_questions: int | None = None

    def __post_init__(self) -> None:
        require_instance(self.inference_coverage, MeasurementCoverage, "inference_coverage")
        require_instance(self.agent_coverage, MeasurementCoverage, "agent_coverage")
        totals = freeze_instances(self.token_totals, TokenTotal, "token_totals")
        require_unique(
            [
                (
                    t.dimension,
                    t.basis,
                    frozenset(t.roles),
                    t.includes_unsuccessful,
                    t.source,
                    t.measurement_scope,
                )
                for t in totals
            ],
            "token totals",
        )
        object.__setattr__(self, "token_totals", totals)
        optional_instance(self.execution_duration, ExecutionDuration, "execution_duration")
        optional_count(self.clarification_questions, "clarification_questions")
        reject_sensitive_content(self, "ResourceEvidence")
