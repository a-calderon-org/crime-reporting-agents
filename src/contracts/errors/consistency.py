"""Causal-reference validation across the errors of one execution."""

from collections.abc import Sequence

from ._validation import require_instance
from .failures import ExecutionError


def validate_error_causes(errors: Sequence[ExecutionError]) -> None:
    """Check the errors of one run: identity, attribution and causes.

    Identifiers are unique, every error belongs to the same run, every cause
    resolves among the supplied errors and causes are acyclic. Causes are only
    those declared; none is inferred.
    """
    if not isinstance(errors, (list, tuple)):
        raise TypeError(f"errors must be a list or tuple, got {type(errors).__name__}")
    for error in errors:
        require_instance(error, ExecutionError, "errors item")
    causes = {error.error_id: error.cause_ids for error in errors}
    if len(causes) != len(errors):
        raise ValueError("error identifiers must be unique")
    if len({error.run_id for error in errors}) > 1:
        raise ValueError("errors belong to different runs")
    for error in errors:
        for cause in error.cause_ids:
            if cause not in causes:
                raise ValueError(f"error {error.error_id!r} names the unknown cause {cause!r}")

    remaining = dict(causes)
    while remaining:
        resolved = [key for key, items in remaining.items() if not set(items) & remaining.keys()]
        if not resolved:
            raise ValueError(f"error causes are cyclic among {sorted(remaining)}")
        for key in resolved:
            del remaining[key]
