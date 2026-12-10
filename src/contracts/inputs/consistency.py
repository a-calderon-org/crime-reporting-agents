"""Structural consistency between an input processing request and its result."""

from ...domain import InputArtifact
from ._validation import require_instance
from .requests import InputProcessingRequest
from .results import InputProcessingResult


def validate_input_processing_result(
    request: InputProcessingRequest,
    result: InputProcessingResult,
) -> None:
    """Check that ``result`` is attributable to the artifact of ``request``.

    Only identities and lineage are compared. Passing does not show that any
    extracted information, transcript or translation is accurate.

    Raises:
        TypeError: when an argument has the wrong type.
        ValueError: for the first inconsistency found.
    """
    require_instance(request, InputProcessingRequest, "request")
    require_instance(result, InputProcessingResult, "result")
    if result.request_id != request.request_id:
        raise ValueError("result.request_id does not match the request")

    original_id = request.artifact.artifact_id
    derived_ids = {a.artifact_id for a in result.derived_artifacts}
    if original_id in derived_ids:
        raise ValueError(f"a derived artifact reuses the original identifier {original_id!r}")

    known = derived_ids | {original_id}
    for artifact in result.derived_artifacts:
        for source_id in artifact.derived_from:
            if source_id not in known:
                raise ValueError(
                    f"artifact {artifact.artifact_id!r} is derived from {source_id!r}, which is "
                    "neither the request artifact nor one of its derivatives"
                )
    _require_lineage(original_id, result.derived_artifacts)

    for candidate in result.candidate_observations:
        observation = candidate.observation
        if observation.source_artifact_id not in known:
            raise ValueError(
                f"candidate observation {observation.observation_id!r} cites unauthorized "
                f"artifact {observation.source_artifact_id!r}"
            )


def _require_lineage(original_id: str, derived: tuple[InputArtifact, ...]) -> None:
    """Require every derivative to trace back to the original without a cycle.

    All sources are known to be the original or a derivative, and every
    derivative names a source, so an artifact that never resolves is in or
    behind a cycle.
    """
    resolved = {original_id}
    pending = list(derived)
    while pending:
        ready = {a.artifact_id for a in pending if resolved.issuperset(a.derived_from)}
        if not ready:
            raise ValueError(f"artifact derivation is cyclic at {pending[0].artifact_id!r}")
        resolved |= ready
        pending = [a for a in pending if a.artifact_id not in ready]
