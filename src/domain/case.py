"""Case context: an immutable snapshot of consolidated case information."""

from dataclasses import dataclass

from ._validation import freeze_instances, require_identifier, require_revision, require_unique
from .artifacts import InputArtifact
from .facts import CaseFact


@dataclass(frozen=True)
class CaseContext:
    """Immutable snapshot of the consolidated information of one case.

    A changed context is a new, externally constructed snapshot with its own
    ``revision``; earlier snapshots are never modified. Revisions are not
    managed automatically. No crime-specific field is mandatory: case content
    lives in extensible facts keyed by open strings.

    Integrity enforced within the snapshot: unique artifact identifiers, fact
    identifiers and fact keys; every observation source resolves to an
    artifact; every derivation source resolves to an artifact; derivation
    chains are acyclic. Unknown, contradictory and pending facts are kept as is.

    Attributes:
        case_id: Stable, externally assigned identifier.
        report_type: Extensible report type (an open string).
        revision: Non-negative revision number assigned by the caller.
        artifacts: All supplied source artifacts.
        facts: Case facts keyed by unique semantic keys.
    """

    case_id: str
    report_type: str
    revision: int
    artifacts: tuple[InputArtifact, ...] = ()
    facts: tuple[CaseFact, ...] = ()

    def __post_init__(self) -> None:
        require_identifier(self.case_id, "case_id")
        require_identifier(self.report_type, "report_type")
        require_revision(self.revision, "revision")
        artifacts = freeze_instances(self.artifacts, InputArtifact, "artifacts")
        facts = freeze_instances(self.facts, CaseFact, "facts")

        require_unique([a.artifact_id for a in artifacts], "artifact identifiers")
        require_unique([f.fact_id for f in facts], "fact identifiers")
        require_unique([f.key for f in facts], "fact keys")

        known = {a.artifact_id for a in artifacts}
        for artifact in artifacts:
            for source_id in artifact.derived_from:
                if source_id not in known:
                    raise ValueError(
                        f"artifact {artifact.artifact_id!r} is derived from unknown artifact {source_id!r}"
                    )
        for fact in facts:
            for observation in fact.observations:
                if observation.source_artifact_id not in known:
                    raise ValueError(
                        f"observation {observation.observation_id!r} of fact {fact.fact_id!r} "
                        f"cites unknown artifact {observation.source_artifact_id!r}"
                    )
        _reject_derivation_cycles(artifacts)

        object.__setattr__(self, "artifacts", artifacts)
        object.__setattr__(self, "facts", facts)


def _reject_derivation_cycles(artifacts: tuple[InputArtifact, ...]) -> None:
    """Depth-first search over ``derived_from`` links; sources are known to resolve."""
    sources = {a.artifact_id: a.derived_from for a in artifacts}
    finished: set[str] = set()
    for start in sources:
        if start in finished:
            continue
        path = [start]
        on_path = {start}
        pending = [iter(sources[start])]
        while pending:
            child = next(pending[-1], None)
            if child is None:
                node = path.pop()
                on_path.discard(node)
                finished.add(node)
                pending.pop()
            elif child in on_path:
                raise ValueError(f"artifact derivation is cyclic through {child!r}")
            elif child not in finished:
                path.append(child)
                on_path.add(child)
                pending.append(iter(sources[child]))
