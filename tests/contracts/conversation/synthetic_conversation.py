"""Synthetic builders shared by the conversation contract tests. No real data.

The story: ``m-1`` supplies a statement, ``m-2`` asks one question and ``m-3``
answers it with an audio artifact that has a derived transcript.
"""

from dataclasses import replace

from src.contracts.conversation import (
    ClarificationLimits,
    ClarificationProgress,
    ConversationHistory,
    ConversationMessage,
    ConversationRole,
    ConversationSnapshot,
)
from src.contracts.inputs import LanguagePolicy
from src.domain import (
    CaseContext,
    CaseFact,
    ClarificationRequest,
    ClarificationStatus,
    ConversationStage,
    ConversationState,
    EvidenceStatus,
    FactObservation,
    InformationStatus,
    InputArtifact,
    InputKind,
)

POLICY = LanguagePolicy(("es", "en"), "es", "en")


def text_artifact(artifact_id="artifact-1", content="Declaración sintética.", **changes):
    values = {"language": "es"} | changes
    return InputArtifact(
        artifact_id, InputKind.TEXT, "synthetic-officer", content=content, **values
    )


def audio_artifact(artifact_id="audio-1", **changes):
    return InputArtifact(
        artifact_id,
        InputKind.AUDIO,
        "synthetic-officer",
        content_reference=f"synthetic://{artifact_id}",
        **changes,
    )


STATEMENT = text_artifact()
ANSWER = audio_artifact()
TRANSCRIPT = text_artifact("transcript-1", derived_from=("audio-1",))


def observation(observation_id="obs-1", value=None, source="artifact-1"):
    value = {"flag": True, "count": 1} if value is None else value
    return FactObservation(observation_id, value, source, EvidenceStatus.REPORTED)


LOCATION = CaseFact(
    "fact-1", "synthetic_location", InformationStatus.SUPPLIED, (observation(),)
)
TIME = CaseFact("fact-2", "synthetic_time", InformationStatus.UNKNOWN)


def user(message_id="m-1", artifacts=("artifact-1",), answers=()):
    return ConversationMessage(message_id, ConversationRole.USER, None, artifacts, answers)


def assistant(message_id="m-2", asks=("clar-1",), content="¿Pregunta sintética?"):
    return ConversationMessage(message_id, ConversationRole.ASSISTANT, content, (), asks)


def notice(message_id="m-9", content="Aviso sintético."):
    return ConversationMessage(message_id, ConversationRole.SYSTEM, content, (), ())


def clarification(request_id="clar-1", status=ClarificationStatus.OPEN, **changes):
    values = {
        "request_id": request_id,
        "case_id": "case-1",
        "target_fact_ids": ("fact-2",),
        "question": "¿Pregunta sintética?",
        "status": status,
    }
    return ClarificationRequest(**(values | changes))


def snapshot(
    messages=(),
    artifacts=(STATEMENT,),
    facts=(LOCATION, TIME),
    requests=(),
    revision=1,
    collected=None,
    stage=ConversationStage.COLLECTING_INPUT,
    max_questions=3,
    asked=None,
    reason=None,
    policy=POLICY,
):
    if collected is None:
        collected = tuple(a.artifact_id for a in artifacts)
    if asked is None:
        asked = sum(
            len(m.clarification_request_ids)
            for m in messages
            if m.role is ConversationRole.ASSISTANT
        )
    return ConversationSnapshot(
        ConversationHistory("conversation-1", "case-1", messages),
        ConversationState("conversation-1", "case-1", revision, stage, collected, requests),
        CaseContext("case-1", "synthetic_report", revision, artifacts, facts),
        policy,
        ClarificationProgress(ClarificationLimits(max_questions), asked, reason),
    )


def asked_snapshot(**changes):
    """After the first statement and one open question."""
    values = {
        "messages": (user(), assistant()),
        "requests": (clarification(),),
        "stage": ConversationStage.CLARIFYING,
    }
    return snapshot(**(values | changes))


def answered_snapshot(**changes):
    """After the answer, recorded against the request through its transcript."""
    values = {
        "messages": (user(), assistant(), user("m-3", ("audio-1",), ("clar-1",))),
        "artifacts": (STATEMENT, ANSWER, TRANSCRIPT),
        "requests": (
            clarification(
                status=ClarificationStatus.RESOLVED, response_artifact_ids=("transcript-1",)
            ),
        ),
        "facts": (
            LOCATION,
            replace(
                TIME,
                status=InformationStatus.SUPPLIED,
                observations=(observation("obs-2", "Synthetic time", "transcript-1"),),
            ),
        ),
        "revision": 2,
        "stage": ConversationStage.CONSOLIDATING_CONTEXT,
    }
    return snapshot(**(values | changes))
