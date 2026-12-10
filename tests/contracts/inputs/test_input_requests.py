"""Input artifacts at the processing boundary and the language policy."""

from dataclasses import FrozenInstanceError

import pytest
from synthetic_inputs import POLICY, derived, processing_request

from src.contracts.inputs import LanguagePolicy
from src.domain import FrozenMap, InputArtifact, InputKind

TEXT = InputArtifact("text-1", InputKind.TEXT, "synthetic-source", "es", "  Texto original.\n")
FORM = InputArtifact(
    "form-1", InputKind.FORM, "synthetic-source", "en", {"flag": True, "items": [1, {"a": None}]}
)
AUDIO = InputArtifact(
    "audio-1", InputKind.AUDIO, "synthetic-source", content_reference="synthetic://audio"
)
DOCUMENT = InputArtifact(
    "document-1",
    InputKind.DOCUMENT,
    "synthetic-source",
    "en",
    content_reference="synthetic://document",
    media_type="application/pdf",
)


@pytest.mark.parametrize("artifact", [TEXT, FORM, AUDIO, DOCUMENT], ids=lambda a: a.kind.value)
def test_every_input_kind_is_carried_unchanged(artifact):
    request = processing_request(artifact=artifact)
    assert request.artifact is artifact


def test_all_input_kinds_are_covered():
    assert {a.kind for a in (TEXT, FORM, AUDIO, DOCUMENT)} == set(InputKind)


def test_original_content_and_unknown_language_are_preserved():
    assert processing_request(artifact=TEXT).artifact.content == "  Texto original.\n"
    assert processing_request(artifact=AUDIO).artifact.language is None


def test_nested_form_values_are_immutable():
    content = processing_request(artifact=FORM).artifact.content
    assert isinstance(content, FrozenMap)
    assert content["items"] == (1, FrozenMap({"a": None}))
    with pytest.raises(TypeError):
        content["flag"] = False


def test_request_requires_an_original_artifact():
    with pytest.raises(ValueError, match="original artifact"):
        processing_request(artifact=derived())


def test_request_rejects_a_language_outside_the_policy():
    artifact = InputArtifact("text-2", InputKind.TEXT, "synthetic-source", "fr", "Texte.")
    with pytest.raises(ValueError, match="not an accepted input language"):
        processing_request(artifact=artifact)


def test_language_dimensions_are_independent_and_immutable():
    accepted = ["es"]
    policy = LanguagePolicy(accepted, "pt", "en")
    accepted.append("fr")
    assert policy.accepted_input_languages == ("es",)
    assert (policy.conversation_language, policy.report_language) == ("pt", "en")
    assert policy.accepts_input_language("es") and policy.accepts_input_language(None)
    assert not policy.accepts_input_language("es-CR")
    with pytest.raises(FrozenInstanceError):
        policy.report_language = "es"


@pytest.mark.parametrize(
    ("accepted", "conversation", "report", "error"),
    [
        ((), "es", "es", ValueError),
        (("es", "es"), "es", "es", ValueError),
        ((" ",), "es", "es", ValueError),
        ("es", "es", "es", TypeError),
        (("es",), "", "es", ValueError),
        (("es",), "es", None, TypeError),
    ],
)
def test_language_policy_rejects_invalid_configuration(accepted, conversation, report, error):
    with pytest.raises(error):
        LanguagePolicy(accepted, conversation, report)


def test_request_rejects_wrong_types():
    with pytest.raises(TypeError):
        processing_request(language_policy=("es",))
    assert processing_request().language_policy == POLICY
