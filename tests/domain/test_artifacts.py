"""Contract tests for InputArtifact (synthetic data only)."""

import dataclasses

import pytest

from src.domain import FrozenMap, InputArtifact, InputKind


def text_artifact(**overrides):
    fields = dict(
        artifact_id="art-text-1",
        kind=InputKind.TEXT,
        source_reference="officer-statement",
        content="  Synthetic statement.\nSecond line.  ",
    )
    fields.update(overrides)
    return InputArtifact(**fields)


def test_text_artifact_preserves_the_supplied_text_verbatim():
    artifact = text_artifact(language="es")
    assert artifact.content == "  Synthetic statement.\nSecond line.  "
    assert artifact.language == "es"
    assert artifact.content_reference is None


def test_language_metadata_does_not_alter_content():
    assert text_artifact(language="en").content == text_artifact(language="es").content


def test_form_artifact_preserves_structured_information():
    form = {"name": "Synthetic Person", "age": 0, "injured": False, "tags": ["a", "b"], "notes": None}
    artifact = InputArtifact("art-form-1", InputKind.FORM, "intake-form", content=form)
    assert isinstance(artifact.content, FrozenMap)
    assert artifact.content["injured"] is False
    assert artifact.content["age"] == 0
    assert artifact.content["tags"] == ("a", "b")
    assert artifact.content["notes"] is None


@pytest.mark.parametrize("kind", [InputKind.AUDIO, InputKind.DOCUMENT])
def test_audio_and_document_artifacts_use_references(kind):
    artifact = InputArtifact(
        "art-ref-1", kind, "recording-device-1", content_reference="store://synthetic/item-1",
        media_type="audio/wav",
    )
    assert artifact.content is None
    assert artifact.content_reference == "store://synthetic/item-1"
    assert artifact.media_type == "audio/wav"


@pytest.mark.parametrize("kind", [InputKind.AUDIO, InputKind.DOCUMENT])
def test_audio_and_document_artifacts_reject_embedded_content(kind):
    with pytest.raises(ValueError):
        InputArtifact("a", kind, "src", content="data", content_reference="ref")
    with pytest.raises((TypeError, ValueError)):
        InputArtifact("a", kind, "src", content=b"raw", content_reference="ref")


@pytest.mark.parametrize("kind", [InputKind.AUDIO, InputKind.DOCUMENT])
def test_audio_and_document_artifacts_require_a_reference(kind):
    with pytest.raises(ValueError):
        InputArtifact("a", kind, "src")


def test_text_and_form_artifacts_reject_content_references():
    with pytest.raises(ValueError):
        text_artifact(content_reference="store://x")
    with pytest.raises(ValueError):
        InputArtifact("a", InputKind.FORM, "src", content={"k": 1}, content_reference="store://x")


def test_text_artifacts_require_non_blank_text():
    for bad in ("", "   \n"):
        with pytest.raises(ValueError):
            text_artifact(content=bad)
    for bad in (None, 5, ["text"], {"k": "v"}):
        with pytest.raises((TypeError, ValueError)):
            text_artifact(content=bad)


def test_form_artifacts_require_a_mapping():
    for bad in (None, "text", ["a"], 3):
        with pytest.raises((TypeError, ValueError)):
            InputArtifact("a", InputKind.FORM, "src", content=bad)


def test_form_content_rejects_unsupported_values():
    with pytest.raises(TypeError):
        InputArtifact("a", InputKind.FORM, "src", content={"k": object()})
    with pytest.raises(ValueError):
        InputArtifact("a", InputKind.FORM, "src", content={"k": float("nan")})


def test_kind_must_be_an_input_kind_and_is_never_coerced():
    with pytest.raises(TypeError):
        text_artifact(kind="text")


@pytest.mark.parametrize("field", ["artifact_id", "source_reference"])
@pytest.mark.parametrize("bad", ["", "   "])
def test_required_text_fields_must_not_be_blank(field, bad):
    with pytest.raises(ValueError):
        text_artifact(**{field: bad})


def test_identifiers_must_be_clean_strings():
    for bad in (" padded ", "line\nbreak", ""):
        with pytest.raises(ValueError):
            text_artifact(artifact_id=bad)
    with pytest.raises(TypeError):
        text_artifact(artifact_id=7)


def test_media_type_must_look_like_a_media_type():
    assert text_artifact(media_type="text/plain; charset=utf-8").media_type.startswith("text/plain")
    for bad in ("plain", "", "/"):
        with pytest.raises(ValueError):
            text_artifact(media_type=bad)


@pytest.mark.parametrize(
    "reference",
    [
        "https://user:pass@example.test/audio.wav",
        "https://example.test/audio.wav?token=abc123",
        "https://example.test/audio.wav?api_key=abc123",
        "password=hunter2",
        "Authorization: Bearer abcdefgh12345678",
    ],
)
def test_references_must_not_contain_credentials(reference):
    with pytest.raises(ValueError):
        InputArtifact("a", InputKind.AUDIO, "src", content_reference=reference)
    with pytest.raises(ValueError):
        text_artifact(source_reference=reference)


def test_ordinary_references_are_accepted():
    for reference in ("store://synthetic/tokens-report.pdf", "https://example.test/files/assign.wav"):
        assert InputArtifact("a", InputKind.DOCUMENT, "src", content_reference=reference)


def test_derived_artifact_retains_references_to_its_sources():
    derived = InputArtifact(
        "art-transcript", InputKind.TEXT, "transcription-step", content="Transcript.",
        derived_from=["art-audio"],
    )
    assert derived.derived_from == ("art-audio",)


def test_artifact_cannot_derive_from_itself():
    with pytest.raises(ValueError):
        text_artifact(derived_from=["art-text-1"])


def test_derivation_sources_must_be_unique_identifiers():
    with pytest.raises(ValueError):
        text_artifact(derived_from=["a", "a"])
    with pytest.raises(ValueError):
        text_artifact(derived_from=[""])
    with pytest.raises(TypeError):
        text_artifact(derived_from="art-audio")


def test_artifacts_are_immutable():
    artifact = text_artifact()
    with pytest.raises(dataclasses.FrozenInstanceError):
        artifact.content = "changed"  # type: ignore[misc]


def test_derivation_input_is_copied():
    sources = ["art-audio"]
    artifact = text_artifact(derived_from=sources)
    sources.append("art-other")
    assert artifact.derived_from == ("art-audio",)


def test_form_content_is_deeply_immutable_and_isolated_from_the_input():
    form = {"address": {"street": "Synthetic St"}, "phones": ["1"]}
    artifact = InputArtifact("a", InputKind.FORM, "src", content=form)
    form["address"]["street"] = "changed"
    form["phones"].append("2")
    assert artifact.content["address"]["street"] == "Synthetic St"
    assert artifact.content["phones"] == ("1",)
    with pytest.raises(TypeError):
        artifact.content["address"]["street"] = "x"


def test_equal_artifacts_are_equal_and_hashable():
    first, second = text_artifact(), text_artifact()
    assert first == second
    assert len({first, second}) == 1
