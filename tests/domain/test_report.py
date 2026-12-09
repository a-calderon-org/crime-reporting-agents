"""Contract tests for ReportSection and ReportDocument (synthetic data only)."""

import dataclasses

import pytest

from src.domain import ReportDocument, ReportSection, ReportStatus


def section(section_id="sec-1", section_type="introduction", content="Synthetic narrative.", **overrides):
    fields = dict(section_id=section_id, section_type=section_type, content=content)
    fields.update(overrides)
    return ReportSection(**fields)


def document(sections=(), required=(), status=ReportStatus.PARTIAL, **overrides):
    fields = dict(
        report_id="report-1",
        case_id="case-1",
        context_revision=1,
        report_type="theft",
        language="en",
        sections=list(sections),
        required_section_types=list(required),
        status=status,
    )
    fields.update(overrides)
    return ReportDocument(**fields)


# --- ReportSection -------------------------------------------------------------


def test_section_types_are_extensible():
    for section_type in ("introduction", "narrative-of-events", "custom section 9"):
        assert section(section_type=section_type).section_type == section_type


def test_content_is_preserved_verbatim_and_separate_from_source_facts():
    built = section(content="  Two\n\nparagraphs.  ", source_fact_ids=["fact-1", "fact-2"])
    assert built.content == "  Two\n\nparagraphs.  "
    assert built.source_fact_ids == ("fact-1", "fact-2")


def test_source_references_are_optional():
    assert section().source_fact_ids == ()


def test_source_references_must_be_unique_identifiers():
    with pytest.raises(ValueError):
        section(source_fact_ids=["fact-1", "fact-1"])
    with pytest.raises(ValueError):
        section(source_fact_ids=[""])
    with pytest.raises(TypeError):
        section(source_fact_ids="fact-1")


def test_source_references_are_copied():
    sources = ["fact-1"]
    built = section(source_fact_ids=sources)
    sources.append("fact-2")
    assert built.source_fact_ids == ("fact-1",)


def test_section_content_must_be_text_and_may_be_empty():
    assert section(content="").content == ""
    assert not section(content="  \n").has_content
    assert section().has_content
    with pytest.raises(TypeError):
        section(content=None)
    with pytest.raises(TypeError):
        section(content=["text"])


def test_section_identifiers_must_not_be_blank():
    with pytest.raises(ValueError):
        section(section_id="")
    with pytest.raises(ValueError):
        section(section_type=" ")


def test_section_carries_no_agent_or_model_attribution():
    names = {field.name for field in dataclasses.fields(ReportSection)}
    assert names == {"section_id", "section_type", "content", "source_fact_ids"}


def test_section_is_immutable():
    built = section()
    with pytest.raises(dataclasses.FrozenInstanceError):
        built.content = "changed"  # type: ignore[misc]


# --- ReportDocument ------------------------------------------------------------


def test_sections_keep_their_order():
    sections = [section("sec-3", "conclusion"), section("sec-1", "introduction"), section("sec-2", "development")]
    assert [s.section_id for s in document(sections).sections] == ["sec-3", "sec-1", "sec-2"]


def test_duplicate_section_identifiers_are_rejected():
    with pytest.raises(ValueError):
        document([section("sec-1"), section("sec-1", "conclusion")])


def test_several_sections_may_share_a_type():
    built = document([section("sec-1", "development"), section("sec-2", "development")])
    assert len(built.sections) == 2


def test_complete_report_with_default_style_sections():
    required = ["introduction", "development", "conclusion"]
    sections = [section(f"sec-{t}", t, f"Narrative for {t}.") for t in required]
    built = document(sections, required, ReportStatus.COMPLETE)
    assert built.status is ReportStatus.COMPLETE
    assert built.required_section_types == tuple(required)


def test_complete_report_with_custom_required_sections():
    built = document(
        [section("sec-1", "summary", "Short summary.")],
        ["summary"],
        ReportStatus.COMPLETE,
        report_type="incident-brief",
    )
    assert built.report_type == "incident-brief"


def test_introduction_development_conclusion_are_not_permanently_required():
    built = document([section("sec-1", "findings", "Findings.")], ["findings"], ReportStatus.COMPLETE)
    assert {s.section_type for s in built.sections}.isdisjoint({"introduction", "development", "conclusion"})


def test_complete_report_requires_an_explicit_completeness_definition():
    with pytest.raises(ValueError):
        document([section()], [], ReportStatus.COMPLETE)
    with pytest.raises(ValueError):
        document([], [], ReportStatus.COMPLETE)


def test_complete_report_requires_every_required_section_type():
    with pytest.raises(ValueError):
        document([section("sec-1", "introduction")], ["introduction", "conclusion"], ReportStatus.COMPLETE)


@pytest.mark.parametrize("empty", ["", "   \n"])
def test_complete_report_requires_non_empty_narrative(empty):
    with pytest.raises(ValueError):
        document([section("sec-1", "introduction", empty)], ["introduction"], ReportStatus.COMPLETE)


def test_complete_report_requires_every_section_of_a_required_type_to_have_narrative():
    sections = [section("sec-1", "development", "Text."), section("sec-2", "development", "")]
    with pytest.raises(ValueError):
        document(sections, ["development"], ReportStatus.COMPLETE)


def test_complete_report_may_contain_extra_optional_sections():
    sections = [section("sec-1", "introduction", "Text."), section("sec-2", "appendix", "")]
    assert document(sections, ["introduction"], ReportStatus.COMPLETE).status is ReportStatus.COMPLETE


def test_partial_report_permits_missing_and_empty_required_sections():
    assert document([], ["introduction", "conclusion"]).status is ReportStatus.PARTIAL
    assert document([section("sec-1", "introduction", "")], ["introduction"]).status is ReportStatus.PARTIAL


def test_partial_report_may_have_no_completeness_definition():
    assert document([section()]).required_section_types == ()


def test_status_is_declared_not_derived():
    required = ["introduction"]
    sections = [section("sec-1", "introduction", "Text.")]
    assert document(sections, required, ReportStatus.PARTIAL).status is ReportStatus.PARTIAL


def test_required_section_types_must_be_unique_identifiers():
    with pytest.raises(ValueError):
        document([], ["introduction", "introduction"])
    with pytest.raises(ValueError):
        document([], [""])
    with pytest.raises(TypeError):
        document(required_section_types="introduction")


def test_status_is_required_and_never_coerced():
    with pytest.raises(TypeError):
        document(status="complete")


def test_report_header_fields_are_validated():
    for field in ("report_id", "case_id", "report_type", "language"):
        with pytest.raises(ValueError):
            document(**{field: ""})
    with pytest.raises(ValueError):
        document(context_revision=-1)
    with pytest.raises(TypeError):
        document(context_revision="1")


def test_sections_must_be_report_sections():
    with pytest.raises(TypeError):
        document(["introduction"])
    with pytest.raises(TypeError):
        document(sections="sections")


def test_report_is_immutable_and_copies_its_inputs():
    sections = [section("sec-1", "introduction", "Text.")]
    required = ["introduction"]
    built = document(sections, required, ReportStatus.COMPLETE)
    sections.append(section("sec-2", "conclusion"))
    required.append("conclusion")
    assert len(built.sections) == 1
    assert built.required_section_types == ("introduction",)
    with pytest.raises(dataclasses.FrozenInstanceError):
        built.status = ReportStatus.PARTIAL  # type: ignore[misc]
    with pytest.raises(AttributeError):
        built.sections.append(section("sec-3"))  # type: ignore[attr-defined]


def test_structure_is_independent_of_output_formats():
    names = {field.name for field in dataclasses.fields(ReportDocument)}
    assert names == {
        "report_id", "case_id", "context_revision", "report_type", "language",
        "sections", "required_section_types", "status",
    }
