"""Controlled categories of the skill contracts."""

from enum import StrEnum


class SkillInputKind(StrEnum):
    """What the name of a declared skill input refers to.

    ``CASE_FACT`` names a case fact key (``CaseFact.key``). ``CONTEXT_FIELD``
    names a descriptive field of the assigned context (``case_id``,
    ``context_revision`` or ``report_type``). ``PREVIOUS_SECTION`` names the
    section type (``ReportSection.section_type``) of an earlier section.
    """

    CASE_FACT = "case_fact"
    CONTEXT_FIELD = "context_field"
    PREVIOUS_SECTION = "previous_section"
