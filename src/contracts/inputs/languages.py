"""The explicit language configuration of one interaction."""

from dataclasses import dataclass

from ._validation import freeze_sequence, require_identifier, require_unique


@dataclass(frozen=True)
class LanguagePolicy:
    """Languages accepted for input, used in conversation and used in reports.

    Language identifiers are explicit configuration values compared exactly as
    written: there is no language taxonomy, normalization, detection or
    translation, so ``es`` and ``es-CR`` are different identifiers. The
    conversation and report languages are independent of each other and of the
    accepted input languages.

    Attributes:
        accepted_input_languages: Non-empty, unique identifiers.
        conversation_language: Language of the user-facing conversation.
        report_language: Language of the generated report.
    """

    accepted_input_languages: tuple[str, ...]
    conversation_language: str
    report_language: str

    def __post_init__(self) -> None:
        accepted = freeze_sequence(self.accepted_input_languages, "accepted_input_languages")
        if not accepted:
            raise ValueError("accepted_input_languages must contain at least one language")
        for language in accepted:
            require_identifier(language, "accepted_input_languages item")
        require_unique(accepted, "accepted_input_languages")
        require_identifier(self.conversation_language, "conversation_language")
        require_identifier(self.report_language, "report_language")
        object.__setattr__(self, "accepted_input_languages", accepted)

    def accepts_input_language(self, language: str | None) -> bool:
        """Whether an original input with this declared language is admissible.

        ``None`` means the language is unknown. It is admissible and stays
        unknown.
        """
        return language is None or language in self.accepted_input_languages
