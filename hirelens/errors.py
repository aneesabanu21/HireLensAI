"""Custom exception types for HireLens AI.

Every exception carries a recruiter-friendly ``message`` and an optional
``hint`` describing what the user can do next. Exceptions never embed secrets
(API keys, tokens) in their text.

``triggers_fallback`` tells the pipeline whether a failure should switch to the
clearly labelled rule-based provider (provider problems) or stop the run with a
message (input problems, such as an unreadable document).
"""

from typing import ClassVar


class HireLensError(Exception):
    """Base class for all HireLens AI errors."""

    default_message: ClassVar[str] = "An unexpected HireLens AI error occurred."
    triggers_fallback: ClassVar[bool] = False

    def __init__(
        self,
        message: str | None = None,
        *,
        hint: str | None = None,
        details: str | None = None,
    ) -> None:
        self.message = message or self.default_message
        self.hint = hint
        self.details = details
        super().__init__(self.message)

    @property
    def user_message(self) -> str:
        """Message plus hint, suitable for display in the UI."""
        if self.hint:
            return f"{self.message} {self.hint}"
        return self.message


# --- Configuration -----------------------------------------------------------


class ConfigurationError(HireLensError):
    """Invalid or inconsistent application configuration."""

    default_message = "The application configuration is invalid."


# --- Input documents ---------------------------------------------------------


class DocumentError(HireLensError):
    """Base class for problems with an input document."""

    default_message = "The document could not be processed."


class UnsupportedFileTypeError(DocumentError):
    default_message = "This file type is not supported."


class UnreadableDocumentError(DocumentError):
    """The document has no extractable text (for example a scanned PDF)."""

    default_message = "No readable text could be extracted from this document."


class InsufficientResumeError(DocumentError):
    default_message = "The resume does not contain enough text to assess."


class InsufficientJobDescriptionError(DocumentError):
    default_message = "The job description does not contain enough detail to assess."


# --- Providers (AI, local embedding, rule-based) -------------------------------


class ProviderError(HireLensError):
    """Base class for provider failures. These may trigger the labelled fallback."""

    default_message = "The analysis provider failed."
    triggers_fallback = True


class ProviderUnavailableError(ProviderError):
    default_message = "The selected analysis provider is not available."


class OptionalDependencyMissingError(ProviderUnavailableError):
    """An optional package (for example sentence-transformers) is not installed."""

    default_message = "An optional dependency required by this provider is not installed."


class MissingCredentialsError(ProviderError):
    default_message = "Credentials for the selected provider are not configured."


class ProviderAuthError(ProviderError):
    default_message = "The provider rejected the supplied credentials."


class ProviderTimeoutError(ProviderError):
    default_message = "The provider did not respond in time."


class MalformedModelOutputError(ProviderError):
    """Provider output could not be parsed or failed schema validation."""

    default_message = "The provider returned output that could not be validated."