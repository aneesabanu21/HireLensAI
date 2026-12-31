"""Tests for hirelens.errors."""

import pytest

from hirelens import errors


def test_default_message_and_user_message():
    err = errors.UnreadableDocumentError()
    assert err.message == errors.UnreadableDocumentError.default_message
    assert err.user_message == err.message


def test_hint_is_appended_to_user_message():
    err = errors.UnreadableDocumentError(hint="Please upload a DOCX or TXT version.")
    assert err.user_message.endswith("Please upload a DOCX or TXT version.")
    assert err.message in err.user_message


def test_custom_message_overrides_default():
    assert errors.InsufficientResumeError("Too short.").message == "Too short."


@pytest.mark.parametrize(
    "error_cls",
    [
        errors.ProviderUnavailableError,
        errors.OptionalDependencyMissingError,
        errors.MissingCredentialsError,
        errors.ProviderAuthError,
        errors.ProviderTimeoutError,
        errors.MalformedModelOutputError,
    ],
)
def test_provider_errors_trigger_fallback(error_cls):
    assert issubclass(error_cls, errors.ProviderError)
    assert error_cls.triggers_fallback is True


@pytest.mark.parametrize(
    "error_cls",
    [
        errors.ConfigurationError,
        errors.UnsupportedFileTypeError,
        errors.UnreadableDocumentError,
        errors.InsufficientResumeError,
        errors.InsufficientJobDescriptionError,
    ],
)
def test_input_and_config_errors_do_not_trigger_fallback(error_cls):
    assert error_cls.triggers_fallback is False


def test_all_errors_share_base_class():
    for name in dir(errors):
        obj = getattr(errors, name)
        if isinstance(obj, type) and issubclass(obj, Exception) and obj is not errors.HireLensError:
            assert issubclass(obj, errors.HireLensError)


def test_optional_dependency_error_is_a_provider_unavailable_error():
    assert issubclass(errors.OptionalDependencyMissingError, errors.ProviderUnavailableError)