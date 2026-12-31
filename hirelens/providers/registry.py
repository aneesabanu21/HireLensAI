"""Registry of analysis providers, keyed by ``ProcessingMode``.

Later phases register their providers here (local embedding, Thinkbridge). A mode with
no registered factory is reported as unavailable, which lets the pipeline fall back to
the rule-based provider with a clear reason.
"""

from collections.abc import Callable

from hirelens.config import AppSettings
from hirelens.enums import ProcessingMode
from hirelens.errors import HireLensError, ProviderError, ProviderUnavailableError
from hirelens.providers.base import AnalysisProvider
from hirelens.providers.rule_based import RuleBasedProvider

ProviderFactory = Callable[[AppSettings], AnalysisProvider]


class ProviderRegistry:
    """Maps processing modes to provider factories."""

    def __init__(self) -> None:
        self._factories: dict[ProcessingMode, ProviderFactory] = {}

    def register(
        self, mode: ProcessingMode, factory: ProviderFactory, *, replace: bool = False
    ) -> None:
        if mode in self._factories and not replace:
            raise ValueError(f"A provider is already registered for mode '{mode.value}'.")
        self._factories[mode] = factory

    def is_registered(self, mode: ProcessingMode) -> bool:
        return mode in self._factories

    def registered_modes(self) -> list[ProcessingMode]:
        return [mode for mode in ProcessingMode if mode in self._factories]

    def create(self, mode: ProcessingMode, settings: AppSettings) -> AnalysisProvider:
        """Build a provider and check that it is usable.

        Raises ``ProviderError`` subclasses for any provider problem. Unexpected errors
        raised while constructing a provider are wrapped without echoing their message,
        which could contain configuration values.
        """
        factory = self._factories.get(mode)
        if factory is None:
            raise ProviderUnavailableError(f"{mode.label} is not available in this build.")
        try:
            provider = factory(settings)
            provider.check_available()
        except ProviderError:
            raise
        except HireLensError as exc:
            raise ProviderUnavailableError(exc.message, hint=exc.hint) from exc
        except Exception as exc:  # noqa: BLE001 - provider construction must not crash the app
            raise ProviderUnavailableError(
                f"{mode.label} could not be started.",
                details=type(exc).__name__,
            ) from exc
        if provider.mode is not mode:
            raise ProviderUnavailableError(
                f"{mode.label} could not be started: the provider reports a different mode."
            )
        return provider


def _local_embedding_factory(settings: AppSettings) -> AnalysisProvider:
    # Imported here so the optional embedding code is only loaded when it is requested.
    from hirelens.providers.local_embedding import LocalEmbeddingProvider

    return LocalEmbeddingProvider.from_app_settings(settings)


def build_default_registry() -> ProviderRegistry:
    """Registry with the providers that exist in this build."""
    registry = ProviderRegistry()
    registry.register(ProcessingMode.RULE_BASED, lambda _settings: RuleBasedProvider())
    registry.register(ProcessingMode.LOCAL_EMBEDDING, _local_embedding_factory)
    return registry