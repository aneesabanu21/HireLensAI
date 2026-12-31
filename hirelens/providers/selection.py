"""Choosing a provider and falling back honestly.

``select_provider`` builds the requested provider, or the rule-based provider with a
recorded reason when the requested one cannot start. ``run_with_fallback`` repeats a
failed stage with the rule-based provider when the failure is a provider problem
(timeouts, authentication, malformed output, ...). Fallbacks are always recorded, and
the resulting ``ProcessingInfo`` never claims more AI involvement than actually occurred.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TypeVar

from hirelens.config import AppSettings
from hirelens.enums import PipelineStage, ProcessingMode
from hirelens.errors import ProviderError
from hirelens.providers.base import AnalysisProvider
from hirelens.providers.registry import ProviderRegistry, build_default_registry
from hirelens.schemas import ProcessingInfo

T = TypeVar("T")


@dataclass(frozen=True)
class ProviderSelection:
    """The provider chosen for a run, and why."""

    provider: AnalysisProvider
    requested_mode: ProcessingMode
    fallback_provider: AnalysisProvider | None = None
    fallback_used: bool = False
    fallback_reason: str | None = None

    @property
    def active_mode(self) -> ProcessingMode:
        return self.provider.mode


@dataclass(frozen=True)
class StageOutcome:
    """Result of one provider-backed stage, with how it was produced."""

    result: object
    mode: ProcessingMode
    provider_name: str
    fallback_used: bool = False
    fallback_reason: str | None = None


def select_provider(
    settings: AppSettings,
    registry: ProviderRegistry | None = None,
    *,
    requested_mode: ProcessingMode | None = None,
) -> ProviderSelection:
    """Create the requested provider, falling back to rule-based when allowed."""
    registry = registry or build_default_registry()
    requested = requested_mode or settings.provider

    try:
        provider = registry.create(requested, settings)
    except ProviderError as exc:
        if requested is ProcessingMode.RULE_BASED or not settings.allow_fallback:
            raise
        fallback = registry.create(ProcessingMode.RULE_BASED, settings)
        return ProviderSelection(
            provider=fallback,
            requested_mode=requested,
            fallback_used=True,
            fallback_reason=exc.user_message,
        )

    fallback_provider: AnalysisProvider | None = None
    if requested is not ProcessingMode.RULE_BASED and settings.allow_fallback:
        try:
            fallback_provider = registry.create(ProcessingMode.RULE_BASED, settings)
        except ProviderError:
            fallback_provider = None
    return ProviderSelection(
        provider=provider, requested_mode=requested, fallback_provider=fallback_provider
    )


def run_with_fallback(
    selection: ProviderSelection,
    operation: Callable[[AnalysisProvider], T],
    stage: PipelineStage | None = None,
) -> StageOutcome:
    """Run ``operation`` with the selected provider; on a provider failure, retry rule-based.

    Only ``ProviderError`` failures that allow fallback are retried. Anything else, and
    failures of the rule-based provider itself, propagate unchanged. When ``stage`` is
    given, the outcome records how the provider processed that particular stage.
    """

    def mode_for(provider: AnalysisProvider) -> ProcessingMode:
        return provider.stage_mode(stage) if stage is not None else provider.mode

    primary = selection.provider
    try:
        return StageOutcome(
            result=operation(primary),
            mode=mode_for(primary),
            provider_name=primary.display_name,
            fallback_used=selection.fallback_used,
            fallback_reason=selection.fallback_reason,
        )
    except ProviderError as exc:
        fallback = selection.fallback_provider
        if fallback is None or not exc.triggers_fallback or primary.mode is fallback.mode:
            raise
        return StageOutcome(
            result=operation(fallback),
            mode=mode_for(fallback),
            provider_name=fallback.display_name,
            fallback_used=True,
            fallback_reason=exc.user_message,
        )


def build_processing_info(
    selection: ProviderSelection,
    stage_outcomes: Mapping[PipelineStage, StageOutcome] | None = None,
    timings_seconds: Mapping[str, float] | None = None,
) -> ProcessingInfo:
    """Summarise how a run was produced.

    The overall mode is the requested mode only if every provider-backed stage used it.
    If any stage fell back, the overall mode is the fallback's, so a mixed run is never
    presented as fully AI-generated; ``stage_modes`` keeps the per-stage detail.
    """
    outcomes = dict(stage_outcomes or {})
    stage_modes = {stage: outcome.mode for stage, outcome in outcomes.items()}

    fallback_outcomes = [o for o in outcomes.values() if o.fallback_used]
    fallback_used = selection.fallback_used or bool(fallback_outcomes)
    reason = selection.fallback_reason
    if reason is None and fallback_outcomes:
        reason = fallback_outcomes[0].fallback_reason

    if fallback_used:
        used = selection.fallback_provider if not selection.fallback_used else selection.provider
        used = used or selection.provider
    else:
        used = selection.provider

    mode = used.mode
    return ProcessingInfo(
        mode=mode,
        provider_name=used.display_name,
        model_name=used.model_name if mode is not ProcessingMode.RULE_BASED else None,
        requested_mode=selection.requested_mode,
        stage_modes=stage_modes,
        fallback_used=fallback_used,
        fallback_reason=reason if fallback_used else None,
        timings_seconds=dict(timings_seconds or {}),
    )