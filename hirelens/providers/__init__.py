"""Independent, interchangeable analysis providers.

Three providers share one interface (``AnalysisProvider``) and the schemas in
``hirelens.schemas``:

* rule-based fallback          (``ProcessingMode.RULE_BASED``)       - available now
* local embedding matching     (``ProcessingMode.LOCAL_EMBEDDING``)  - optional, later phase
* Thinkbridge AI model         (``ProcessingMode.THINKBRIDGE_AI``)   - later phase
"""

from hirelens.providers.base import AnalysisProvider
from hirelens.providers.registry import ProviderFactory, ProviderRegistry, build_default_registry
from hirelens.providers.rule_based import RuleBasedEngines, RuleBasedProvider
from hirelens.providers.selection import (
    ProviderSelection,
    StageOutcome,
    build_processing_info,
    run_with_fallback,
    select_provider,
)

__all__ = [
    "AnalysisProvider",
    "ProviderFactory",
    "ProviderRegistry",
    "ProviderSelection",
    "RuleBasedEngines",
    "RuleBasedProvider",
    "StageOutcome",
    "build_default_registry",
    "build_processing_info",
    "run_with_fallback",
    "select_provider",
]